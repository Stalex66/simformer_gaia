import jax
import jax.numpy as jnp
from jax import random as jrandom
from functools import partial
from math import prod
from probjax.utils.sdeint import sdeint
from train_interface.model_trainer import TrainScoreModel



class SimFormer(TrainScoreModel):
    def __init__(self, time_steps, means=None, stds=None, **kwargs):
        super().__init__(**kwargs)
        self.end_std = jnp.squeeze(self.sde.marginal_stddev(jnp.ones(1)))
        self.end_mean = jnp.squeeze(self.sde.marginal_mean(jnp.ones(1)))
        self.time_steps = time_steps
        self.means = means
        self.stds = stds

    def set_model_params(self, params):
        self.opt_params = params

    def _resolve_node_ids(self, node_ids=None):
        if node_ids is None:
            return self.node_ids
        node_ids = jnp.asarray(node_ids, dtype=self.node_ids.dtype)
        if node_ids.ndim != 1:
            raise ValueError("node_ids must be a 1D array.")
        return node_ids

    def _align_to_node_ids(self, values, node_ids, *, name):
        values = jnp.asarray(values)
        if values.ndim == 0:
            raise ValueError(f"{name} must have a leading node dimension.")
        if values.shape[0] == len(node_ids):
            return values
        if values.shape[0] == len(self.node_ids):
            return values[node_ids]
        raise ValueError(
            f"{name} must have length {len(node_ids)} for the selected subgraph or "
            f"{len(self.node_ids)} for the full graph."
        )

    def _expand_to_full_node_ids(self, values, node_ids, *, name, fill_value):
        values = jnp.asarray(values)
        if values.ndim == 0:
            raise ValueError(f"{name} must have a leading node dimension.")
        if values.shape[0] == len(self.node_ids):
            return values
        if values.shape[0] == len(node_ids):
            full_shape = (len(self.node_ids),) + values.shape[1:]
            full_values = jnp.full(full_shape, fill_value, dtype=values.dtype)
            return full_values.at[node_ids].set(values)
        raise ValueError(
            f"{name} must have length {len(node_ids)} for the selected subgraph or "
            f"{len(self.node_ids)} for the full graph."
        )

    def _uses_full_node_features(self, node_features):
        if node_features is None:
            return False
        node_features = jnp.asarray(node_features)
        return node_features.ndim >= 2 and node_features.shape[0] == len(self.node_ids)

    def _broadcast_node_features(self, node_features, node_ids):
        if node_features is None:
            if self.node_feature_dim > 0:
                raise ValueError("This model expects node_features for sampling.")
            return None
        node_features = self._align_to_node_ids(node_features, node_ids, name="node_features")
        if node_features.ndim == 1:
            node_features = node_features[:, None]
        if node_features.shape[-1] != self.node_feature_dim:
            raise ValueError(
                f"node_features must have feature dimension {self.node_feature_dim}, got {node_features.shape[-1]}."
            )
        return node_features[None, ...]

    def _broadcast_global_features(self, global_features):
        if global_features is None:
            if self.global_feature_dim > 0:
                raise ValueError("This model expects global_features for sampling.")
            return None
        global_features = jnp.asarray(global_features)
        if global_features.ndim == 1:
            global_features = global_features[None, :]
        if global_features.shape[-1] != self.global_feature_dim:
            raise ValueError(
                f"global_features must have feature dimension {self.global_feature_dim}, got {global_features.shape[-1]}."
            )
        return global_features

    def _denormalize_samples(self, ys, node_ids=None):
        node_ids = self._resolve_node_ids(node_ids)
        target_shape = (1,) * (ys.ndim - 1) + (len(node_ids),)
        means = jnp.reshape(jnp.take(self.means, node_ids, axis=0), target_shape)
        stds = jnp.reshape(jnp.take(self.stds, node_ids, axis=0), target_shape)
        return ys * stds + means

    def _sample_fn_flat(
        self,
        key,
        shape,
        condition_mask,
        condition_value,
        node_ids,
        node_features,
        global_features,
        edge_mask,
        replace_conditioned,
    ):
        sample_shape = tuple(int(dim) for dim in shape)
        flat_size = prod(sample_shape)
        ys = self.sample_fn(
            key,
            (flat_size,),
            condition_mask,
            condition_value,
            node_ids,
            node_features,
            global_features,
            edge_mask,
            replace_conditioned,
        )
        if sample_shape != (flat_size,):
            ys = ys.reshape(sample_shape + ys.shape[1:])
        return ys

    def drift_backward(
        self,
        t,
        x,
        node_ids,
        condition_mask,
        edge_mask,
        node_features=None,
        global_features=None,
        replace_conditioned=True,
    ):
        if self.opt_params is None:
            raise ValueError('Model has not yet been trained')
        score = self.model_fn(
            self.opt_params,
            t.reshape(-1, 1, 1),
            # t.reshape(-1, 1),
            x.reshape(-1, len(node_ids), 1),
            node_ids,
            condition_mask[:len(node_ids)],
            edge_mask=edge_mask,
            node_features=node_features,
            global_features=global_features,
        )
        score = score.reshape(x.shape)
        # jax.debug.print("score dif is {}",score )
        f = self.sde.drift(t, x) - self.sde.diffusion(t,x)**2 * score
        if replace_conditioned:
            f = f * (1-condition_mask[:len(node_ids)])
        return f

    # Reverse SDE diffusion
    def diffusion_backward(self, t, x, node_ids, condition_mask, replace_conditioned=True):
        b = self.sde.diffusion(t, x)
        # jax.debug.print("diffusion is {}",b )
        if replace_conditioned:
            b = b * (1-condition_mask[:len(node_ids)])
        return b

    @partial(jax.jit, static_argnums=(0, 2, 9))
    def sample_fn(
        self,
        key,
        shape,
        condition_mask,
        condition_value,
        node_ids=None,
        node_features=None,
        global_features=None,
        edge_mask=None,
        replace_conditioned=True,
    ):
        node_ids = self._resolve_node_ids(node_ids)
        condition_mask = self._align_to_node_ids(condition_mask, node_ids, name="condition_mask")
        condition_value = self._align_to_node_ids(condition_value, node_ids, name="condition_value")
        condition_mask = condition_mask[:len(node_ids)]
        condition_value = condition_value[:len(node_ids)]
        node_features = self._broadcast_node_features(node_features, node_ids)
        global_features = self._broadcast_global_features(global_features)
        key1, key2 = jrandom.split(key, 2)
        x_T = jax.random.normal(key1, shape + (len(node_ids),)) * self.end_std[node_ids] + self.end_mean[node_ids]

        if replace_conditioned:
            x_T = x_T * (1-condition_mask) + condition_value * condition_mask

        keys = jrandom.split(key2, shape)
        ys = jax.vmap(
            lambda *args: sdeint(*args, noise_type="diagonal"), in_axes=(0, None, None, 0, None), out_axes=0
        )(
            keys,
            lambda t, x: self.drift_backward(
                t,
                x,
                node_ids,
                condition_mask,
                edge_mask=edge_mask,
                node_features=node_features,
                global_features=global_features,
                replace_conditioned=replace_conditioned,
            ),
            lambda t, x: self.diffusion_backward(
                t, x, node_ids, condition_mask, replace_conditioned=replace_conditioned), x_T, jnp.linspace(1., self.T_min, self.time_steps)
        )
        return ys

    def sample(
        self,
        key,
        shape,
        condition_mask,
        condition_value,
        node_ids=None,
        node_features=None,
        global_features=None,
        edge_mask=None,
        replace_conditioned=True,
    ):
        """
        Sample from the model using a reverse SDE diffusion process.

        Args:
            key: Random key for sampling.
            shape: Shape of the samples to generate.
            condition_mask: Mask indicating which nodes are conditioned.
            condition_value: Values for the conditioned nodes.
            node_ids: Optional subset of nodes to sample. When provided, condition arrays
                may either match this subset or the full graph.
            node_features: Optional per-node metadata for the selected subgraph or full graph.
            global_features: Optional sample-level metadata used for a context-only global token.
            edge_mask: Optional mask for edges (default is None).
            replace_conditioned: Whether to replace conditioned values (default is True).

        Returns:
            Samples generated from the model.
        """
        requested_node_ids = self._resolve_node_ids(node_ids)
        full_context_sampling = (
            node_ids is not None
            and len(requested_node_ids) < len(self.node_ids)
            and self._uses_full_node_features(node_features)
        )

        if full_context_sampling:
            if edge_mask is not None:
                edge_mask = jnp.asarray(edge_mask)
                if edge_mask.shape[-1] != len(self.node_ids):
                    raise ValueError("Full-context node_ids sampling requires a full edge_mask or edge_mask=None.")
            full_condition_mask = self._expand_to_full_node_ids(
                condition_mask,
                requested_node_ids,
                name="condition_mask",
                fill_value=False,
            )
            full_condition_value = self._expand_to_full_node_ids(
                condition_value,
                requested_node_ids,
                name="condition_value",
                fill_value=0,
            )
            ys = self._sample_fn_flat(
                key,
                shape,
                full_condition_mask,
                full_condition_value,
                self.node_ids,
                node_features,
                global_features,
                edge_mask,
                replace_conditioned,
            )
            ys = jnp.take(ys, requested_node_ids, axis=-1)
        else:
            ys = self._sample_fn_flat(
                key,
                shape,
                condition_mask,
                condition_value,
                requested_node_ids,
                node_features,
                global_features,
                edge_mask,
                replace_conditioned,
            )

        if self.means is None or self.stds is None:
            return ys
        return self._denormalize_samples(ys, node_ids=requested_node_ids)
