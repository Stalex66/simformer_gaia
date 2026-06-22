import jax
import jax.numpy as jnp
from jaxtyping import Array
from typing import Optional
import haiku as hk
from probjax.nn.embeddings import GaussianFourierEmbedding
from probjax.nn.transformers import Transformer



class BuildTransformerModel:
    def __init__(
            self,
            sde, nodes_max, dim_value, dim_id, dim_condition, num_heads, num_layers, attn_size, widening_factor,
            value_embedding="repeat",
    ):
        self.sde = sde
        self.nodes_max = nodes_max
        self.dim_value = dim_value
        self.dim_id = dim_id
        self.dim_condition = dim_condition
        self.value_embedding = str(value_embedding)
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.attn_size = attn_size
        self.widening_factor = widening_factor
        if self.value_embedding not in {"repeat", "linear", "mlp"}:
            raise ValueError(
                "value_embedding must be one of 'repeat', 'linear', or 'mlp', "
                f"got {self.value_embedding!r}."
            )

    def __call__(self):
        return self.init_model_fn()

    def get_sde(self):
        return self.sde

    def output_scale_fn(self, t, x):
        scale = jnp.clip(self.sde.marginal_stddev(t, jnp.ones_like(x)), 1e-2, None)
        return (1/scale * x).reshape(x.shape)

    def _augment_edge_mask_with_global_token(self, edge_mask: Array):
        if edge_mask.ndim == 2:
            edge_mask = edge_mask[None, ...]
        batch_size, seq_len, _ = edge_mask.shape
        global_row = jnp.ones((batch_size, 1, seq_len), dtype=edge_mask.dtype)
        edge_mask = jnp.concatenate([edge_mask, global_row], axis=1)
        global_col = jnp.ones((batch_size, seq_len + 1, 1), dtype=edge_mask.dtype)
        edge_mask = jnp.concatenate([edge_mask, global_col], axis=2)
        return edge_mask

    def model(
        self,
        t: Array,
        x: Array,
        node_ids: Array,
        condition_mask: Array,
        edge_mask: Optional[Array]=None,
        node_features: Optional[Array]=None,
        global_features: Optional[Array]=None,
    ):
        """Simplified Simformer model.

        Args:
            t (Array): Diffusion time
            x (Array): Value of the nodes
            node_ids (Array): Id of the nodes
            condition_mask (Array): Condition state of the nodes
            edge_mask (Array, optional): Edge mask for attention. If None, a fully
                connected mask is used. Defaults to None.
            node_features (Array, optional): Per-node metadata with shape
                (batch_size, seq_len, feature_dim).
            global_features (Array, optional): Sample-level metadata with shape
                (batch_size, feature_dim). When provided, a context-only global token is
                appended to the transformer inputs.

        Returns:
            Array: Score estimate of p(x_t)
        """
        # Get the batch size and sequence length from the shape of 'x'
        batch_size, seq_len, _ = x.shape
        # Prepare the condition_mask to ensure it is boolean and reshape it
        condition_mask = condition_mask.astype(jnp.bool_).reshape(-1, seq_len, 1)
        # If edge_mask is None, use a fully connected graph structure.
        if edge_mask is None:
            edge_mask = jnp.ones((batch_size, seq_len, seq_len), dtype=jnp.bool_)
        # Ensure edge_mask has correct type
        edge_mask = edge_mask.astype(jnp.bool_)
        # Reshape node_ids for proper tokenization and embedding
        node_ids = node_ids.reshape(-1, seq_len)
        # Reshape diffusion time 't' to broadcast across the nodes
        t = t.reshape(-1, 1, 1)
        # Diffusion time embedding net (here we use a Gaussian Fourier embedding)
        embedding_time = GaussianFourierEmbedding(128)
        time_embeddings = embedding_time(t)
        # Tokenization part --------------------------------------------------------------------------------
        if self.value_embedding == "repeat":
            value_embeddings = jnp.repeat(x, self.dim_value, axis=-1)
        elif self.value_embedding == "linear":
            value_embeddings = hk.Linear(self.dim_value, name="value_embedding_linear")(x)
        elif self.value_embedding == "mlp":
            value_embeddings = hk.Sequential(
                [
                    hk.Linear(self.dim_value, name="value_embedding_hidden"),
                    jax.nn.gelu,
                    hk.Linear(self.dim_value, name="value_embedding_out"),
                ],
                name="value_embedding_mlp",
            )(x)
        else:
            raise ValueError(f"Unknown value_embedding: {self.value_embedding}")
        embedding_net_id = hk.Embed(self.nodes_max, self.dim_id, w_init=hk.initializers.RandomNormal(stddev=3.))
        condition_embedding = hk.get_parameter(
            "condition_embedding",
            shape=(1, 1, self.dim_condition),
            init=hk.initializers.RandomNormal(stddev=0.5)
        )
        condition_embedding = condition_embedding * condition_mask
        condition_embedding = jnp.broadcast_to(condition_embedding, (batch_size, seq_len, self.dim_condition))
        # Embed inputs and broadcast
        id_embeddings = embedding_net_id(node_ids)
        value_embeddings, id_embeddings = jnp.broadcast_arrays(value_embeddings, id_embeddings)
        # Concatenate embeddings
        token_parts = [value_embeddings, id_embeddings, condition_embedding]
        if node_features is not None:
            if node_features.shape[:2] != (batch_size, seq_len):
                raise ValueError("node_features must match the batch and sequence dimensions of x.")
            token_parts.append(node_features.astype(x.dtype))
        x_encoded = jnp.concatenate(token_parts, axis=-1)
        if global_features is not None:
            if global_features.shape[0] != batch_size:
                raise ValueError("global_features must match the batch dimension of x.")
            global_token = hk.Linear(x_encoded.shape[-1], name="global_token_projection")(
                global_features.reshape(batch_size, -1).astype(x.dtype)
            )
            global_token = global_token[:, None, :]
            global_token_embedding = hk.get_parameter(
                "global_token_embedding",
                shape=(1, 1, x_encoded.shape[-1]),
                init=hk.initializers.RandomNormal(stddev=0.5),
            )
            global_token = global_token + global_token_embedding
            x_encoded = jnp.concatenate([x_encoded, global_token], axis=1)
            edge_mask = self._augment_edge_mask_with_global_token(edge_mask)
        # Example usage:
        # jax.debug.print("x_enoded is {}",x_encoded)
        # Transformer part --------------------------------------------------------------------------------
        model = Transformer(
            num_heads=self.num_heads, num_layers=self.num_layers,
            attn_size=self.attn_size, widening_factor=self.widening_factor
        )
        # Pass the edge_mask to the transformer for masked attention
        h = model(x_encoded, context=time_embeddings, mask=edge_mask)
        # Decode
        out = hk.Linear(1)(h[:, :seq_len, :])
        out = self.output_scale_fn(t, out)
        return out

    def init_model_fn(self):
        # In Haiku, we need to initialize the model first, before we can use it.
        # Init function initializes the parameters of the model,
        # model_fn is the actual model function (which takes the parameters as first argument, hence is a "pure function")
        init, model_fn = hk.without_apply_rng(hk.transform(self.model))
        return init, model_fn
