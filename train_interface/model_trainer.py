import os
import jax
import jax.numpy as jnp
import jax.random as jrandom
from typing import Optional, Callable
from jaxtyping import PyTree, Array
import optax
from functools import partial
import math
import numpy as np
from train_interface.utils import marginalize_node
from train_interface.utils import save_params, load_params, file_with_largest_integer



class TrainScoreModel:
    def __init__(
            self, key: jrandom.PRNGKey,
            data, sde, model_fn, params, T_min, nodes_max,
            node_features=None, global_features=None,
            batch_size=1024, lr=1e-3, inner_train_loop_size=1_000,
            early_stopping_patience=20,
            model_check_point_dir=None,
            optimizer="adamw",
            weight_decay=1e-4,
            lr_schedule="cosine",
            lr_warmup_steps=500,
            lr_decay_steps=0,
            lr_end_fraction=0.05,
            ema_decay=0.999,
            planned_train_steps=100_000,
            validation_fraction=0.1,
            validation_steps=5,
            validation_batch_size=0,
            condition_probability=0.2,
            posterior_mask_fraction=0.5,
            joint_mask_fraction=0.15,
            posterior_condition_node_ids=None,
            posterior_subset_probability=0.7,
            posterior_observable_feature_index=-1,
            best_model_filename="best_model.pkl",
            save_epoch_checkpoints=False,
            wandb_project="",
            wandb_entity="",
            wandb_run_name="",
            wandb_mode="offline",
            stratified_batching=False,
            stratified_batch_mask=None,
    ):
        self.key = key
        self.full_data = data
        self.full_node_features = node_features
        self.full_global_features = global_features
        self.full_stratified_batch_mask = None if stratified_batch_mask is None else jnp.asarray(stratified_batch_mask, dtype=jnp.bool_)
        self.node_feature_dim = 0 if node_features is None else int(node_features.shape[-1])
        self.global_feature_dim = 0 if global_features is None else int(global_features.shape[-1])
        # SDE
        self.sde = sde
        self.model_fn = model_fn
        # Training parameters
        self.T_min = T_min
        self.nodes_max = nodes_max
        self.node_ids = jnp.arange(nodes_max)
        self.batch_size = batch_size
        self.inner_train_loop_size = inner_train_loop_size
        self.early_stopping_patience = early_stopping_patience
        self.model_check_point_dir = model_check_point_dir
        self.validation_fraction = float(validation_fraction)
        self.validation_steps = int(validation_steps)
        self.validation_batch_size = int(validation_batch_size) if validation_batch_size else int(batch_size)
        self.condition_probability = float(condition_probability)
        self.posterior_mask_fraction = float(posterior_mask_fraction)
        self.joint_mask_fraction = float(joint_mask_fraction)
        self.posterior_condition_node_ids = tuple(
            int(node_id) for node_id in (posterior_condition_node_ids or ())
        )
        self.posterior_subset_probability = float(posterior_subset_probability)
        self.posterior_observable_feature_index = int(posterior_observable_feature_index)
        self.best_model_filename = str(best_model_filename)
        self.save_epoch_checkpoints = bool(save_epoch_checkpoints)
        self.wandb_project = str(wandb_project or "")
        self.wandb_entity = str(wandb_entity or "")
        self.wandb_run_name = str(wandb_run_name or "")
        self.wandb_mode = str(wandb_mode or "offline")
        self.stratified_batching = bool(stratified_batching)
        self.optimizer_name = optimizer
        self.weight_decay = float(weight_decay)
        self.lr = float(lr)
        self.lr_schedule_name = lr_schedule
        self.lr_warmup_steps = int(lr_warmup_steps)
        self.lr_decay_steps = int(lr_decay_steps)
        self.lr_end_fraction = float(lr_end_fraction)
        self.ema_decay = float(ema_decay)
        if not 0.0 <= self.ema_decay < 1.0:
            raise ValueError("ema_decay must be in [0, 1).")
        # This part is training the transformer model until a good result is reached which does not improve for some iterations
        # Assuming optax optimizer, params, and loss_fn are already defined
        self.params = params
        self._make_train_validation_split()
        self._configure_optimizer(planned_train_steps=planned_train_steps, params=params)
        self.opt_params = None
        self._validate_mask_config()
        self._validate_batching_config()

    def _validate_mask_config(self):
        if not 0.0 <= self.condition_probability <= 1.0:
            raise ValueError("condition_probability must be between 0 and 1.")
        if not 0.0 <= self.posterior_mask_fraction <= 1.0:
            raise ValueError("posterior_mask_fraction must be between 0 and 1.")
        if not 0.0 <= self.joint_mask_fraction <= 1.0:
            raise ValueError("joint_mask_fraction must be between 0 and 1.")
        if self.posterior_mask_fraction + self.joint_mask_fraction > 1.0:
            raise ValueError("posterior_mask_fraction + joint_mask_fraction must be <= 1.")
        if not 0.0 <= self.posterior_subset_probability <= 1.0:
            raise ValueError("posterior_subset_probability must be between 0 and 1.")
        invalid_node_ids = [
            node_id
            for node_id in self.posterior_condition_node_ids
            if node_id < 0 or node_id >= self.nodes_max
        ]
        if invalid_node_ids:
            raise ValueError(
                f"posterior_condition_node_ids contains invalid node IDs: {invalid_node_ids}"
            )
        if (
            self.posterior_observable_feature_index >= 0
            and self.node_feature_dim > 0
            and self.posterior_observable_feature_index >= self.node_feature_dim
        ):
            raise ValueError(
                "posterior_observable_feature_index must be smaller than the node feature dimension."
            )

    def _validate_batching_config(self):
        if self.full_stratified_batch_mask is not None and self.full_stratified_batch_mask.shape[0] != len(self.full_data):
            raise ValueError("stratified_batch_mask must have one entry per training row.")
        if self.stratified_batching and self.stratified_batch_mask is None:
            raise ValueError("stratified_batching requires stratified_batch_mask.")

    @staticmethod
    def update_ema_params(ema_params: PyTree, params: PyTree, decay: float) -> PyTree:
        return jax.tree_util.tree_map(
            lambda ema_value, value: decay * ema_value + (1.0 - decay) * value,
            ema_params,
            params,
        )

    @property
    def best_checkpoint_path(self):
        if not isinstance(self.model_check_point_dir, str) or not self.best_model_filename:
            return None
        return os.path.join(self.model_check_point_dir, self.best_model_filename)

    def save_best_model(self, params):
        best_path = self.best_checkpoint_path
        if best_path is None:
            return None
        directory = os.path.dirname(best_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        save_params(params, best_path)
        return best_path

    def _wandb_enabled(self):
        return bool(self.wandb_project)

    def _init_wandb(self, *, epochs: int, planned_train_steps: int):
        if not self._wandb_enabled():
            return None
        try:
            import wandb
        except ImportError as exc:
            raise ImportError(
                "W&B logging is enabled, but wandb is not installed. "
                "Install it with `pip install wandb` or set wandb_project to an empty string."
            ) from exc

        config = {
            "epochs": int(epochs),
            "planned_train_steps": int(planned_train_steps),
            "batch_size": int(self.batch_size),
            "inner_train_loop_size": int(self.inner_train_loop_size),
            "optimizer": self.optimizer_name,
            "learning_rate": self.lr,
            "weight_decay": self.weight_decay,
            "lr_schedule": self.lr_schedule_name,
            "lr_warmup_steps": self.lr_warmup_steps,
            "lr_decay_steps": self.lr_decay_steps,
            "lr_end_fraction": self.lr_end_fraction,
            "validation_fraction": self.validation_fraction,
            "validation_steps": self.validation_steps,
            "validation_batch_size": self.validation_batch_size,
            "condition_probability": self.condition_probability,
            "posterior_mask_fraction": self.posterior_mask_fraction,
            "joint_mask_fraction": self.joint_mask_fraction,
            "posterior_condition_node_ids": list(self.posterior_condition_node_ids),
            "posterior_subset_probability": self.posterior_subset_probability,
            "posterior_observable_feature_index": self.posterior_observable_feature_index,
            "stratified_batching": self.stratified_batching,
            "stratified_batch_fraction": self.stratified_batch_fraction,
        }
        kwargs = {
            "project": self.wandb_project,
            "mode": self.wandb_mode,
            "config": config,
            "reinit": True,
        }
        if self.wandb_entity:
            kwargs["entity"] = self.wandb_entity
        if self.wandb_run_name:
            kwargs["name"] = self.wandb_run_name
        return wandb.init(**kwargs)

    @staticmethod
    def _take_optional(values, indices):
        return None if values is None else values[indices]

    def _make_train_validation_split(self):
        n_samples = len(self.full_data)
        if self.validation_fraction <= 0.0 or n_samples < 2:
            self.data = self.full_data
            self.node_features = self.full_node_features
            self.global_features = self.full_global_features
            self.validation_data = None
            self.validation_node_features = None
            self.validation_global_features = None
            self.stratified_batch_mask = self.full_stratified_batch_mask
            self.validation_stratified_batch_mask = None
            self._update_stratified_batch_stats()
            return

        n_validation = int(round(n_samples * self.validation_fraction))
        n_validation = min(max(1, n_validation), n_samples - 1)
        split_key = jrandom.fold_in(self.key, 17)
        indices = jrandom.permutation(split_key, n_samples)
        validation_indices = indices[:n_validation]
        train_indices = indices[n_validation:]

        self.data = self.full_data[train_indices]
        self.node_features = self._take_optional(self.full_node_features, train_indices)
        self.global_features = self._take_optional(self.full_global_features, train_indices)
        self.validation_data = self.full_data[validation_indices]
        self.validation_node_features = self._take_optional(self.full_node_features, validation_indices)
        self.validation_global_features = self._take_optional(self.full_global_features, validation_indices)
        self.stratified_batch_mask = self._take_optional(self.full_stratified_batch_mask, train_indices)
        self.validation_stratified_batch_mask = self._take_optional(self.full_stratified_batch_mask, validation_indices)
        self._update_stratified_batch_stats()

    def _update_stratified_batch_stats(self):
        if self.stratified_batch_mask is None or len(self.stratified_batch_mask) == 0:
            self.stratified_batch_count = 0
            self.stratified_batch_fraction = 0.0
            return
        self.stratified_batch_count = int(jnp.sum(self.stratified_batch_mask))
        self.stratified_batch_fraction = float(self.stratified_batch_count / len(self.stratified_batch_mask))

    def _build_learning_rate(self, planned_train_steps=None):
        schedule_name = "constant" if self.lr_schedule_name is None else str(self.lr_schedule_name).lower()
        if schedule_name in {"constant", "fixed", "none"}:
            return self.lr
        if schedule_name != "cosine":
            raise ValueError(f"Unsupported learning-rate schedule: {self.lr_schedule_name}")

        decay_steps = self.lr_decay_steps if self.lr_decay_steps > 0 else planned_train_steps
        if decay_steps is None or decay_steps <= 0:
            raise ValueError("Cosine learning-rate scheduling requires lr_decay_steps > 0 or planned_train_steps > 0.")
        decay_steps = int(decay_steps)

        warmup_steps = min(max(0, self.lr_warmup_steps), max(0, decay_steps - 1))
        end_value = self.lr * self.lr_end_fraction
        if warmup_steps > 0:
            return optax.warmup_cosine_decay_schedule(
                init_value=0.0,
                peak_value=self.lr,
                warmup_steps=warmup_steps,
                decay_steps=decay_steps,
                end_value=end_value,
            )
        return optax.cosine_decay_schedule(
            init_value=self.lr,
            decay_steps=decay_steps,
            alpha=self.lr_end_fraction,
        )

    @staticmethod
    def _adamw_decay_mask(params):
        return jax.tree_util.tree_map(lambda leaf: getattr(leaf, "ndim", 0) > 1, params)

    def _build_optimizer(self, learning_rate, params):
        optimizer_name = "adam" if self.optimizer_name is None else str(self.optimizer_name).lower()
        if optimizer_name == "adam":
            return optax.adam(learning_rate)
        if optimizer_name in {"adamw", "adam_w"}:
            return optax.adamw(
                learning_rate,
                weight_decay=self.weight_decay,
                mask=self._adamw_decay_mask(params),
            )
        raise ValueError(f"Unsupported optimizer: {self.optimizer_name}")

    def _configure_optimizer(self, planned_train_steps=None, params=None):
        params = self.params if params is None else params
        self.learning_rate = self._build_learning_rate(planned_train_steps=planned_train_steps)
        self.optimizer = self._build_optimizer(self.learning_rate, params)
        self.opt_state = self.optimizer.init(params)

    def learning_rate_at_step(self, step: int) -> float:
        if callable(self.learning_rate):
            return float(self.learning_rate(step))
        return float(self.learning_rate)

    def get_sde(self):
        return self.sde

    def get_model_fn(self):
        return self.model_fn

    def get_opt_params(self):
        return self.opt_params

    def load_best_model(self, file_path=None):
        if file_path is not None:
            # Load the best parameters
            self.opt_params = load_params(file_path)
            self.params = self.opt_params
            print(f"Best parameters loaded from {file_path}")
        elif isinstance(self.model_check_point_dir, str):
            best_path = self.best_checkpoint_path
            fname = best_path if best_path is not None and os.path.isfile(best_path) else None
            if fname is None:
                fname = file_with_largest_integer(
                    folder_path=self.model_check_point_dir, file_pattern="model_checkpoint_epoch_*.pkl"
                )
            if fname is not None:
                self.opt_params = load_params(fname)
                self.params = self.opt_params
                print(f"Best parameters loaded from {fname}")
            else:
                raise ValueError("No best model checkpoint found in the specified directory.")
        else:
            raise ValueError("Model checkpoint directory is not set.")

    @staticmethod
    def denoising_score_matching_loss(
        params: PyTree,
        key: jrandom.PRNGKey,
        times: Array,
        xs_target: Array,
        loss_mask: Optional[Array],
        *args,
        model_fn: Callable,
        mean_fn: Callable,
        std_fn: Callable,
        weight_fn: Callable,
        axis: int = -2,
        rebalance_loss: bool = False,
        **kwargs,
    ) -> Array:
        """This function computes the denoising score matching loss. Which can be used to train diffusion models.
        Args:
            params (PyTree): Parameters of the model_fn given as a PyTree.
            key (PRNGKey): Random generator key.
            times (Array): Time points, should be broadcastable to shape (batch_size, 1).
            xs_target (Array): Clean target distribution.
            loss_mask (Optional[Array]): Mask for the target distribution. If None, no mask is applied, should be broadcastable to shape (batch_size, 1).
            model_fn (Callable): Score model that takes parameters, times, and samples as input and returns the score. Should be a function of the form model_fn(params, times, xs_t, *args) -> s_t.
            mean_fn (Callable): Mean function of the SDE.
            std_fn (Callable): Std function of the SDE.
            weight_fn (Callable): Weight function for the loss.
            axis (int, optional): Axis to sum over. Defaults to -2.
            rebalance_loss (bool, optional): Whether to rebalance the loss by the number of valid elements. Defaults to False.

        Returns:
            Array: Loss
        """
        eps = jax.random.normal(key, shape=xs_target.shape)
        mean_t = mean_fn(times, xs_target)
        std_t = std_fn(times, xs_target)
        xs_t = mean_t + std_t * eps

        if loss_mask is None:
            loss_mask = jnp.zeros_like(xs_target, dtype=jnp.bool_)
        else:
            loss_mask = loss_mask.reshape(xs_target.shape)
            loss_mask = loss_mask.astype(jnp.bool_)
            # Match inference-time conditioning by keeping observed nodes fixed.
            xs_t = jnp.where(loss_mask, xs_target, xs_t)

        # jax.debug.print("mean_t is {}",mean_t.shape)
        # jax.debug.print("std_t is {}",std_t.shape)
        score_pred = model_fn(params, times, xs_t, *args, **kwargs)
        score_target = -eps / std_t
        # jax.debug.print("score_pred is {}",score_pred)
        # jax.debug.print("score_target is {}",score_target)
        # Compute the squared error
        loss = (score_pred - score_target) ** 2
        # Apply the combined mask to the loss
        loss = jnp.where(loss_mask, 0.0, loss)
        # Apply weighting and sum over specified axis
        loss = weight_fn(times) * jnp.sum(loss, axis=axis, keepdims=True)
        # Optional rebalancing
        if rebalance_loss:
            num_elements = jnp.sum(~loss_mask, axis=axis, keepdims=True)
            loss = jnp.where(num_elements > 0, loss / num_elements, 0.0)
        # Mean over batch
        loss = jnp.mean(loss)
        return loss

    def weight_fn(self, t: Array):
        # Calculate weighting based on the diffusion process at time 't'.
        # sde.diffusion(t, jnp.ones((1,1,1))) computes diffusion for all-ones input.
        # Squared and clipped to ensure it's bounded by 1e-4.
        return jnp.clip(self.sde.diffusion(t, jnp.ones((1,1,1)))**2, 1e-4)

    def data_loader(self, key: jrandom.PRNGKey):
        """
        Yields batches of data. If shuffle is True, data will be randomly permuted.

        Parameters:
            data (jnp.ndarray): Dataset to load batches from.
            batch_size (int): Number of samples per batch.
            shuffle (bool): Whether to shuffle the data before batching.
            key (jax.random.PRNGKey): Random key for shuffling.
        """
        # Shuffle the data
        permuted_indices = jrandom.permutation(key, len(self.data))
        train_data = self.data[permuted_indices]
        # yield batches
        n_samples = len(train_data)
        for start in range(0, n_samples, self.batch_size):
            yield train_data[start: start + self.batch_size]

    @staticmethod
    def _seed_from_key(key: jrandom.PRNGKey) -> int:
        return int(jax.random.randint(key, (), 0, np.iinfo(np.int32).max))

    def _epoch_indices(self, key: jrandom.PRNGKey, *, global_batch_size: int) -> list[np.ndarray]:
        n_samples = len(self.data)
        if n_samples <= 0:
            raise ValueError("Cannot train on an empty dataset.")
        if global_batch_size <= 0:
            raise ValueError("global_batch_size must be positive.")

        rng = np.random.default_rng(self._seed_from_key(key))
        n_batches = max(1, int(math.ceil(n_samples / global_batch_size)))
        all_indices = np.arange(n_samples, dtype=np.int64)

        if self.stratified_batching and self.stratified_batch_mask is not None:
            minority_mask = np.asarray(self.stratified_batch_mask, dtype=bool)
            minority_indices = rng.permutation(all_indices[minority_mask])
            majority_indices = rng.permutation(all_indices[~minority_mask])
            batch_parts: list[list[int]] = [[] for _ in range(n_batches)]
            for position, row_index in enumerate(minority_indices):
                batch_parts[position % n_batches].append(int(row_index))

            majority_cursor = 0
            for batch in batch_parts:
                open_slots = global_batch_size - len(batch)
                if open_slots <= 0:
                    continue
                take = min(open_slots, len(majority_indices) - majority_cursor)
                if take > 0:
                    batch.extend(int(idx) for idx in majority_indices[majority_cursor: majority_cursor + take])
                    majority_cursor += take

            # If rare examples are numerous enough to fill some batches, place
            # any remaining majority rows in batches with spare capacity.
            for batch in batch_parts:
                if majority_cursor >= len(majority_indices):
                    break
                open_slots = global_batch_size - len(batch)
                if open_slots <= 0:
                    continue
                take = min(open_slots, len(majority_indices) - majority_cursor)
                batch.extend(int(idx) for idx in majority_indices[majority_cursor: majority_cursor + take])
                majority_cursor += take
        else:
            shuffled = rng.permutation(all_indices)
            batch_parts = [
                [int(idx) for idx in shuffled[start: start + global_batch_size]]
                for start in range(0, n_samples, global_batch_size)
            ]

        pad_source = rng.permutation(all_indices)
        pad_cursor = 0
        batches = []
        for batch in batch_parts:
            if len(batch) > global_batch_size:
                # This can happen only when rare examples outnumber batch
                # capacity in a round-robin slot. Split excess into padding-like
                # follow-up batches instead of silently dropping rows.
                overflow = batch[global_batch_size:]
                batch = batch[:global_batch_size]
                batch_parts.append(overflow)
            while len(batch) < global_batch_size:
                if pad_cursor >= len(pad_source):
                    pad_source = rng.permutation(all_indices)
                    pad_cursor = 0
                batch.append(int(pad_source[pad_cursor]))
                pad_cursor += 1
            batch_array = np.asarray(batch, dtype=np.int64)
            rng.shuffle(batch_array)
            batches.append(batch_array)

        rng.shuffle(batches)
        return batches

    def _training_batches(self, key: jrandom.PRNGKey, *, n_steps: int, n_devices: int):
        global_batch_size = int(self.batch_size) * int(n_devices)
        batches: list[np.ndarray] = []
        cycle = 0
        while len(batches) < n_steps:
            cycle_key = jrandom.fold_in(key, cycle)
            batches.extend(self._epoch_indices(cycle_key, global_batch_size=global_batch_size))
            cycle += 1
        return batches[:n_steps]

    def _batch_from_indices(self, indices: np.ndarray, *, n_devices: int):
        indices = jnp.asarray(indices)
        batch_xs = self.data[indices]
        batch_node_features = None if self.node_features is None else self.node_features[indices]
        batch_global_features = None if self.global_features is None else self.global_features[indices]
        return self._reshape_batch_for_devices(
            batch_xs,
            batch_node_features,
            batch_global_features,
            n_devices=n_devices,
        )

    def _reshape_batch_for_devices(
        self,
        batch_xs,
        batch_node_features=None,
        batch_global_features=None,
        *,
        n_devices: int,
    ):
        expected_rows = int(self.batch_size) * int(n_devices)
        if int(batch_xs.shape[0]) != expected_rows:
            raise ValueError(
                f"Batch has {batch_xs.shape[0]} rows, expected {expected_rows} "
                f"for batch_size={self.batch_size} and n_devices={n_devices}."
            )

        def reshape_for_devices(values):
            if values is None:
                return None
            values = jnp.asarray(values)
            return values.reshape((n_devices, self.batch_size) + values.shape[1:])

        return (
            reshape_for_devices(batch_xs),
            reshape_for_devices(batch_node_features),
            reshape_for_devices(batch_global_features),
        )

    def random_batch_from(
        self,
        key: jrandom.PRNGKey,
        data,
        node_features=None,
        global_features=None,
        batch_size=None,
    ):
        """
        Yields a random batch of data from the training set.

        Parameters:
            key (jax.random.PRNGKey): Random key for generating random indices.
        """
        if batch_size is None:
            batch_size = self.batch_size
        # Generate random indices
        indices = jrandom.choice(key, jnp.arange(len(data)), shape=(batch_size,))
        # Yield the corresponding batch
        batch_xs = data[indices]
        batch_node_features = None if node_features is None else node_features[indices]
        batch_global_features = None if global_features is None else global_features[indices]
        return batch_xs, batch_node_features, batch_global_features

    def random_batch(self, key: jrandom.PRNGKey):
        return self.random_batch_from(
            key,
            self.data,
            self.node_features,
            self.global_features,
            self.batch_size,
        )

    def sample_condition_mask(
        self,
        rng_condition: jrandom.PRNGKey,
        rng_mask_mode: jrandom.PRNGKey,
        rng_posterior_subset: jrandom.PRNGKey,
        rng_posterior_fallback: jrandom.PRNGKey,
        batch_xs: Array,
        batch_node_features: Optional[Array] = None,
    ):
        random_mask = jax.random.bernoulli(
            rng_condition,
            self.condition_probability,
            shape=(batch_xs.shape[0], batch_xs.shape[1]),
        )
        random_mask_all_one = jnp.all(random_mask, axis=-1, keepdims=True)
        random_mask = random_mask & ~random_mask_all_one

        has_posterior_branch = (
            self.posterior_mask_fraction > 0.0
            and bool(self.posterior_condition_node_ids)
        )
        effective_posterior_fraction = (
            self.posterior_mask_fraction if has_posterior_branch else 0.0
        )

        posterior_mask = jnp.zeros_like(random_mask)
        if has_posterior_branch:
            posterior_node_ids = jnp.asarray(self.posterior_condition_node_ids, dtype=jnp.int32)
            posterior_candidates = jnp.zeros((batch_xs.shape[1],), dtype=jnp.bool_)
            posterior_candidates = posterior_candidates.at[posterior_node_ids].set(True)
            posterior_mask = jnp.broadcast_to(posterior_candidates, random_mask.shape)

            if (
                self.posterior_observable_feature_index >= 0
                and batch_node_features is not None
            ):
                observable = (
                    batch_node_features[..., self.posterior_observable_feature_index] > 0.5
                )
                posterior_mask = posterior_mask & observable

            subset_draw = jax.random.bernoulli(
                rng_posterior_subset,
                self.posterior_subset_probability,
                shape=posterior_mask.shape,
            )
            posterior_subset_mask = posterior_mask & subset_draw
            has_available = jnp.any(posterior_mask, axis=-1, keepdims=True)
            has_selected = jnp.any(posterior_subset_mask, axis=-1, keepdims=True)
            fallback_scores = jax.random.uniform(rng_posterior_fallback, shape=posterior_mask.shape)
            fallback_scores = jnp.where(posterior_mask, fallback_scores, -jnp.inf)
            fallback_indices = jnp.argmax(fallback_scores, axis=-1)
            fallback_mask = jax.nn.one_hot(
                fallback_indices,
                batch_xs.shape[1],
                dtype=jnp.float32,
            ).astype(jnp.bool_)
            posterior_mask = jnp.where(
                has_available & ~has_selected,
                posterior_subset_mask | fallback_mask,
                posterior_subset_mask,
            )

        mask_mode = jax.random.uniform(rng_mask_mode, shape=(batch_xs.shape[0], 1))
        use_posterior_mask = mask_mode < effective_posterior_fraction
        use_joint_mask = (
            (mask_mode >= effective_posterior_fraction)
            & (mask_mode < effective_posterior_fraction + self.joint_mask_fraction)
        )
        joint_mask = jnp.zeros_like(random_mask)
        condition_mask = jnp.where(
            use_posterior_mask,
            posterior_mask,
            jnp.where(use_joint_mask, joint_mask, random_mask),
        )
        condition_mask_all_one = jnp.all(condition_mask, axis=-1, keepdims=True)
        condition_mask = condition_mask & ~condition_mask_all_one
        return condition_mask[..., None]

    # def loss_fn(self, params: dict, key: jrandom.PRNGKey, batch_xs: Array):
    def batch_source_loss_fn(
        self,
        params: dict,
        key: jrandom.PRNGKey,
        data,
        node_features=None,
        global_features=None,
        batch_size=None,
    ):
        if batch_size is None:
            batch_size = self.batch_size
        batch_xs, batch_node_features, batch_global_features = self.random_batch_from(
            key,
            data,
            node_features,
            global_features,
            batch_size,
        )
        return self.batch_loss_fn(
            params,
            key,
            batch_xs,
            batch_node_features,
            batch_global_features,
        )

    def batch_loss_fn(
        self,
        params: dict,
        key: jrandom.PRNGKey,
        batch_xs,
        batch_node_features=None,
        batch_global_features=None,
    ):
        batch_size = int(batch_xs.shape[0])
        # Split the random key for different random operations
        (
            rng_time,
            rng_sample,
            rng_condition,
            rng_mask_mode,
            rng_posterior_subset,
            rng_posterior_fallback,
            rng_edge_mask1,
            rng_edge_mask2,
        ) = jax.random.split(key, 8)
        # Generate random times between T_min and 1.0 for each sample in the batch
        times = jax.random.uniform(rng_time, (batch_size, 1, 1), minval=self.T_min, maxval=1.0)
        condition_mask = self.sample_condition_mask(
            rng_condition,
            rng_mask_mode,
            rng_posterior_subset,
            rng_posterior_fallback,
            batch_xs,
            batch_node_features,
        )
        # jax.debug.print("condition mask shape {}", condition_mask.shape)
        # jax.debug.print("condition mask is {}",condition_mask)
        # Create an initial dense edge mask (fully connected graph structure) for a subset of the batch
        dense_count = max(1, 4 * batch_size // 5)
        marginal_count = max(0, batch_size - dense_count)
        edge_mask = jnp.ones((dense_count, batch_xs.shape[1], batch_xs.shape[1]), dtype=jnp.bool_)
        # Generate sparse masks by marginalizing over a subset of the batch
        marginal_mask = jax.vmap(marginalize_node, in_axes=(0, None))(
            jax.random.split(rng_edge_mask1, marginal_count), edge_mask[0])
        # Concatenate the dense and sparse edge masks
        edge_masks = jnp.concatenate([edge_mask, marginal_mask], axis=0)
        # Randomly select between dense and sparse edge masks for each sample
        edge_masks = jax.random.choice(rng_edge_mask2, edge_masks, shape=(batch_size,), axis=0)
        # Compute the loss using the denoising score matching function
        loss = self.denoising_score_matching_loss(
            params, rng_sample, times, batch_xs, condition_mask,
            model_fn=self.model_fn,
            mean_fn=self.sde.marginal_mean,
            std_fn=self.sde.marginal_stddev,
            weight_fn=self.weight_fn,
            # Node IDs to identify the nodes in the graph (assumes `node_ids` is predefined)
            node_ids=self.node_ids,
            condition_mask=condition_mask,
            edge_mask=edge_masks,
            node_features=batch_node_features,
            global_features=batch_global_features,
        )
        return loss

    def loss_fn(self, params: dict, key: jrandom.PRNGKey):
        return self.batch_source_loss_fn(
            params,
            key,
            self.data,
            self.node_features,
            self.global_features,
            self.batch_size,
        )

    def validation_loss(self, params, key: jrandom.PRNGKey):
        if self.validation_data is None or self.validation_steps <= 0:
            return None
        validation_loss = 0.0
        for _ in range(self.validation_steps):
            key, subkey = jrandom.split(key)
            validation_loss += self.batch_source_loss_fn(
                params,
                subkey,
                self.validation_data,
                self.validation_node_features,
                self.validation_global_features,
                self.validation_batch_size,
            ) / self.validation_steps
        return validation_loss

    @partial(jax.pmap, axis_name="num_devices", static_broadcasted_argnums=(0,))
    def update(self, params, rng, opt_state, batch_xs, batch_node_features, batch_global_features):
        loss, grads = jax.value_and_grad(self.batch_loss_fn)(
            params,
            rng,
            batch_xs,
            batch_node_features,
            batch_global_features,
        )
        # Average loss and gradients across devices
        loss = jax.lax.pmean(loss, axis_name="num_devices")
        grads = jax.lax.pmean(grads, axis_name="num_devices")
        # jax.debug.print("loss is {}",loss)
        # jax.debug.print("grads is {}",grads)
        # Apply optimizer updates
        updates, opt_state = self.optimizer.update(grads, opt_state, params=params)
        params = optax.apply_updates(params, updates)
        return loss, params, opt_state

    def fit(self, epochs: int=1_000):
        if epochs <= 0:
            self.opt_params = self.params
            return

        n_devices = jax.local_device_count()
        planned_train_steps = int(epochs) * int(self.inner_train_loop_size)
        start_params = self.opt_params if self.opt_params is not None else self.params
        self.params = start_params
        self._configure_optimizer(planned_train_steps=planned_train_steps, params=start_params)
        wandb_run = self._init_wandb(
            epochs=epochs,
            planned_train_steps=planned_train_steps,
        )
        # jax.debug.print("Number of devices: {}", n_devices)
        replicated_params = jax.tree_util.tree_map(
            lambda x: jnp.array([x] * n_devices), start_params
        )
        replicated_opt_state = jax.tree_util.tree_map(
            lambda x: jnp.array([x] * n_devices), self.opt_state
        )
        replicated_ema_params = (
            jax.tree_util.tree_map(lambda x: x.copy(), replicated_params)
            if self.ema_decay > 0.0
            else None
        )
        # Initialize variables for early stopping
        best_loss = float('inf')
        no_improvement_counter = 0
        best_params = None
        # Initialize the random key
        key = self.key
        # create train loader
        for epoch in range(epochs):
            epoch_loss = 0
            # create new key
            key, subkey = jrandom.split(key)
            train_batches = self._training_batches(
                subkey,
                n_steps=self.inner_train_loop_size,
                n_devices=n_devices,
            )
            for batch_indices in train_batches:
                # for pmap to work with batch size, the batch size should be divisible by the number of devices
                key, subkey = jrandom.split(key)
                batch_xs, batch_node_features, batch_global_features = self._batch_from_indices(
                    batch_indices,
                    n_devices=n_devices,
                )
                loss, replicated_params, replicated_opt_state = self.update(
                    replicated_params,
                    jax.random.split(subkey, n_devices),
                    replicated_opt_state,
                    batch_xs,
                    batch_node_features,
                    batch_global_features,
                )
                if replicated_ema_params is not None:
                    replicated_ema_params = self.update_ema_params(
                        replicated_ema_params,
                        replicated_params,
                        self.ema_decay,
                    )
                # jax.debug.print("loss {}",loss)
                # Average loss for this step and accumulate for epoch
                epoch_loss += loss[0]/self.inner_train_loop_size
                # n_loops += 1
            # epoch_loss /= n_loops
            eval_params = replicated_ema_params if replicated_ema_params is not None else replicated_params
            current_params = jax.tree_util.tree_map(lambda x: x[0], eval_params)
            key, validation_key = jrandom.split(key)
            validation_loss = self.validation_loss(current_params, validation_key)
            epoch_loss_value = float(epoch_loss)
            validation_loss_value = None if validation_loss is None else float(validation_loss)
            metric_loss = epoch_loss_value if validation_loss_value is None else validation_loss_value
            current_step = (epoch + 1) * self.inner_train_loop_size
            current_lr = self.learning_rate_at_step(current_step)
            if validation_loss_value is None:
                print(f"Epoch {epoch + 1} train_loss: {epoch_loss_value:.6g} lr: {current_lr:.3e}")
            else:
                print(
                    f"Epoch {epoch + 1} train_loss: {epoch_loss_value:.6g} "
                    f"val_loss: {validation_loss_value:.6g} lr: {current_lr:.3e}"
                )
            if wandb_run is not None:
                log_payload = {
                    "epoch": epoch + 1,
                    "train/loss": epoch_loss_value,
                    "train/lr": current_lr,
                    "train/step": current_step,
                    "best/loss": min(best_loss, metric_loss),
                    "train/ema_decay": self.ema_decay,
                }
                if validation_loss_value is not None:
                    log_payload["validation/loss"] = validation_loss_value
                wandb_run.log(log_payload, step=current_step)
            # Check for improvement
            if metric_loss < best_loss:
                best_loss = metric_loss
                no_improvement_counter = 0
                best_params = jax.tree_util.tree_map(
                    lambda x: x.copy(), eval_params
                )
                # ---- Model checkpointing ----
                if isinstance(self.model_check_point_dir, str):
                    best_params_current = jax.tree_util.tree_map(
                        lambda x: x[0], best_params
                    )
                    best_path = self.save_best_model(best_params_current)
                    if best_path is not None:
                        print(f"Best parameters saved to {best_path}")
                    if self.save_epoch_checkpoints:
                        os.makedirs(self.model_check_point_dir, exist_ok=True)
                        fname = os.path.join(self.model_check_point_dir, f"model_checkpoint_epoch_{epoch}.pkl")
                        save_params(best_params_current, fname)
                        print(f"Best parameters saved at epoch {epoch + 1}")
                # ---- End of model checkpointing ----
            else:
                no_improvement_counter += 1
            # Stop if no improvement over 5 iterations
            if no_improvement_counter >= self.early_stopping_patience:
                print("Stopping early due to no improvement.")
                break
        # Retrieve final trained parameters (take the best parameters)
        if best_params is None:
            best_params = replicated_params
        self.opt_params = jax.tree_util.tree_map(lambda x: x[0], best_params)
        self.params = self.opt_params
        if wandb_run is not None:
            wandb_run.summary["best/loss"] = best_loss
            wandb_run.summary["best/checkpoint_path"] = self.best_checkpoint_path
            wandb_run.finish()
        return

    def fit_streaming(
        self,
        *,
        epochs: int,
        batch_iterator_factory: Callable,
        steps_per_epoch: Optional[int] = None,
        log_every_steps: int = 500,
    ):
        if epochs <= 0:
            self.opt_params = self.params
            return

        n_devices = jax.local_device_count()
        planned_steps_per_epoch = (
            int(steps_per_epoch)
            if steps_per_epoch is not None
            else max(1, int(self.inner_train_loop_size))
        )
        planned_train_steps = int(epochs) * planned_steps_per_epoch
        start_params = self.opt_params if self.opt_params is not None else self.params
        self.params = start_params
        self._configure_optimizer(planned_train_steps=planned_train_steps, params=start_params)
        wandb_run = self._init_wandb(
            epochs=epochs,
            planned_train_steps=planned_train_steps,
        )
        replicated_params = jax.tree_util.tree_map(
            lambda x: jnp.array([x] * n_devices), start_params
        )
        replicated_opt_state = jax.tree_util.tree_map(
            lambda x: jnp.array([x] * n_devices), self.opt_state
        )
        replicated_ema_params = (
            jax.tree_util.tree_map(lambda x: x.copy(), replicated_params)
            if self.ema_decay > 0.0
            else None
        )
        best_loss = float("inf")
        no_improvement_counter = 0
        best_params = None
        key = self.key
        global_batch_size = int(self.batch_size) * int(n_devices)
        global_step = 0

        for epoch in range(epochs):
            epoch_loss = 0.0
            epoch_steps = 0
            iterator = batch_iterator_factory(
                epoch=epoch,
                global_batch_size=global_batch_size,
            )
            for batch_xs, batch_node_features, batch_global_features in iterator:
                if steps_per_epoch is not None and epoch_steps >= steps_per_epoch:
                    break
                key, subkey = jrandom.split(key)
                batch_xs, batch_node_features, batch_global_features = self._reshape_batch_for_devices(
                    batch_xs,
                    batch_node_features,
                    batch_global_features,
                    n_devices=n_devices,
                )
                loss, replicated_params, replicated_opt_state = self.update(
                    replicated_params,
                    jax.random.split(subkey, n_devices),
                    replicated_opt_state,
                    batch_xs,
                    batch_node_features,
                    batch_global_features,
                )
                if replicated_ema_params is not None:
                    replicated_ema_params = self.update_ema_params(
                        replicated_ema_params,
                        replicated_params,
                        self.ema_decay,
                    )
                loss_value = float(loss[0])
                epoch_loss += loss_value
                epoch_steps += 1
                global_step += 1
                if log_every_steps > 0 and global_step % log_every_steps == 0:
                    current_lr = self.learning_rate_at_step(global_step)
                    print(
                        f"step {global_step} epoch {epoch + 1} "
                        f"train_loss: {loss_value:.6g} lr: {current_lr:.3e}"
                    )

            if epoch_steps == 0:
                raise ValueError("Streaming batch iterator did not yield any batches.")

            eval_params = replicated_ema_params if replicated_ema_params is not None else replicated_params
            current_params = jax.tree_util.tree_map(lambda x: x[0], eval_params)
            key, validation_key = jrandom.split(key)
            validation_loss = self.validation_loss(current_params, validation_key)
            epoch_loss_value = epoch_loss / epoch_steps
            validation_loss_value = None if validation_loss is None else float(validation_loss)
            metric_loss = epoch_loss_value if validation_loss_value is None else validation_loss_value
            current_lr = self.learning_rate_at_step(global_step)
            if validation_loss_value is None:
                print(
                    f"Epoch {epoch + 1} train_loss: {epoch_loss_value:.6g} "
                    f"steps: {epoch_steps} lr: {current_lr:.3e}"
                )
            else:
                print(
                    f"Epoch {epoch + 1} train_loss: {epoch_loss_value:.6g} "
                    f"val_loss: {validation_loss_value:.6g} "
                    f"steps: {epoch_steps} lr: {current_lr:.3e}"
                )
            if wandb_run is not None:
                log_payload = {
                    "epoch": epoch + 1,
                    "train/loss": epoch_loss_value,
                    "train/lr": current_lr,
                    "train/step": global_step,
                    "train/epoch_steps": epoch_steps,
                    "best/loss": min(best_loss, metric_loss),
                    "train/ema_decay": self.ema_decay,
                }
                if validation_loss_value is not None:
                    log_payload["validation/loss"] = validation_loss_value
                wandb_run.log(log_payload, step=global_step)

            if metric_loss < best_loss:
                best_loss = metric_loss
                no_improvement_counter = 0
                best_params = jax.tree_util.tree_map(lambda x: x.copy(), eval_params)
                if isinstance(self.model_check_point_dir, str):
                    best_params_current = jax.tree_util.tree_map(lambda x: x[0], best_params)
                    best_path = self.save_best_model(best_params_current)
                    if best_path is not None:
                        print(f"Best parameters saved to {best_path}")
                    if self.save_epoch_checkpoints:
                        os.makedirs(self.model_check_point_dir, exist_ok=True)
                        fname = os.path.join(
                            self.model_check_point_dir,
                            f"model_checkpoint_epoch_{epoch}.pkl",
                        )
                        save_params(best_params_current, fname)
                        print(f"Best parameters saved at epoch {epoch + 1}")
            else:
                no_improvement_counter += 1
            if no_improvement_counter >= self.early_stopping_patience:
                print("Stopping early due to no improvement.")
                break

        if best_params is None:
            best_params = replicated_params
        self.opt_params = jax.tree_util.tree_map(lambda x: x[0], best_params)
        self.params = self.opt_params
        if wandb_run is not None:
            wandb_run.summary["best/loss"] = best_loss
            wandb_run.summary["best/checkpoint_path"] = self.best_checkpoint_path
            wandb_run.finish()
        return
