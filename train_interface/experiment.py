from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import jax.random as jrandom

from probjax._compat import PRNGKeyArray
from probjax.distributions.empirical import Empirical
from probjax.distributions.independent import Independent
from probjax.distributions.sde import VESDE
from train_interface.build_transfomer_model import BuildTransformerModel
from train_interface.config_class import (
    DiffusionConfig,
    SDEConfig,
    SimformerConfig,
    TrainingConfig,
    TransformerConfig,
    set_config_values,
)
from train_interface.data_handling import normalize_data, normalize_with_params
from train_interface.wrapper import SimFormer


def _resolve_repo_path(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_absolute() and candidate.exists():
        return candidate

    repo_root = Path(__file__).resolve().parents[1]
    search_roots = (Path.cwd(), repo_root)
    for root in search_roots:
        resolved = (root / candidate).resolve()
        if resolved.exists():
            return resolved

    raise FileNotFoundError(f"Could not resolve path: {path}")


@dataclass
class ExperimentDataBundle:
    training_data: Any
    raw_data: Any
    means: Any
    stds: Any
    observed_data: Any = None
    observed_training_data: Any = None
    node_features: Any = None
    global_features: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExperimentConfig:
    sde: SDEConfig = field(default_factory=SDEConfig)
    simformer: SimformerConfig = field(default_factory=SimformerConfig)
    transformer: TransformerConfig = field(default_factory=TransformerConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)

    @classmethod
    def from_json(cls, path: str | Path) -> "ExperimentConfig":
        config = cls()
        resolved_path = _resolve_repo_path(path)
        with open(resolved_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)

        set_config_values(config.sde, payload["SDEConfig"])
        set_config_values(config.simformer, payload["SimformerConfig"])
        set_config_values(config.transformer, payload["TransformerConfig"])
        set_config_values(config.training, payload["TrainingConfig"])
        set_config_values(config.diffusion, payload["DiffusionConfig"])
        return config


def build_synthetic_example_metadata(
    raw_values: Any,
    key: PRNGKeyArray,
) -> tuple[Any, Any, Any]:
    raw_values = _ensure_values_shape(raw_values)
    raw_flat = raw_values[..., 0]
    num_samples, num_nodes = raw_flat.shape
    if num_nodes != 5:
        raise ValueError("Synthetic example metadata is defined for the 5-node toy problem only.")

    sigma_key_x1, sigma_key_x2, sigma_key_x3, obs_key_x1, obs_key_x2, obs_key_x3 = jrandom.split(key, 6)

    uncertainty_x1 = jnp.clip(
        0.18 + 0.05 * jrandom.normal(sigma_key_x1, (num_samples,)),
        0.05,
    )
    uncertainty_x2 = jnp.clip(
        0.14 + 0.04 * jrandom.normal(sigma_key_x2, (num_samples,)),
        0.04,
    )
    uncertainty_x3 = jnp.clip(
        0.10 + 0.03 * jrandom.normal(sigma_key_x3, (num_samples,)),
        0.03,
    )

    measurement_flags = jnp.broadcast_to(
        jnp.array([0.0, 0.0, 1.0, 1.0, 1.0], dtype=raw_flat.dtype),
        (num_samples, num_nodes),
    )

    observable_x1 = (raw_flat[:, 2] <= 2.0).astype(raw_flat.dtype)
    observable_x2 = (jnp.abs(raw_flat[:, 3]) <= 1.5).astype(raw_flat.dtype)
    observable_x3 = (raw_flat[:, 4] >= -0.5).astype(raw_flat.dtype)
    observable_flags = jnp.stack(
        [
            jnp.ones((num_samples,), dtype=raw_flat.dtype),
            jnp.ones((num_samples,), dtype=raw_flat.dtype),
            observable_x1,
            observable_x2,
            observable_x3,
        ],
        axis=1,
    )

    measurement_uncertainty = jnp.stack(
        [
            jnp.zeros((num_samples,), dtype=raw_flat.dtype),
            jnp.zeros((num_samples,), dtype=raw_flat.dtype),
            uncertainty_x1,
            uncertainty_x2,
            uncertainty_x3,
        ],
        axis=1,
    )

    observed_flat = raw_flat.at[:, 2].set(
        raw_flat[:, 2] + uncertainty_x1 * jrandom.normal(obs_key_x1, (num_samples,))
    )
    observed_flat = observed_flat.at[:, 3].set(
        raw_flat[:, 3] + uncertainty_x2 * jrandom.normal(obs_key_x2, (num_samples,))
    )
    observed_flat = observed_flat.at[:, 4].set(
        raw_flat[:, 4] + uncertainty_x3 * jrandom.normal(obs_key_x3, (num_samples,))
    )
    observed_data = observed_flat[..., None]

    node_features = jnp.stack(
        [measurement_flags, observable_flags, measurement_uncertainty],
        axis=-1,
    )

    num_observable_measurements = observable_flags[:, 2:].sum(axis=1)
    global_features = jnp.stack(
        [
            num_observable_measurements / 3.0,
            (num_observable_measurements == 3).astype(raw_flat.dtype),
        ],
        axis=-1,
    )
    return observed_data, node_features, global_features


def simulate_synthetic_example_raw_data(
    key1: PRNGKeyArray,
    key2: PRNGKeyArray,
    key3: PRNGKeyArray,
    key4: PRNGKeyArray,
    key5: PRNGKeyArray,
    num_samples: int,
) -> Any:
    theta1 = jrandom.normal(key1, (num_samples, 1)) * 3
    theta2 = jrandom.normal(key4, (num_samples, 1)) * 2

    x1 = 2 * jnp.sin(theta1) + 3 * jnp.cos(theta2) + jrandom.normal(
        key2, (num_samples, 1)
    ) * 0.5
    x2 = 0.1 * theta1**2 + 0.5 * jnp.abs(x1) * jrandom.normal(key3, (num_samples, 1))
    x3 = 0.5 * theta2 + 0.2 * jnp.abs(x2) * jrandom.normal(key5, (num_samples, 1))

    return jnp.concatenate([theta1, theta2, x1, x2, x3], axis=1).reshape(
        num_samples, -1, 1
    )


def generate_synthetic_example_data(
    key: PRNGKeyArray,
    num_samples: int,
    *,
    include_metadata: bool = False,
) -> ExperimentDataBundle:
    key1, key2, key3, key4, key5, metadata_key = jrandom.split(key, 6)
    raw_data = simulate_synthetic_example_raw_data(
        key1,
        key2,
        key3,
        key4,
        key5,
        num_samples,
    )
    observed_data = raw_data
    node_features, global_features = (None, None)
    if include_metadata:
        observed_data, node_features, global_features = build_synthetic_example_metadata(
            raw_data,
            metadata_key,
        )

    return build_joint_data_bundle(
        raw_data,
        observed_values=observed_data,
        node_features=node_features,
        global_features=global_features,
    )


def _ensure_values_shape(values: Any) -> Any:
    values = jnp.asarray(values)
    if values.ndim == 2:
        values = values[..., None]
    if values.ndim != 3 or values.shape[-1] != 1:
        raise ValueError("values must have shape (num_samples, num_nodes) or (num_samples, num_nodes, 1).")
    return values


def _ensure_node_features_shape(node_features: Any, *, expected_samples: int, expected_nodes: int) -> Any:
    if node_features is None:
        return None
    node_features = jnp.asarray(node_features)
    if node_features.ndim != 3:
        raise ValueError("node_features must have shape (num_samples, num_nodes, num_node_features).")
    if node_features.shape[0] != expected_samples or node_features.shape[1] != expected_nodes:
        raise ValueError(
            "node_features must match the leading sample/node dimensions of values."
        )
    if node_features.shape[-1] == 0:
        return None
    return node_features


def _ensure_global_features_shape(global_features: Any, *, expected_samples: int) -> Any:
    if global_features is None:
        return None
    global_features = jnp.asarray(global_features)
    if global_features.ndim == 1:
        global_features = global_features[:, None]
    if global_features.ndim != 2:
        raise ValueError("global_features must have shape (num_samples, num_global_features).")
    if global_features.shape[0] != expected_samples:
        raise ValueError("global_features must match the sample dimension of values.")
    if global_features.shape[-1] == 0:
        return None
    return global_features


def build_joint_data_bundle(
    values: Any,
    *,
    observed_values: Any = None,
    node_features: Any = None,
    global_features: Any = None,
    normalize_values: bool = True,
    means: Any = None,
    stds: Any = None,
    metadata: dict[str, Any] | None = None,
) -> ExperimentDataBundle:
    raw_values = _ensure_values_shape(values)
    observed_values = raw_values if observed_values is None else _ensure_values_shape(observed_values)
    if observed_values.shape != raw_values.shape:
        raise ValueError("observed_values must have the same shape as values.")
    state_values = observed_values
    node_features = _ensure_node_features_shape(
        node_features,
        expected_samples=raw_values.shape[0],
        expected_nodes=raw_values.shape[1],
    )
    global_features = _ensure_global_features_shape(
        global_features,
        expected_samples=raw_values.shape[0],
    )

    if normalize_values:
        if means is None or stds is None:
            training_data, means, stds = normalize_data(state_values)
        else:
            means = jnp.asarray(means)
            stds = jnp.asarray(stds)
            training_data = normalize_with_params(state_values, means, stds)
        observed_training_data = normalize_with_params(observed_values, means, stds)
    else:
        training_data = state_values
        observed_training_data = observed_values
        means = jnp.zeros(state_values.shape[1], dtype=state_values.dtype)
        stds = jnp.ones(state_values.shape[1], dtype=state_values.dtype)

    return ExperimentDataBundle(
        training_data=training_data,
        raw_data=raw_values,
        observed_data=observed_values,
        observed_training_data=observed_training_data,
        means=means,
        stds=stds,
        node_features=node_features,
        global_features=global_features,
        metadata={} if metadata is None else dict(metadata),
    )


class SimformerExperiment:
    def __init__(
        self,
        config: ExperimentConfig,
        data_bundle: ExperimentDataBundle,
        *,
        init_key: PRNGKeyArray,
        checkpoint_dir: str = "model_checkpoint",
        batch_size: int = 1024,
        learning_rate: float = 1e-3,
        inner_train_loop_size: int = 200,
        early_stopping_patience: int = 20,
    ) -> None:
        self.config = config
        self.data_bundle = data_bundle
        self.init_key = init_key
        self.checkpoint_dir = checkpoint_dir
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.inner_train_loop_size = inner_train_loop_size
        self.early_stopping_patience = early_stopping_patience

        self.nodes_max = int(self.data_bundle.training_data.shape[1])
        self.node_ids = jnp.arange(self.nodes_max)

        self._build()

    @classmethod
    def from_synthetic_example(
        cls,
        *,
        config_path: str | Path = "simformer_config.json",
        master_key: PRNGKeyArray | None = None,
        num_samples: int = 2**13,
        include_metadata: bool = False,
        checkpoint_dir: str = "model_checkpoint",
        batch_size: int = 1024,
        learning_rate: float = 1e-3,
        inner_train_loop_size: int = 200,
        early_stopping_patience: int = 20,
    ) -> "SimformerExperiment":
        if master_key is None:
            master_key = jrandom.PRNGKey(5)
        data_key, init_key = jrandom.split(master_key)
        return cls(
            ExperimentConfig.from_json(config_path),
            generate_synthetic_example_data(
                data_key,
                num_samples,
                include_metadata=include_metadata,
            ),
            init_key=init_key,
            checkpoint_dir=checkpoint_dir,
            batch_size=batch_size,
            learning_rate=learning_rate,
            inner_train_loop_size=inner_train_loop_size,
            early_stopping_patience=early_stopping_patience,
        )

    @classmethod
    def from_joint_data(
        cls,
        values: Any,
        *,
        observed_values: Any = None,
        node_features: Any = None,
        global_features: Any = None,
        normalize_values: bool = True,
        metadata: dict[str, Any] | None = None,
        config_path: str | Path = "simformer_config.json",
        init_key: PRNGKeyArray | None = None,
        checkpoint_dir: str = "model_checkpoint",
        batch_size: int = 1024,
        learning_rate: float = 1e-3,
        inner_train_loop_size: int = 200,
        early_stopping_patience: int = 20,
    ) -> "SimformerExperiment":
        if init_key is None:
            init_key = jrandom.PRNGKey(5)
        return cls(
            ExperimentConfig.from_json(config_path),
            build_joint_data_bundle(
                values,
                observed_values=observed_values,
                node_features=node_features,
                global_features=global_features,
                normalize_values=normalize_values,
                metadata=metadata,
            ),
            init_key=init_key,
            checkpoint_dir=checkpoint_dir,
            batch_size=batch_size,
            learning_rate=learning_rate,
            inner_train_loop_size=inner_train_loop_size,
            early_stopping_patience=early_stopping_patience,
        )

    @classmethod
    def from_astro_parquet(
        cls,
        parquet_path: str | Path,
        *,
        theta_columns: list[str] | tuple[str, ...] | None = None,
        observable_columns: list[str] | tuple[str, ...] | None = None,
        max_rows: int | None = 100_000,
        scan_rows: int | None = None,
        batch_rows: int = 16_384,
        seed: int = 0,
        randomize_scan_rows: bool = False,
        include_derived_observables: bool = True,
        dust_column: str | None = "Av_2d_infinity",
        include_detection_global_features: bool = True,
        include_sky_features: bool = False,
        include_source_features: bool = False,
        normalize_global_features: bool = True,
        target_young_fraction: float | None = None,
        young_logage_max: float = 7.8,
        normalize_values: bool = True,
        configure_posterior_mask: bool = True,
        config_path: str | Path = "simformer_config.json",
        init_key: PRNGKeyArray | None = None,
        checkpoint_dir: str = "model_checkpoint",
        batch_size: int = 1024,
        learning_rate: float = 1e-3,
        inner_train_loop_size: int = 200,
        early_stopping_patience: int = 20,
    ) -> "SimformerExperiment":
        from train_interface.astro_data import build_astro_data_bundle

        if init_key is None:
            init_key = jrandom.PRNGKey(5)
        config = ExperimentConfig.from_json(config_path)
        data_bundle = build_astro_data_bundle(
            parquet_path,
            theta_columns=theta_columns,
            observable_columns=observable_columns,
            max_rows=max_rows,
            scan_rows=scan_rows,
            batch_rows=batch_rows,
            seed=seed,
            randomize_scan_rows=randomize_scan_rows,
            include_derived_observables=include_derived_observables,
            dust_column=dust_column,
            include_detection_global_features=include_detection_global_features,
            include_sky_features=include_sky_features,
            include_source_features=include_source_features,
            normalize_global_features=normalize_global_features,
            target_young_fraction=target_young_fraction,
            young_logage_max=young_logage_max,
            normalize_values=normalize_values,
        )
        if configure_posterior_mask:
            config.training.posterior_condition_node_ids = list(
                data_bundle.metadata["observable_node_ids"]
            )
            config.training.posterior_observable_feature_index = int(
                data_bundle.metadata["node_feature_names"].index("observable_flag")
            )
        return cls(
            config,
            data_bundle,
            init_key=init_key,
            checkpoint_dir=checkpoint_dir,
            batch_size=batch_size,
            learning_rate=learning_rate,
            inner_train_loop_size=inner_train_loop_size,
            early_stopping_patience=early_stopping_patience,
        )

    def make_synthetic_test_data(
        self,
        key: PRNGKeyArray,
        num_samples: int,
        *,
        include_metadata: bool | None = None,
    ) -> ExperimentDataBundle:
        if include_metadata is None:
            include_metadata = self.data_bundle.node_features is not None
        key1, key2, key3, key4, key5, metadata_key = jrandom.split(key, 6)
        raw_data = simulate_synthetic_example_raw_data(
            key1,
            key2,
            key3,
            key4,
            key5,
            num_samples,
        )
        observed_data = raw_data
        node_features, global_features = (None, None)
        if include_metadata:
            observed_data, node_features, global_features = build_synthetic_example_metadata(
                raw_data,
                metadata_key,
            )

        return build_joint_data_bundle(
            raw_data,
            observed_values=observed_data,
            node_features=node_features,
            global_features=global_features,
            means=self.data_bundle.means,
            stds=self.data_bundle.stds,
        )

    def _build(self) -> None:
        self.p0 = Independent(Empirical(self.data_bundle.training_data.copy()), 1)
        self.sde = VESDE(
            self.p0,
            sigma_min=self.config.sde.sigma_min,
            sigma_max=self.config.sde.sigma_max,
        )

        self.builder = BuildTransformerModel(
            self.sde,
            self.nodes_max,
            self.config.simformer.dim_value,
            self.config.simformer.dim_id,
            self.config.simformer.dim_condition,
            self.config.transformer.num_heads,
            self.config.transformer.num_layers,
            self.config.transformer.attn_size,
            self.config.transformer.widening_factor,
            self.config.simformer.value_embedding,
        )
        self.init_fn, self.model_fn = self.builder()
        init_batch = self.data_bundle.training_data[:1]
        init_node_features = (
            None if self.data_bundle.node_features is None else self.data_bundle.node_features[:1]
        )
        init_global_features = (
            None if self.data_bundle.global_features is None else self.data_bundle.global_features[:1]
        )
        self.params = self.init_fn(
            self.init_key,
            jnp.ones((init_batch.shape[0],), dtype=init_batch.dtype),
            init_batch,
            self.node_ids,
            jnp.zeros_like(self.node_ids),
            node_features=init_node_features,
            global_features=init_global_features,
        )
        self.param_count = int(
            jax.tree_util.tree_reduce(
                lambda total, value: total + value,
                jax.tree_util.tree_map(lambda leaf: leaf.size, self.params),
                0,
            )
        )
        stratified_batch_mask = None
        if self.config.training.stratified_batching:
            stratified_node_id = int(self.config.training.stratified_batch_node_id)
            if stratified_node_id < 0:
                node_labels = list(self.data_bundle.metadata.get("node_labels", []))
                if "logAge" not in node_labels:
                    raise ValueError(
                        "stratified_batching needs stratified_batch_node_id, "
                        "or a data metadata node_labels entry named 'logAge'."
                    )
                stratified_node_id = node_labels.index("logAge")
            raw_values = jnp.asarray(self.data_bundle.raw_data)[..., 0]
            if stratified_node_id >= raw_values.shape[1]:
                raise ValueError(
                    f"stratified_batch_node_id={stratified_node_id} is outside "
                    f"the node range 0..{raw_values.shape[1] - 1}."
                )
            stratified_batch_mask = (
                raw_values[:, stratified_node_id]
                <= float(self.config.training.stratified_batch_threshold)
            )

        self.model = SimFormer(
            time_steps=self.config.diffusion.time_steps,
            key=self.init_key,
            data=self.data_bundle.training_data,
            node_features=self.data_bundle.node_features,
            global_features=self.data_bundle.global_features,
            sde=self.sde,
            model_fn=self.model_fn,
            params=self.params,
            T_min=self.config.sde.T_min,
            nodes_max=self.nodes_max,
            batch_size=self.batch_size,
            lr=self.learning_rate,
            inner_train_loop_size=self.inner_train_loop_size,
            early_stopping_patience=self.early_stopping_patience,
            model_check_point_dir=self.checkpoint_dir,
            optimizer=self.config.training.optimizer,
            weight_decay=self.config.training.weight_decay,
            lr_schedule=self.config.training.lr_schedule,
            lr_warmup_steps=self.config.training.lr_warmup_steps,
            lr_decay_steps=self.config.training.lr_decay_steps,
            lr_end_fraction=self.config.training.lr_end_fraction,
            ema_decay=self.config.training.ema_decay,
            planned_train_steps=max(1, int(self.config.training.epochs) * int(self.inner_train_loop_size)),
            validation_fraction=self.config.training.validation_fraction,
            validation_steps=self.config.training.validation_steps,
            validation_batch_size=self.config.training.validation_batch_size,
            condition_probability=self.config.training.condition_probability,
            posterior_mask_fraction=self.config.training.posterior_mask_fraction,
            joint_mask_fraction=self.config.training.joint_mask_fraction,
            posterior_condition_node_ids=self.config.training.posterior_condition_node_ids,
            posterior_subset_probability=self.config.training.posterior_subset_probability,
            posterior_observable_feature_index=self.config.training.posterior_observable_feature_index,
            best_model_filename=self.config.training.best_model_filename,
            save_epoch_checkpoints=self.config.training.save_epoch_checkpoints,
            wandb_project=self.config.training.wandb_project,
            wandb_entity=self.config.training.wandb_entity,
            wandb_run_name=self.config.training.wandb_run_name,
            wandb_mode=self.config.training.wandb_mode,
            stratified_batching=self.config.training.stratified_batching,
            stratified_batch_mask=stratified_batch_mask,
            means=self.data_bundle.means,
            stds=self.data_bundle.stds,
        )

    def config_summary(self) -> dict[str, Any]:
        return {
            "sde": self.config.sde,
            "simformer": self.config.simformer,
            "transformer": self.config.transformer,
            "training": self.config.training,
            "diffusion": self.config.diffusion,
            "observed_data_shape": None if self.data_bundle.observed_data is None else tuple(self.data_bundle.observed_data.shape),
            "node_feature_shape": None if self.data_bundle.node_features is None else tuple(self.data_bundle.node_features.shape),
            "global_feature_shape": None if self.data_bundle.global_features is None else tuple(self.data_bundle.global_features.shape),
            "data_metadata": self.data_bundle.metadata,
        }

    def fit(self, epochs: int | None = None) -> SimFormer:
        target_epochs = epochs if epochs is not None else self.config.training.epochs
        self.model.fit(epochs=target_epochs)
        return self.model

    @property
    def best_checkpoint_path(self) -> str | None:
        return self.model.best_checkpoint_path

    def load_best_model(self, path: str | None = None) -> SimFormer:
        self.model.load_best_model(path)
        return self.model

    def load_or_fit(
        self, *, checkpoint_path: str | None = None, epochs: int | None = None
    ) -> SimFormer:
        if checkpoint_path is not None:
            return self.load_best_model(checkpoint_path)
        return self.fit(epochs=epochs)

    def sample(
        self,
        key: PRNGKeyArray,
        shape: tuple[int, ...],
        *,
        node_ids: Any | None = None,
        condition_mask: Any | None = None,
        condition_value: Any | None = None,
        node_features: Any | None = None,
        global_features: Any | None = None,
        edge_mask: Any | None = None,
        replace_conditioned: bool = True,
    ) -> Any:
        if node_ids is None:
            target_nodes = self.node_ids
        else:
            target_nodes = jnp.asarray(node_ids)
        if condition_mask is None:
            condition_mask = jnp.zeros((len(target_nodes),), dtype=int)
        if condition_value is None:
            condition_value = jnp.zeros((len(target_nodes),))
        return self.model.sample(
            key,
            shape,
            node_ids=target_nodes,
            condition_mask=condition_mask,
            condition_value=condition_value,
            node_features=node_features,
            global_features=global_features,
            edge_mask=edge_mask,
            replace_conditioned=replace_conditioned,
        )
