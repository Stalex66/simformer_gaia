from __future__ import annotations

import argparse
import json
import os
import pickle
from dataclasses import asdict
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/simformer_matplotlib_cache")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import haiku as hk
import jax
import jax.numpy as jnp
import jax.random as jrandom
import matplotlib
import numpy as np
import optax

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from probjax.nn.transformers import Transformer
from train_astro_model import DEFAULT_PARQUET_PATH
from train_interface.astro_data import DEFAULT_YOUNG_LOGAGE_MAX, build_astro_data_bundle
from train_interface.experiment import ExperimentConfig


def _none_or_int(value: str) -> int | None:
    if value.lower() in {"none", "null"}:
        return None
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("Value must be positive, or 'none'.")
    return parsed


def _none_or_float(value: str) -> float | None:
    if value.lower() in {"none", "null"}:
        return None
    parsed = float(value)
    if parsed < 0.0:
        raise argparse.ArgumentTypeError("Value must be non-negative, or 'none'.")
    return parsed


def _csv_or_none(value: str | None) -> list[str] | None:
    if value is None or value.strip() == "":
        return None
    if value.lower() in {"none", "null"}:
        return None
    return [part.strip() for part in value.split(",") if part.strip()]


def _float_edges(value: str | None) -> list[float]:
    if value is None or value.strip() == "":
        return [6.0, 6.5, 7.0, 7.5, 7.8, 8.0, 8.5, 9.0, 9.5, 10.0, 10.5]
    return [float(part.strip()) for part in value.split(",") if part.strip()]


def _load_row_indices(path: str | None) -> np.ndarray:
    if path is None or str(path).strip() == "":
        return np.array([], dtype=np.int64)
    source = Path(path).expanduser()
    if source.suffix == ".npz":
        payload = np.load(source)
        key = "global_row_indices" if "global_row_indices" in payload else list(payload.keys())[0]
        return np.asarray(payload[key], dtype=np.int64)
    payload = json.loads(source.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        if "train_global_row_indices" in payload and "validation_global_row_indices" in payload:
            return np.unique(
                np.concatenate(
                    [
                        np.asarray(payload["train_global_row_indices"], dtype=np.int64),
                        np.asarray(payload["validation_global_row_indices"], dtype=np.int64),
                    ]
                )
            )
        for key in ["global_row_indices", "train_global_row_indices", "validation_global_row_indices", "row_indices"]:
            if key in payload:
                payload = payload[key]
                break
    return np.asarray(payload, dtype=np.int64)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a direct transformer regressor p(logAge | observed astro tokens)."
    )
    parser.add_argument("--parquet-path", default=DEFAULT_PARQUET_PATH)
    parser.add_argument("--config-path", default="simformer_config_astro_medium.json")
    parser.add_argument("--output-dir", default="logage_regression_outputs")
    parser.add_argument(
        "--init-checkpoint",
        default=None,
        help="Optional pickled Haiku parameter checkpoint to initialize from. Optimizer state is reset.",
    )
    parser.add_argument(
        "--stats-source-summary",
        default=None,
        help="Optional prior run summary whose normalization stats should be reused.",
    )
    parser.add_argument(
        "--extra-test-exclude-row-indices",
        default=None,
        help="JSON/NPZ row-index list to additionally exclude from the strict test holdout.",
    )
    parser.add_argument("--max-rows", type=_none_or_int, default=100_000)
    parser.add_argument("--scan-rows", type=_none_or_int, default=2_000_000)
    parser.add_argument("--test-rows", type=int, default=4096)
    parser.add_argument("--test-scan-rows", type=int, default=300_000)
    parser.add_argument("--batch-rows", type=int, default=16_384)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--test-seed", type=int, default=1017)
    parser.add_argument("--target-young-fraction", type=_none_or_float, default=None)
    parser.add_argument("--young-logage-max", type=float, default=DEFAULT_YOUNG_LOGAGE_MAX)
    parser.add_argument(
        "--logage-bin-count",
        type=int,
        default=0,
        help="If >0, sample the training set evenly across this many logAge bins.",
    )
    parser.add_argument(
        "--logage-bin-strategy",
        choices=["quantile", "uniform"],
        default="quantile",
        help="Bin definition used by --logage-bin-count.",
    )
    parser.add_argument(
        "--no-logage-bin-replacement",
        action="store_true",
        help="Do not oversample sparse logAge bins when --logage-bin-count is enabled.",
    )
    parser.add_argument(
        "--logage-bin-min",
        type=_none_or_float,
        default=None,
        help="Optional lower edge for uniform logAge bins; lower values are clipped into the first bin.",
    )
    parser.add_argument(
        "--logage-bin-max",
        type=_none_or_float,
        default=None,
        help="Optional upper edge for uniform logAge bins; higher values are clipped into the last bin.",
    )
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--dim-value", type=int, default=None)
    parser.add_argument("--dim-id", type=int, default=None)
    parser.add_argument("--dim-condition", type=int, default=None)
    parser.add_argument("--num-heads", type=int, default=None)
    parser.add_argument("--num-layers", type=int, default=None)
    parser.add_argument("--attn-size", type=int, default=None)
    parser.add_argument("--widening-factor", type=int, default=None)
    parser.add_argument(
        "--value-embedding",
        choices=["repeat", "linear", "mlp"],
        default=None,
        help="How scalar values are embedded into token space.",
    )
    parser.add_argument(
        "--observable-columns",
        default=None,
        help="Comma-separated base observable columns. Defaults to adapter observables.",
    )
    parser.add_argument(
        "--token-feature-mode",
        choices=["full", "values_only", "no_uncertainty", "no_observability"],
        default="full",
        help="Which per-token metadata channels are exposed to the regressor.",
    )
    parser.add_argument(
        "--global-feature-mode",
        choices=["full", "none"],
        default="full",
        help="Whether global metadata features are exposed through the global token.",
    )
    parser.add_argument(
        "--condition-mask-mode",
        choices=["observable", "all"],
        default="observable",
        help="Whether condition embeddings encode observability or are always on.",
    )
    parser.add_argument(
        "--age-bin-edges",
        default=None,
        help="Comma-separated logAge bin edges for binned diagnostics.",
    )
    parser.add_argument("--no-derived-observables", action="store_true")
    parser.add_argument("--dust-column", default="Av_2d_infinity")
    parser.add_argument("--no-detection-global-features", action="store_true")
    parser.add_argument("--no-global-normalization", action="store_true")
    parser.add_argument(
        "--use-filled-undetected-values",
        action="store_true",
        help="Use filled values even for originally undetected observables. Default masks them to zero.",
    )
    return parser.parse_args()


def apply_model_overrides(config: ExperimentConfig, args: argparse.Namespace) -> None:
    for attr, value in [
        ("dim_value", args.dim_value),
        ("dim_id", args.dim_id),
        ("dim_condition", args.dim_condition),
    ]:
        if value is not None:
            setattr(config.simformer, attr, int(value))
    for attr, value in [
        ("num_heads", args.num_heads),
        ("num_layers", args.num_layers),
        ("attn_size", args.attn_size),
        ("widening_factor", args.widening_factor),
    ]:
        if value is not None:
            setattr(config.transformer, attr, int(value))


def save_json(payload: dict[str, Any], path: Path) -> None:
    path.write_text(json.dumps(to_jsonable(payload), indent=2, sort_keys=True), encoding="utf-8")


def to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def load_normalization_stats(summary_path: str | None) -> dict[str, Any]:
    if summary_path is None:
        return {}
    summary = json.loads(Path(summary_path).expanduser().read_text(encoding="utf-8"))
    stats = summary.get("normalization_stats")
    if not stats:
        raise KeyError(
            f"Summary {summary_path} does not contain normalization_stats. "
            "Re-run the source training with the current script."
        )
    return {
        "means": np.asarray(stats["means"], dtype=np.float32),
        "stds": np.asarray(stats["stds"], dtype=np.float32),
        "global_feature_stats": stats["global_feature_stats"],
        "uncertainty_stats": stats["uncertainty_stats"],
    }


def _adamw_decay_mask(params):
    def should_decay(path, value):
        del value
        name = "/".join(str(part) for part in path).lower()
        return "layer_norm" not in name and not name.endswith("/b")

    return jax.tree_util.tree_map_with_path(should_decay, params)


def build_inputs(
    data_bundle,
    *,
    use_filled_undetected_values: bool,
    token_feature_mode: str,
    global_feature_mode: str,
    condition_mask_mode: str,
) -> dict[str, np.ndarray]:
    metadata = data_bundle.metadata
    node_labels = list(metadata["node_labels"])
    observable_node_ids = np.asarray(metadata["observable_node_ids"], dtype=np.int32)
    logage_node_id = int(node_labels.index("logAge"))
    observable_feature_index = int(metadata["node_feature_names"].index("observable_flag"))
    uncertainty_feature_index = int(metadata["node_feature_names"].index("log_uncertainty_norm"))

    x = np.asarray(data_bundle.observed_training_data[:, observable_node_ids, :], dtype=np.float32)
    node_features = np.asarray(data_bundle.node_features[:, observable_node_ids, :], dtype=np.float32).copy()
    observable_flags = node_features[..., observable_feature_index : observable_feature_index + 1]
    if condition_mask_mode == "observable":
        condition_mask = observable_flags.astype(np.float32)
    elif condition_mask_mode == "all":
        condition_mask = np.ones_like(observable_flags, dtype=np.float32)
    else:
        raise ValueError(f"Unknown condition_mask_mode: {condition_mask_mode}")
    if not use_filled_undetected_values:
        x = x * observable_flags

    if token_feature_mode == "full":
        pass
    elif token_feature_mode == "values_only":
        node_features[...] = 0.0
    elif token_feature_mode == "no_uncertainty":
        node_features[..., uncertainty_feature_index] = 0.0
    elif token_feature_mode == "no_observability":
        node_features[..., observable_feature_index] = 0.0
    else:
        raise ValueError(f"Unknown token_feature_mode: {token_feature_mode}")

    target_norm = np.asarray(data_bundle.training_data[:, logage_node_id, 0], dtype=np.float32)
    target_raw = np.asarray(data_bundle.raw_data[:, logage_node_id, 0], dtype=np.float32)
    if global_feature_mode == "full":
        global_features = np.asarray(data_bundle.global_features, dtype=np.float32)
    elif global_feature_mode == "none":
        global_features = np.zeros((x.shape[0], 0), dtype=np.float32)
    else:
        raise ValueError(f"Unknown global_feature_mode: {global_feature_mode}")
    return {
        "x": x,
        "node_ids": observable_node_ids,
        "node_features": node_features,
        "global_features": global_features,
        "condition_mask": condition_mask,
        "target_norm": target_norm,
        "target_raw": target_raw,
        "logage_mean": float(np.asarray(data_bundle.means)[logage_node_id]),
        "logage_std": float(np.asarray(data_bundle.stds)[logage_node_id]),
    }


def make_model(
    config: ExperimentConfig,
    *,
    nodes_max: int,
    token_node_feature_dim: int,
    global_feature_dim: int,
    value_embedding: str,
):
    dim_value = int(config.simformer.dim_value)
    dim_id = int(config.simformer.dim_id)
    dim_condition = int(config.simformer.dim_condition)

    def model_fn(x, node_ids, node_features, global_features, condition_mask):
        batch_size, seq_len, _ = x.shape
        node_ids = node_ids.reshape(1, seq_len)
        node_ids = jnp.broadcast_to(node_ids, (batch_size, seq_len))
        condition_mask = condition_mask.astype(jnp.bool_).reshape(batch_size, seq_len, 1)

        if value_embedding == "repeat":
            value_embeddings = jnp.repeat(x, dim_value, axis=-1)
        elif value_embedding == "linear":
            value_embeddings = hk.Linear(dim_value, name="value_embedding_linear")(x)
        elif value_embedding == "mlp":
            value_embeddings = hk.Sequential(
                [
                    hk.Linear(dim_value, name="value_embedding_hidden"),
                    jax.nn.gelu,
                    hk.Linear(dim_value, name="value_embedding_out"),
                ],
                name="value_embedding_mlp",
            )(x)
        else:
            raise ValueError(f"Unknown value embedding: {value_embedding}")
        id_embeddings = hk.Embed(nodes_max, dim_id, w_init=hk.initializers.RandomNormal(stddev=3.0))(node_ids)
        condition_embedding = hk.get_parameter(
            "condition_embedding",
            shape=(1, 1, dim_condition),
            init=hk.initializers.RandomNormal(stddev=0.5),
        )
        condition_embedding = jnp.broadcast_to(
            condition_embedding * condition_mask,
            (batch_size, seq_len, dim_condition),
        )

        if node_features.shape[-1] != token_node_feature_dim:
            raise ValueError("Unexpected node feature dimension.")
        token_parts = [value_embeddings, id_embeddings, condition_embedding, node_features.astype(x.dtype)]
        x_encoded = jnp.concatenate(token_parts, axis=-1)

        if global_feature_dim > 0:
            if global_features.shape[-1] != global_feature_dim:
                raise ValueError("Unexpected global feature dimension.")
            global_token = hk.Linear(x_encoded.shape[-1], name="global_token_projection")(
                global_features.reshape(batch_size, -1).astype(x.dtype)
            )
            global_token = global_token[:, None, :]
            global_token_embedding = hk.get_parameter(
                "global_token_embedding",
                shape=(1, 1, x_encoded.shape[-1]),
                init=hk.initializers.RandomNormal(stddev=0.5),
            )
            x_encoded = jnp.concatenate([x_encoded, global_token + global_token_embedding], axis=1)

        edge_mask = jnp.ones((batch_size, x_encoded.shape[1], x_encoded.shape[1]), dtype=jnp.bool_)
        transformer = Transformer(
            num_heads=int(config.transformer.num_heads),
            num_layers=int(config.transformer.num_layers),
            attn_size=int(config.transformer.attn_size),
            widening_factor=int(config.transformer.widening_factor),
        )
        h = transformer(x_encoded, context=None, mask=edge_mask)
        pooled = h[:, -1, :] if global_feature_dim > 0 else jnp.mean(h, axis=1)
        return hk.Linear(1, name="logage_head")(pooled)[:, 0]

    return hk.without_apply_rng(hk.transform(model_fn))


def split_indices(n: int, *, validation_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    indices = rng.permutation(np.arange(n, dtype=np.int64))
    val_size = int(round(n * validation_fraction))
    val_size = min(max(val_size, 1), n - 1)
    return indices[val_size:], indices[:val_size]


def iter_batches(indices: np.ndarray, *, batch_size: int, seed: int, shuffle: bool) -> Any:
    rng = np.random.default_rng(seed)
    epoch_indices = rng.permutation(indices) if shuffle else np.asarray(indices)
    for start in range(0, epoch_indices.size, batch_size):
        batch = epoch_indices[start : start + batch_size]
        if batch.size:
            yield batch


def subset(data: dict[str, np.ndarray], indices: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "x": data["x"][indices],
        "node_features": data["node_features"][indices],
        "global_features": data["global_features"][indices],
        "condition_mask": data["condition_mask"][indices],
        "target_norm": data["target_norm"][indices],
        "target_raw": data["target_raw"][indices],
    }


def regression_metrics(pred_raw: np.ndarray, target_raw: np.ndarray, *, young_logage_max: float) -> dict[str, Any]:
    def metrics_for(mask: np.ndarray) -> dict[str, Any]:
        if int(mask.sum()) == 0:
            return {"count": 0}
        residual = pred_raw[mask] - target_raw[mask]
        corr = None
        if int(mask.sum()) > 1 and np.std(pred_raw[mask]) > 0 and np.std(target_raw[mask]) > 0:
            corr = float(np.corrcoef(target_raw[mask], pred_raw[mask])[0, 1])
        return {
            "count": int(mask.sum()),
            "bias": float(np.mean(residual)),
            "mae": float(np.mean(np.abs(residual))),
            "rmse": float(np.sqrt(np.mean(residual**2))),
            "corr": corr,
        }

    young = target_raw <= young_logage_max
    return {
        "all": metrics_for(np.ones_like(target_raw, dtype=bool)),
        "young": metrics_for(young),
        "old": metrics_for(~young),
    }


def binned_regression_metrics(pred_raw: np.ndarray, target_raw: np.ndarray, *, edges: list[float]) -> dict[str, Any]:
    metrics = {}
    for lower, upper in zip(edges[:-1], edges[1:]):
        mask = (target_raw >= lower) & (target_raw < upper)
        if upper == edges[-1]:
            mask = (target_raw >= lower) & (target_raw <= upper)
        label = f"{lower:g}_{upper:g}"
        if int(mask.sum()) == 0:
            metrics[label] = {"count": 0, "lower": float(lower), "upper": float(upper)}
            continue
        residual = pred_raw[mask] - target_raw[mask]
        corr = None
        if int(mask.sum()) > 1 and np.std(pred_raw[mask]) > 0 and np.std(target_raw[mask]) > 0:
            corr = float(np.corrcoef(target_raw[mask], pred_raw[mask])[0, 1])
        metrics[label] = {
            "count": int(mask.sum()),
            "lower": float(lower),
            "upper": float(upper),
            "bias": float(np.mean(residual)),
            "mae": float(np.mean(np.abs(residual))),
            "rmse": float(np.sqrt(np.mean(residual**2))),
            "corr": corr,
        }
    return metrics


def predict_batches(apply_fn, params, data: dict[str, np.ndarray], *, node_ids: np.ndarray, batch_size: int) -> np.ndarray:
    predictions = []
    indices = np.arange(data["x"].shape[0], dtype=np.int64)
    for batch in iter_batches(indices, batch_size=batch_size, seed=0, shuffle=False):
        pred = apply_fn(
            params,
            jnp.asarray(data["x"][batch]),
            jnp.asarray(node_ids),
            jnp.asarray(data["node_features"][batch]),
            jnp.asarray(data["global_features"][batch]),
            jnp.asarray(data["condition_mask"][batch]),
        )
        predictions.append(np.asarray(pred))
    return np.concatenate(predictions, axis=0)


def plot_predictions(pred_raw: np.ndarray, target_raw: np.ndarray, path: Path, *, young_logage_max: float) -> None:
    young = target_raw <= young_logage_max
    fig, ax = plt.subplots(figsize=(6.5, 5.6))
    ax.scatter(target_raw[~young], pred_raw[~young], s=8, alpha=0.35, label="old", color="steelblue")
    ax.scatter(target_raw[young], pred_raw[young], s=18, alpha=0.85, label="young", color="crimson")
    lo = float(min(target_raw.min(), pred_raw.min()))
    hi = float(max(target_raw.max(), pred_raw.max()))
    ax.plot([lo, hi], [lo, hi], color="black", linestyle="--", linewidth=1.2)
    ax.axvline(young_logage_max, color="crimson", linestyle=":", linewidth=1.2)
    ax.axhline(young_logage_max, color="crimson", linestyle=":", linewidth=1.2)
    ax.set_xlabel("true logAge")
    ax.set_ylabel("predicted logAge")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if args.logage_bin_count and args.target_young_fraction is not None:
        raise ValueError("--logage-bin-count and --target-young-fraction are mutually exclusive.")
    age_bin_edges = _float_edges(args.age_bin_edges)
    if len(age_bin_edges) < 2 or any(upper <= lower for lower, upper in zip(age_bin_edges[:-1], age_bin_edges[1:])):
        raise ValueError("--age-bin-edges must contain at least two strictly increasing values.")
    normalization_stats = load_normalization_stats(args.stats_source_summary)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    config = ExperimentConfig.from_json(args.config_path)
    apply_model_overrides(config, args)
    value_embedding = args.value_embedding or config.simformer.value_embedding
    train_bundle = build_astro_data_bundle(
        args.parquet_path,
        observable_columns=_csv_or_none(args.observable_columns),
        max_rows=args.max_rows,
        scan_rows=args.scan_rows,
        batch_rows=args.batch_rows,
        seed=args.seed,
        randomize_scan_rows=True,
        include_derived_observables=not args.no_derived_observables,
        dust_column=None if args.dust_column.lower() in {"none", "null"} else args.dust_column,
        include_detection_global_features=not args.no_detection_global_features,
        normalize_global_features=not args.no_global_normalization,
        target_young_fraction=args.target_young_fraction,
        young_logage_max=args.young_logage_max,
        logage_bin_count=args.logage_bin_count,
        logage_bin_strategy=args.logage_bin_strategy,
        logage_bin_allow_replacement=not args.no_logage_bin_replacement,
        logage_bin_min=args.logage_bin_min,
        logage_bin_max=args.logage_bin_max,
        global_feature_stats=normalization_stats.get("global_feature_stats"),
        uncertainty_stats=normalization_stats.get("uncertainty_stats"),
        means=normalization_stats.get("means"),
        stds=normalization_stats.get("stds"),
        include_global_row_indices=True,
    )
    train_inputs = build_inputs(
        train_bundle,
        use_filled_undetected_values=args.use_filled_undetected_values,
        token_feature_mode=args.token_feature_mode,
        global_feature_mode=args.global_feature_mode,
        condition_mask_mode=args.condition_mask_mode,
    )
    train_sampling_stats = train_bundle.metadata["sampling_stats"]
    print(f"Training data: {tuple(train_bundle.training_data.shape)}")
    print(
        "Sampling strategy: "
        f"{train_sampling_stats['strategy']} "
        f"young_fraction={train_sampling_stats['loaded_young_fraction']:.4f}"
    )
    if args.logage_bin_count:
        print(
            "logAge bins: "
            f"{args.logage_bin_count} {args.logage_bin_strategy} bins, "
            f"replacement_rows={train_sampling_stats['logage_bin_replacement_rows']}"
        )
    train_indices, val_indices = split_indices(
        train_inputs["x"].shape[0],
        validation_fraction=args.validation_fraction,
        seed=args.seed + 1,
    )

    loaded_train_rows = np.asarray(train_bundle.metadata["global_row_indices"], dtype=np.int64)
    train_global_row_indices = loaded_train_rows[train_indices]
    validation_global_row_indices = loaded_train_rows[val_indices]
    extra_test_excluded_rows = _load_row_indices(args.extra_test_exclude_row_indices)
    excluded_rows = np.unique(np.concatenate([loaded_train_rows, extra_test_excluded_rows]))
    test_bundle = build_astro_data_bundle(
        args.parquet_path,
        observable_columns=_csv_or_none(args.observable_columns),
        max_rows=args.test_rows,
        scan_rows=args.test_scan_rows,
        batch_rows=args.batch_rows,
        seed=args.test_seed,
        randomize_scan_rows=True,
        include_derived_observables=not args.no_derived_observables,
        dust_column=None if args.dust_column.lower() in {"none", "null"} else args.dust_column,
        include_detection_global_features=not args.no_detection_global_features,
        normalize_global_features=not args.no_global_normalization,
        global_feature_stats=train_bundle.metadata["global_feature_stats"],
        uncertainty_stats=train_bundle.metadata["uncertainty_stats"],
        target_young_fraction=None,
        young_logage_max=args.young_logage_max,
        logage_bin_count=0,
        exclude_global_row_indices=excluded_rows,
        include_global_row_indices=True,
        means=train_bundle.means,
        stds=train_bundle.stds,
    )
    test_inputs = build_inputs(
        test_bundle,
        use_filled_undetected_values=args.use_filled_undetected_values,
        token_feature_mode=args.token_feature_mode,
        global_feature_mode=args.global_feature_mode,
        condition_mask_mode=args.condition_mask_mode,
    )
    print(f"Strict test holdout rows: {tuple(test_bundle.training_data.shape)}")

    init, apply_fn = make_model(
        config,
        nodes_max=int(train_bundle.training_data.shape[1]),
        token_node_feature_dim=int(train_inputs["node_features"].shape[-1]),
        global_feature_dim=int(train_inputs["global_features"].shape[-1]),
        value_embedding=value_embedding,
    )
    init_batch = subset(train_inputs, train_indices[: min(args.batch_size, train_indices.size)])
    params = init(
        jrandom.PRNGKey(args.seed + 2),
        jnp.asarray(init_batch["x"]),
        jnp.asarray(train_inputs["node_ids"]),
        jnp.asarray(init_batch["node_features"]),
        jnp.asarray(init_batch["global_features"]),
        jnp.asarray(init_batch["condition_mask"]),
    )
    if args.init_checkpoint is not None:
        with Path(args.init_checkpoint).expanduser().open("rb") as handle:
            params = jax.tree_util.tree_map(jnp.asarray, pickle.load(handle))
        print(f"Initialized parameters from: {args.init_checkpoint}")
    param_count = int(sum(np.prod(x.shape) for x in jax.tree_util.tree_leaves(params)))

    steps_per_epoch = max(1, int(np.ceil(train_indices.size / args.batch_size)))
    warmup_steps = min(500, max(1, steps_per_epoch * 2))
    decay_steps = max(warmup_steps + 1, args.epochs * steps_per_epoch)
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=args.learning_rate,
        warmup_steps=warmup_steps,
        decay_steps=decay_steps,
        end_value=args.learning_rate * 0.05,
    )
    optimizer = optax.adamw(
        learning_rate=schedule,
        weight_decay=args.weight_decay,
        mask=_adamw_decay_mask(params),
    )
    opt_state = optimizer.init(params)

    @jax.jit
    def train_step(params, opt_state, x, node_features, global_features, condition_mask, target):
        def loss_fn(current_params):
            pred = apply_fn(
                current_params,
                x,
                jnp.asarray(train_inputs["node_ids"]),
                node_features,
                global_features,
                condition_mask,
            )
            return jnp.mean((pred - target) ** 2)

        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss

    def eval_loss(eval_indices: np.ndarray) -> float:
        losses = []
        for batch in iter_batches(eval_indices, batch_size=args.batch_size, seed=0, shuffle=False):
            batch_data = subset(train_inputs, batch)
            pred = apply_fn(
                params,
                jnp.asarray(batch_data["x"]),
                jnp.asarray(train_inputs["node_ids"]),
                jnp.asarray(batch_data["node_features"]),
                jnp.asarray(batch_data["global_features"]),
                jnp.asarray(batch_data["condition_mask"]),
            )
            loss = jnp.mean((pred - jnp.asarray(batch_data["target_norm"])) ** 2)
            losses.append(float(loss))
        return float(np.mean(losses)) if losses else float("nan")

    best_params = None
    best_val = float("inf")
    epochs_without_improvement = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        train_losses = []
        for batch in iter_batches(train_indices, batch_size=args.batch_size, seed=args.seed + 10_000 + epoch, shuffle=True):
            batch_data = subset(train_inputs, batch)
            params, opt_state, loss = train_step(
                params,
                opt_state,
                jnp.asarray(batch_data["x"]),
                jnp.asarray(batch_data["node_features"]),
                jnp.asarray(batch_data["global_features"]),
                jnp.asarray(batch_data["condition_mask"]),
                jnp.asarray(batch_data["target_norm"]),
            )
            train_losses.append(float(loss))
        val_loss = eval_loss(val_indices)
        train_loss = float(np.mean(train_losses))
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(f"epoch={epoch:04d} train_loss={train_loss:.6f} val_loss={val_loss:.6f}")
        if val_loss < best_val:
            best_val = val_loss
            best_params = jax.device_get(params)
            epochs_without_improvement = 0
            with (output_dir / "best_logage_regressor.pkl").open("wb") as handle:
                pickle.dump(best_params, handle)
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= args.patience:
            print(f"Early stopping at epoch {epoch}; best_val={best_val:.6f}")
            break

    if best_params is None:
        best_params = jax.device_get(params)
    params = jax.tree_util.tree_map(jnp.asarray, best_params)
    train_pred_norm = predict_batches(apply_fn, params, subset(train_inputs, train_indices), node_ids=train_inputs["node_ids"], batch_size=args.batch_size)
    val_pred_norm = predict_batches(apply_fn, params, subset(train_inputs, val_indices), node_ids=train_inputs["node_ids"], batch_size=args.batch_size)
    test_pred_norm = predict_batches(apply_fn, params, test_inputs, node_ids=train_inputs["node_ids"], batch_size=args.batch_size)

    logage_mean = train_inputs["logage_mean"]
    logage_std = train_inputs["logage_std"]
    train_pred_raw = train_pred_norm * logage_std + logage_mean
    val_pred_raw = val_pred_norm * logage_std + logage_mean
    test_pred_raw = test_pred_norm * logage_std + logage_mean

    train_target_raw = train_inputs["target_raw"][train_indices]
    val_target_raw = train_inputs["target_raw"][val_indices]
    test_target_raw = test_inputs["target_raw"]
    plot_predictions(test_pred_raw, test_target_raw, output_dir / "test_logage_prediction.png", young_logage_max=args.young_logage_max)
    test_global_row_indices = np.asarray(test_bundle.metadata["global_row_indices"], dtype=np.int64)
    np.savez_compressed(
        output_dir / "logage_predictions.npz",
        train_pred_raw=train_pred_raw,
        train_target_raw=train_target_raw,
        train_global_row_indices=train_global_row_indices,
        validation_pred_raw=val_pred_raw,
        validation_target_raw=val_target_raw,
        validation_global_row_indices=validation_global_row_indices,
        test_pred_raw=test_pred_raw,
        test_target_raw=test_target_raw,
        test_global_row_indices=test_global_row_indices,
    )

    summary = {
        "args": vars(args),
        "config": {
            "simformer": asdict(config.simformer),
            "transformer": asdict(config.transformer),
            "value_embedding": value_embedding,
        },
        "param_count": param_count,
        "train_rows": int(train_indices.size),
        "validation_rows": int(val_indices.size),
        "test_rows": int(test_target_raw.size),
        "strict_test_holdout": True,
        "excluded_training_row_count": int(loaded_train_rows.size),
        "extra_test_excluded_row_count": int(extra_test_excluded_rows.size),
        "total_test_excluded_row_count": int(excluded_rows.size),
        "used_filled_undetected_values": bool(args.use_filled_undetected_values),
        "token_feature_mode": args.token_feature_mode,
        "global_feature_mode": args.global_feature_mode,
        "condition_mask_mode": args.condition_mask_mode,
        "node_ids": train_inputs["node_ids"].astype(int).tolist(),
        "node_labels": [train_bundle.metadata["node_labels"][int(idx)] for idx in train_inputs["node_ids"]],
        "train_global_row_indices": train_global_row_indices.astype(int).tolist(),
        "validation_global_row_indices": validation_global_row_indices.astype(int).tolist(),
        "test_global_row_indices": test_global_row_indices.astype(int).tolist(),
        "history": history,
        "best_val_loss": best_val,
        "metrics": {
            "train": regression_metrics(train_pred_raw, train_target_raw, young_logage_max=args.young_logage_max),
            "validation": regression_metrics(val_pred_raw, val_target_raw, young_logage_max=args.young_logage_max),
            "test": regression_metrics(test_pred_raw, test_target_raw, young_logage_max=args.young_logage_max),
        },
        "age_bin_edges": age_bin_edges,
        "age_bin_metrics": {
            "train": binned_regression_metrics(train_pred_raw, train_target_raw, edges=age_bin_edges),
            "validation": binned_regression_metrics(val_pred_raw, val_target_raw, edges=age_bin_edges),
            "test": binned_regression_metrics(test_pred_raw, test_target_raw, edges=age_bin_edges),
        },
        "plots": {
            "test_logage_prediction": str(output_dir / "test_logage_prediction.png"),
        },
        "prediction_file": str(output_dir / "logage_predictions.npz"),
        "normalization_stats": {
            "means": np.asarray(train_bundle.means).astype(float).tolist(),
            "stds": np.asarray(train_bundle.stds).astype(float).tolist(),
            "global_feature_stats": train_bundle.metadata["global_feature_stats"],
            "uncertainty_stats": train_bundle.metadata["uncertainty_stats"],
        },
        "train_sampling_stats": train_bundle.metadata["sampling_stats"],
        "test_sampling_stats": test_bundle.metadata["sampling_stats"],
    }
    save_json(summary, output_dir / "logage_regression_summary.json")
    print(f"Saved outputs to {output_dir}")


if __name__ == "__main__":
    main()
