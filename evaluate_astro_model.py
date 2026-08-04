from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/simformer_matplotlib_cache")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")

import corner
import jax.numpy as jnp
import jax.random as jrandom
import matplotlib.pyplot as plt
import numpy as np
import tarp

from train_interface.astro_data import DEFAULT_YOUNG_LOGAGE_MAX, build_astro_data_bundle
from train_interface.config_class import set_config_values
from train_interface.experiment import ExperimentConfig, ExperimentDataBundle, SimformerExperiment


POSTERIOR_SAMPLE_COLOR = "crimson"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate an astro Simformer checkpoint.")
    parser.add_argument("--checkpoint", default="model_checkpoint_astro_faithful/best_model.pkl")
    parser.add_argument("--setup-json", default=None, help="Defaults to <checkpoint-dir>/astro_training_setup.json.")
    parser.add_argument("--output-dir", default="evaluation_outputs_astro")
    parser.add_argument("--test-rows", type=int, default=2048)
    parser.add_argument("--test-scan-rows", type=int, default=200_000)
    parser.add_argument("--test-seed", type=int, default=1005)
    parser.add_argument(
        "--test-source",
        choices=["draw", "validation"],
        default="draw",
        help=(
            "Use a fresh parquet draw or reconstruct the exact validation subset excluded "
            "by train_astro_model_streaming.py."
        ),
    )
    parser.add_argument("--sample-time-steps", type=int, default=256)
    parser.add_argument("--condition-subset-probability", type=float, default=1.0)
    parser.add_argument(
        "--strict-holdout",
        action="store_true",
        help="Reconstruct training parquet row IDs and exclude them from the test draw.",
    )
    parser.add_argument("--corner-cases", type=int, default=4)
    parser.add_argument("--corner-splits", choices=["both", "young", "old"], default="both")
    parser.add_argument("--corner-samples", type=int, default=256)
    parser.add_argument("--corner-theta-columns", default="feh,m_init,logAge,Av")
    parser.add_argument("--posterior-mean-cases", type=int, default=32)
    parser.add_argument("--posterior-mean-samples", type=int, default=128)
    parser.add_argument("--tarp-cases", type=int, default=24)
    parser.add_argument("--tarp-samples", type=int, default=128)
    parser.add_argument("--tarp-alpha-bins", type=int, default=0)
    parser.add_argument("--tarp-bootstrap", type=int, default=32)
    parser.add_argument(
        "--young-probability-cases",
        type=int,
        default=0,
        help="Number of unselected test cases used to calibrate P(logAge <= threshold); 0 disables it.",
    )
    parser.add_argument("--young-probability-samples", type=int, default=128)
    parser.add_argument("--young-probability-bins", type=int, default=10)
    parser.add_argument("--young-probability-progress-every", type=int, default=25)
    parser.add_argument("--young-logage-max", type=float, default=DEFAULT_YOUNG_LOGAGE_MAX)
    parser.add_argument("--eval-seed", type=int, default=900)
    return parser.parse_args()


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


def save_json(payload: dict[str, Any], path: Path) -> None:
    path.write_text(json.dumps(to_jsonable(payload), indent=2, sort_keys=True), encoding="utf-8")


def config_from_setup(setup: dict[str, Any]) -> ExperimentConfig:
    config = ExperimentConfig()
    payload = setup["config"]
    set_config_values(config.sde, payload["SDEConfig"])
    set_config_values(config.simformer, payload["SimformerConfig"])
    set_config_values(config.transformer, payload["TransformerConfig"])
    set_config_values(config.training, payload["TrainingConfig"])
    set_config_values(config.diffusion, payload["DiffusionConfig"])
    config.training.wandb_project = ""
    return config


def _base_observable_columns(metadata: dict[str, Any]) -> list[str]:
    columns = metadata["observable_columns"]
    kinds = metadata["observable_kinds"]
    return [column for column, kind in zip(columns, kinds) if kind == "column"]


def _data_build_args_from_setup(setup: dict[str, Any]) -> dict[str, Any]:
    metadata = setup["data_metadata"]
    build_args = dict(setup.get("data_build_args", {}))
    if not build_args:
        build_args = {
            "parquet_path": metadata["source_path"],
            "theta_columns": metadata["theta_columns"],
            "observable_columns": _base_observable_columns(metadata),
            "max_rows": metadata["max_rows"],
            "scan_rows": metadata.get("scan_rows"),
            "batch_rows": metadata.get("batch_rows", 16_384),
            "seed": metadata.get("seed", 5),
            "randomize_scan_rows": metadata.get("randomize_scan_rows", False),
            "include_derived_observables": metadata.get("include_derived_observables", True),
            "dust_column": metadata.get("dust_column"),
            "include_detection_global_features": metadata.get("include_detection_global_features", True),
            "normalize_global_features": metadata.get("normalize_global_features", True),
            "target_young_fraction": metadata.get("sampling_stats", {}).get("target_young_fraction"),
            "young_logage_max": metadata.get("sampling_stats", {}).get("young_logage_max", DEFAULT_YOUNG_LOGAGE_MAX),
            "normalize_values": True,
        }
    if build_args.get("streaming_full_parquet"):
        build_args = dict(build_args)
        build_args["max_rows"] = build_args.get("init_rows", 2048)
        build_args["scan_rows"] = build_args.get("init_scan_rows", build_args.get("stream_batch_rows", 65_536))
        build_args["batch_rows"] = build_args.get("stream_batch_rows", build_args.get("batch_rows", 65_536))
        build_args["randomize_scan_rows"] = True
    return build_args


def _astro_feature_stats_from_setup(setup: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    if "streaming_stats" in setup:
        stats = setup["streaming_stats"]
        return stats["global_feature_stats"], stats["uncertainty_stats"]
    metadata = setup["data_metadata"]
    return metadata["global_feature_stats"], metadata["uncertainty_stats"]


def _normalization_from_setup(setup: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    if "value_normalization" not in setup:
        raise ValueError(
            "The setup JSON does not contain value_normalization. "
            "Retrain or rerun train_astro_model.py after the normalization metadata patch."
        )
    value_norm = setup["value_normalization"]
    return (
        np.asarray(value_norm["means"], dtype=np.float32),
        np.asarray(value_norm["stds"], dtype=np.float32),
    )


def build_training_bundle_from_setup(
    setup: dict[str, Any],
    *,
    include_global_row_indices: bool = False,
) -> ExperimentDataBundle:
    build_args = _data_build_args_from_setup(setup)
    means, stds = _normalization_from_setup(setup)
    global_feature_stats, uncertainty_stats = _astro_feature_stats_from_setup(setup)
    return build_astro_data_bundle(
        build_args["parquet_path"],
        theta_columns=build_args.get("theta_columns"),
        observable_columns=build_args.get("observable_columns"),
        max_rows=build_args.get("max_rows"),
        scan_rows=build_args.get("scan_rows"),
        batch_rows=build_args.get("batch_rows", 16_384),
        seed=build_args.get("seed", 5),
        randomize_scan_rows=build_args.get("randomize_scan_rows", False),
        include_derived_observables=build_args.get("include_derived_observables", True),
        dust_column=build_args.get("dust_column", "Av_2d_infinity"),
        include_detection_global_features=build_args.get("include_detection_global_features", True),
        normalize_global_features=build_args.get("normalize_global_features", True),
        global_feature_stats=global_feature_stats,
        uncertainty_stats=uncertainty_stats,
        target_young_fraction=build_args.get("target_young_fraction"),
        young_logage_max=build_args.get("young_logage_max", DEFAULT_YOUNG_LOGAGE_MAX),
        include_global_row_indices=include_global_row_indices,
        normalize_values=True,
        means=means,
        stds=stds,
    )


def build_test_bundle_from_setup(
    setup: dict[str, Any],
    *,
    test_rows: int,
    test_scan_rows: int,
    test_seed: int,
    young_logage_max: float,
    exclude_global_row_indices: np.ndarray | None = None,
    include_global_row_indices: bool = False,
) -> ExperimentDataBundle:
    build_args = _data_build_args_from_setup(setup)
    means, stds = _normalization_from_setup(setup)
    global_feature_stats, uncertainty_stats = _astro_feature_stats_from_setup(setup)
    return build_astro_data_bundle(
        build_args["parquet_path"],
        theta_columns=build_args.get("theta_columns"),
        observable_columns=build_args.get("observable_columns"),
        max_rows=test_rows,
        scan_rows=test_scan_rows,
        batch_rows=build_args.get("batch_rows", 16_384),
        seed=test_seed,
        randomize_scan_rows=True,
        include_derived_observables=build_args.get("include_derived_observables", True),
        dust_column=build_args.get("dust_column", "Av_2d_infinity"),
        include_detection_global_features=build_args.get("include_detection_global_features", True),
        normalize_global_features=build_args.get("normalize_global_features", True),
        global_feature_stats=global_feature_stats,
        uncertainty_stats=uncertainty_stats,
        target_young_fraction=None,
        young_logage_max=young_logage_max,
        exclude_global_row_indices=exclude_global_row_indices,
        include_global_row_indices=include_global_row_indices,
        normalize_values=True,
        means=means,
        stds=stds,
    )


def build_streaming_validation_bundle_from_setup(setup: dict[str, Any]) -> ExperimentDataBundle:
    metadata = setup.get("validation_metadata")
    if not metadata or not metadata.get("global_row_indices"):
        raise ValueError(
            "The setup JSON does not contain saved streaming validation row IDs. "
            "Use --test-source draw with a genuinely independent parquet, or evaluate a checkpoint "
            "whose astro_training_setup.json contains validation_metadata.global_row_indices."
        )

    means, stds = _normalization_from_setup(setup)
    global_feature_stats, uncertainty_stats = _astro_feature_stats_from_setup(setup)
    bundle = build_astro_data_bundle(
        metadata["source_path"],
        theta_columns=metadata.get("theta_columns"),
        observable_columns=_base_observable_columns(metadata),
        max_rows=metadata.get("max_rows", metadata.get("rows_loaded")),
        scan_rows=metadata.get("scan_rows"),
        batch_rows=metadata.get("batch_rows", 65_536),
        seed=metadata.get("seed", 10_005),
        randomize_scan_rows=metadata.get("randomize_scan_rows", True),
        include_derived_observables=metadata.get("include_derived_observables", True),
        dust_column=metadata.get("dust_column", "Av_2d_infinity"),
        include_detection_global_features=metadata.get("include_detection_global_features", True),
        normalize_global_features=metadata.get("normalize_global_features", True),
        global_feature_stats=global_feature_stats,
        uncertainty_stats=uncertainty_stats,
        target_young_fraction=metadata.get("sampling_stats", {}).get("target_young_fraction"),
        young_logage_max=metadata.get("sampling_stats", {}).get(
            "young_logage_max", DEFAULT_YOUNG_LOGAGE_MAX
        ),
        include_global_row_indices=True,
        normalize_values=True,
        means=means,
        stds=stds,
    )
    expected = np.asarray(metadata["global_row_indices"], dtype=np.int64)
    actual = np.asarray(bundle.metadata["global_row_indices"], dtype=np.int64)
    if not np.array_equal(actual, expected):
        raise ValueError(
            "Reconstructed validation rows do not match the row IDs saved during streaming training. "
            "Check that the parquet file and setup JSON are the original training artifacts."
        )
    return bundle


def training_young_fraction_from_setup(setup: dict[str, Any]) -> float | None:
    if "streaming_stats" in setup:
        value = setup["streaming_stats"].get("young_fraction")
    else:
        value = setup.get("data_metadata", {}).get("sampling_stats", {}).get("loaded_young_fraction")
    return None if value is None else float(value)


def node_metadata(data_bundle: ExperimentDataBundle) -> tuple[list[str], np.ndarray, np.ndarray, int]:
    metadata = data_bundle.metadata
    node_labels = list(metadata["node_labels"])
    theta_node_ids = np.asarray(metadata["theta_node_ids"], dtype=np.int32)
    observable_node_ids = np.asarray(metadata["observable_node_ids"], dtype=np.int32)
    observable_feature_index = int(metadata["node_feature_names"].index("observable_flag"))
    return node_labels, theta_node_ids, observable_node_ids, observable_feature_index


def get_case_context(
    data_bundle: ExperimentDataBundle,
    case_index: int,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    node_features = None if data_bundle.node_features is None else np.asarray(data_bundle.node_features[case_index])
    global_features = None if data_bundle.global_features is None else np.asarray(data_bundle.global_features[case_index])
    return node_features, global_features


def get_condition_node_ids(data_bundle: ExperimentDataBundle, case_index: int) -> np.ndarray:
    _, _, observable_node_ids, observable_feature_index = node_metadata(data_bundle)
    node_features, _ = get_case_context(data_bundle, case_index)
    if node_features is None:
        return observable_node_ids.copy()
    observable = node_features[observable_node_ids, observable_feature_index] > 0.5
    return observable_node_ids[observable]


def subset_condition_node_ids(
    node_ids: np.ndarray,
    *,
    rng: np.random.Generator,
    subset_probability: float,
) -> np.ndarray:
    if node_ids.size == 0 or subset_probability >= 1.0:
        return node_ids
    keep = rng.random(node_ids.size) < subset_probability
    if not np.any(keep):
        keep[int(rng.integers(0, node_ids.size))] = True
    return node_ids[keep]


def make_conditioning(
    experiment: SimformerExperiment,
    data_bundle: ExperimentDataBundle,
    case_index: int,
    condition_node_ids: np.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    normalized_values = np.asarray(data_bundle.observed_training_data[case_index, :, 0], dtype=np.float32)
    condition_mask = np.zeros((experiment.nodes_max,), dtype=np.int32)
    condition_value = np.zeros((experiment.nodes_max,), dtype=np.float32)
    condition_mask[condition_node_ids] = 1
    condition_value[condition_node_ids] = normalized_values[condition_node_ids]
    return jnp.asarray(condition_mask), jnp.asarray(condition_value)


def sample_case(
    experiment: SimformerExperiment,
    data_bundle: ExperimentDataBundle,
    *,
    key: jnp.ndarray,
    case_index: int,
    num_samples: int,
    condition_node_ids: np.ndarray,
) -> np.ndarray:
    node_features, global_features = get_case_context(data_bundle, case_index)
    condition_mask, condition_value = make_conditioning(
        experiment,
        data_bundle,
        case_index,
        np.asarray(condition_node_ids, dtype=np.int32),
    )
    samples = experiment.sample(
        key,
        (int(num_samples),),
        condition_mask=condition_mask,
        condition_value=condition_value,
        node_features=node_features,
        global_features=global_features,
    )
    return np.asarray(samples[:, -1])


def logage_masks(data_bundle: ExperimentDataBundle, young_logage_max: float) -> tuple[np.ndarray, np.ndarray]:
    node_labels = list(data_bundle.metadata["node_labels"])
    if "logAge" not in node_labels:
        raise ValueError("The astro bundle has no logAge node.")
    logage_idx = node_labels.index("logAge")
    logage = np.asarray(data_bundle.raw_data[:, logage_idx, 0])
    young = logage <= young_logage_max
    return young, ~young


def select_cases(
    data_bundle: ExperimentDataBundle,
    *,
    candidate_mask: np.ndarray,
    max_cases: int,
    seed: int,
) -> np.ndarray:
    candidates = np.flatnonzero(candidate_mask)
    candidates = np.asarray(
        [case_index for case_index in candidates if get_condition_node_ids(data_bundle, int(case_index)).size > 0],
        dtype=np.int32,
    )
    if candidates.size == 0:
        return candidates
    rng = np.random.default_rng(seed)
    size = min(int(max_cases), candidates.size)
    return rng.choice(candidates, size=size, replace=False).astype(np.int32)


def plot_logage_distribution(
    data_bundle: ExperimentDataBundle,
    output_dir: Path,
    *,
    young_logage_max: float,
) -> dict[str, Any]:
    node_labels = list(data_bundle.metadata["node_labels"])
    logage_idx = node_labels.index("logAge")
    logage = np.asarray(data_bundle.raw_data[:, logage_idx, 0])
    young = logage <= young_logage_max
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.hist(logage, bins=60, color="steelblue", alpha=0.8)
    ax.axvline(young_logage_max, color="crimson", linestyle="--", linewidth=2, label=f"logAge <= {young_logage_max:g}")
    ax.set_xlabel("logAge")
    ax.set_ylabel("count")
    ax.set_title("Astro evaluation subset logAge distribution")
    ax.legend()
    fig.tight_layout()
    path = output_dir / "test_logage_distribution.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return {
        "plot": str(path),
        "young_count": int(young.sum()),
        "old_count": int((~young).sum()),
        "young_fraction": float(young.mean()) if young.size else 0.0,
    }


def plot_corner_cases(
    experiment: SimformerExperiment,
    data_bundle: ExperimentDataBundle,
    output_dir: Path,
    *,
    split_name: str,
    case_indices: np.ndarray,
    theta_columns: list[str],
    num_samples: int,
    subset_probability: float,
    seed: int,
) -> list[dict[str, Any]]:
    node_labels, theta_node_ids, _, _ = node_metadata(data_bundle)
    theta_ids_by_label = {node_labels[node_id]: int(node_id) for node_id in theta_node_ids}
    plot_node_ids = np.asarray(
        [theta_ids_by_label[label] for label in theta_columns if label in theta_ids_by_label],
        dtype=np.int32,
    )
    if plot_node_ids.size == 0:
        plot_node_ids = theta_node_ids
    plot_labels = [node_labels[node_id] for node_id in plot_node_ids]
    rng = np.random.default_rng(seed)
    summaries = []
    for offset, case_index in enumerate(case_indices):
        condition_node_ids = get_condition_node_ids(data_bundle, int(case_index))
        condition_node_ids = subset_condition_node_ids(
            condition_node_ids,
            rng=rng,
            subset_probability=subset_probability,
        )
        samples = sample_case(
            experiment,
            data_bundle,
            key=jrandom.PRNGKey(seed + 10_000 + offset),
            case_index=int(case_index),
            num_samples=int(num_samples),
            condition_node_ids=condition_node_ids,
        )
        posterior = samples[:, plot_node_ids]
        true_values = np.asarray(data_bundle.raw_data[int(case_index), plot_node_ids, 0])
        conditioned_labels = [node_labels[node_id] for node_id in condition_node_ids]
        fig = corner.corner(
            posterior,
            labels=plot_labels,
            truths=true_values,
            truth_color="black",
            color=POSTERIOR_SAMPLE_COLOR,
            show_titles=True,
            title_quantiles=[0.16, 0.5, 0.84],
            plot_datapoints=True,
            fill_contours=True,
        )
        path = output_dir / f"corner_{split_name}_case_{int(case_index):06d}.png"
        fig.suptitle(f"{split_name} case {int(case_index)}", y=1.02)
        fig.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        summaries.append(
            {
                "split": split_name,
                "case_index": int(case_index),
                "theta_columns": plot_labels,
                "conditioned_node_count": int(condition_node_ids.size),
                "conditioned_nodes": conditioned_labels,
                "true_theta": true_values.round(6).tolist(),
                "posterior_mean": posterior.mean(axis=0).round(6).tolist(),
                "posterior_std": posterior.std(axis=0).round(6).tolist(),
                "plot": str(path),
            }
        )
    return summaries


def posterior_mean_diagnostic(
    experiment: SimformerExperiment,
    data_bundle: ExperimentDataBundle,
    output_dir: Path,
    *,
    case_indices: np.ndarray,
    num_samples: int,
    seed: int,
) -> dict[str, Any]:
    node_labels, theta_node_ids, _, _ = node_metadata(data_bundle)
    if case_indices.size == 0:
        return {"case_count": 0, "skipped": True}

    true_theta = []
    mean_theta = []
    for offset, case_index in enumerate(case_indices):
        condition_node_ids = get_condition_node_ids(data_bundle, int(case_index))
        samples = sample_case(
            experiment,
            data_bundle,
            key=jrandom.PRNGKey(seed + 20_000 + offset),
            case_index=int(case_index),
            num_samples=int(num_samples),
            condition_node_ids=condition_node_ids,
        )
        true_theta.append(np.asarray(data_bundle.raw_data[int(case_index), theta_node_ids, 0]))
        mean_theta.append(samples[:, theta_node_ids].mean(axis=0))
    true_theta = np.asarray(true_theta)
    mean_theta = np.asarray(mean_theta)

    metrics = {}
    for dim, node_id in enumerate(theta_node_ids):
        residual = mean_theta[:, dim] - true_theta[:, dim]
        metrics[node_labels[node_id]] = {
            "bias": float(np.mean(residual)),
            "rmse": float(np.sqrt(np.mean(residual**2))),
            "corr": None if true_theta.shape[0] < 2 else float(np.corrcoef(true_theta[:, dim], mean_theta[:, dim])[0, 1]),
        }

    ncols = 4
    nrows = int(np.ceil(len(theta_node_ids) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.0 * ncols, 3.6 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for dim, node_id in enumerate(theta_node_ids):
        ax = axes[dim]
        ax.scatter(true_theta[:, dim], mean_theta[:, dim], s=18, color="C2", alpha=0.75)
        lo = min(true_theta[:, dim].min(), mean_theta[:, dim].min())
        hi = max(true_theta[:, dim].max(), mean_theta[:, dim].max())
        ax.plot([lo, hi], [lo, hi], color="black", linestyle="--", linewidth=1.0)
        ax.set_xlabel(f"true {node_labels[node_id]}")
        ax.set_ylabel("posterior mean")
        ax.grid(alpha=0.25)
    for ax in axes[len(theta_node_ids):]:
        ax.axis("off")
    fig.suptitle("Posterior mean vs truth")
    fig.tight_layout()
    path = output_dir / "posterior_mean_vs_truth.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    return {
        "case_count": int(case_indices.size),
        "case_indices": case_indices.astype(int).tolist(),
        "metrics": metrics,
        "plot": str(path),
    }


def binary_calibration_metrics(
    probabilities: np.ndarray,
    labels: np.ndarray,
    *,
    num_bins: int,
) -> dict[str, Any]:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.bool_)
    if probabilities.ndim != 1 or labels.ndim != 1 or probabilities.size != labels.size:
        raise ValueError("probabilities and labels must be one-dimensional arrays of equal length.")
    if probabilities.size == 0:
        raise ValueError("At least one probability is required.")
    if int(num_bins) <= 0:
        raise ValueError("num_bins must be positive.")
    if not np.all(np.isfinite(probabilities)):
        raise ValueError("probabilities must be finite.")
    if np.any((probabilities < 0.0) | (probabilities > 1.0)):
        raise ValueError("probabilities must lie in [0, 1].")

    order = np.argsort(probabilities, kind="mergesort")
    groups = np.array_split(order, min(int(num_bins), probabilities.size))
    bins = []
    expected_calibration_error = 0.0
    for group in groups:
        group_probabilities = probabilities[group]
        group_labels = labels[group]
        mean_probability = float(group_probabilities.mean())
        observed_fraction = float(group_labels.mean())
        count = int(group.size)
        standard_error = float(
            np.sqrt(observed_fraction * (1.0 - observed_fraction) / max(1, count))
        )
        confidence_z = 1.959963984540054
        confidence_denominator = 1.0 + confidence_z**2 / count
        confidence_center = (
            observed_fraction + confidence_z**2 / (2.0 * count)
        ) / confidence_denominator
        confidence_half_width = confidence_z / confidence_denominator * np.sqrt(
            observed_fraction * (1.0 - observed_fraction) / count
            + confidence_z**2 / (4.0 * count**2)
        )
        expected_calibration_error += count / probabilities.size * abs(
            mean_probability - observed_fraction
        )
        bins.append(
            {
                "count": count,
                "probability_min": float(group_probabilities.min()),
                "probability_max": float(group_probabilities.max()),
                "mean_probability": mean_probability,
                "observed_young_fraction": observed_fraction,
                "observed_young_standard_error": standard_error,
                "observed_young_lower_95pct": float(
                    max(0.0, confidence_center - confidence_half_width)
                ),
                "observed_young_upper_95pct": float(
                    min(1.0, confidence_center + confidence_half_width)
                ),
            }
        )

    clipped = np.clip(probabilities, 1e-7, 1.0 - 1e-7)
    float_labels = labels.astype(np.float64)
    observed_fraction = float(float_labels.mean())
    mean_probability = float(probabilities.mean())
    return {
        "case_count": int(probabilities.size),
        "young_count": int(labels.sum()),
        "observed_young_fraction": observed_fraction,
        "mean_predicted_young_probability": mean_probability,
        "mean_probability_minus_observed_fraction": mean_probability - observed_fraction,
        "brier_score": float(np.mean(np.square(probabilities - float_labels))),
        "log_loss": float(
            -np.mean(float_labels * np.log(clipped) + (1.0 - float_labels) * np.log(1.0 - clipped))
        ),
        "expected_calibration_error": float(expected_calibration_error),
        "bin_strategy": "equal_count",
        "bins": bins,
    }


def binary_precision_recall_curve(
    probabilities: np.ndarray,
    labels: np.ndarray,
) -> dict[str, Any]:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.bool_)
    if probabilities.ndim != 1 or labels.ndim != 1 or probabilities.size != labels.size:
        raise ValueError("probabilities and labels must be one-dimensional arrays of equal length.")
    if probabilities.size == 0:
        raise ValueError("At least one probability is required.")
    if not np.all(np.isfinite(probabilities)):
        raise ValueError("probabilities must be finite.")
    if np.any((probabilities < 0.0) | (probabilities > 1.0)):
        raise ValueError("probabilities must lie in [0, 1].")

    positive_count = int(labels.sum())
    if positive_count == 0:
        return {
            "positive_count": 0,
            "average_precision": None,
            "thresholds": [],
            "precision": [],
            "recall": [],
        }

    order = np.argsort(-probabilities, kind="mergesort")
    sorted_probabilities = probabilities[order]
    sorted_labels = labels[order]
    true_positives = np.cumsum(sorted_labels, dtype=np.int64)
    false_positives = np.cumsum(~sorted_labels, dtype=np.int64)
    distinct_ends = np.flatnonzero(np.r_[np.diff(sorted_probabilities) != 0, True])
    true_positives = true_positives[distinct_ends]
    false_positives = false_positives[distinct_ends]
    thresholds = sorted_probabilities[distinct_ends]
    precision = true_positives / np.maximum(1, true_positives + false_positives)
    recall = true_positives / positive_count
    recall_increments = np.diff(np.r_[0.0, recall])
    average_precision = float(np.sum(recall_increments * precision))
    return {
        "positive_count": positive_count,
        "average_precision": average_precision,
        "thresholds": thresholds,
        "precision": precision,
        "recall": recall,
    }


def plot_young_probability_reliability(
    output_dir: Path,
    *,
    calibration: dict[str, Any],
) -> Path:
    bins = calibration["bins"]
    mean_probability = np.asarray([item["mean_probability"] for item in bins])
    observed_fraction = np.asarray([item["observed_young_fraction"] for item in bins])
    lower = np.asarray([item["observed_young_lower_95pct"] for item in bins])
    upper = np.asarray([item["observed_young_upper_95pct"] for item in bins])

    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    ax.plot([0.0, 1.0], [0.0, 1.0], color="black", linestyle="--", linewidth=1.5, label="ideal")
    ax.errorbar(
        mean_probability,
        observed_fraction,
        yerr=np.vstack((observed_fraction - lower, upper - observed_fraction)),
        color=POSTERIOR_SAMPLE_COLOR,
        marker="o",
        linewidth=1.8,
        capsize=3,
        label="posterior",
    )
    ax.axhline(
        calibration["observed_young_fraction"],
        color="steelblue",
        linestyle=":",
        linewidth=1.5,
        label="holdout young fraction",
    )
    axis_max = min(
        1.0,
        max(
            0.05,
            1.1
            * float(
                max(
                    mean_probability.max(),
                    upper.max(),
                    calibration["observed_young_fraction"],
                )
            ),
        ),
    )
    ax.set_xlim(0.0, axis_max)
    ax.set_ylim(0.0, axis_max)
    ax.set_xlabel("Mean predicted P(young | x)")
    ax.set_ylabel("Observed young fraction")
    ax.set_title("Young-star posterior probability calibration")
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    path = output_dir / "young_probability_reliability.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_young_probability_precision_recall(
    output_dir: Path,
    *,
    precision_recall: dict[str, Any],
    observed_young_fraction: float,
) -> Path | None:
    if precision_recall["positive_count"] == 0:
        return None
    precision = np.asarray(precision_recall["precision"], dtype=np.float64)
    recall = np.asarray(precision_recall["recall"], dtype=np.float64)
    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    ax.step(
        np.r_[0.0, recall],
        np.r_[1.0, precision],
        where="post",
        color=POSTERIOR_SAMPLE_COLOR,
        linewidth=2.0,
        label=f"AP={precision_recall['average_precision']:.3f}",
    )
    ax.axhline(
        observed_young_fraction,
        color="steelblue",
        linestyle=":",
        linewidth=1.5,
        label="prevalence baseline",
    )
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Young-star posterior probability precision-recall")
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    path = output_dir / "young_probability_precision_recall.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def young_probability_calibration_diagnostic(
    experiment: SimformerExperiment,
    data_bundle: ExperimentDataBundle,
    output_dir: Path,
    *,
    case_indices: np.ndarray,
    num_samples: int,
    num_bins: int,
    young_logage_max: float,
    subset_probability: float,
    training_young_fraction: float | None,
    progress_every: int,
    seed: int,
) -> dict[str, Any]:
    if case_indices.size == 0:
        return {"case_count": 0, "skipped": True}
    if int(num_samples) <= 0:
        raise ValueError("young_probability_samples must be positive.")

    node_labels = list(data_bundle.metadata["node_labels"])
    if "logAge" not in node_labels:
        raise ValueError("The astro bundle has no logAge node.")
    logage_idx = node_labels.index("logAge")
    global_row_indices = data_bundle.metadata.get("global_row_indices")
    rng = np.random.default_rng(seed)
    records = []
    for offset, case_index in enumerate(case_indices):
        condition_node_ids = get_condition_node_ids(data_bundle, int(case_index))
        condition_node_ids = subset_condition_node_ids(
            condition_node_ids,
            rng=rng,
            subset_probability=subset_probability,
        )
        samples = sample_case(
            experiment,
            data_bundle,
            key=jrandom.PRNGKey(seed + 40_000 + offset),
            case_index=int(case_index),
            num_samples=int(num_samples),
            condition_node_ids=condition_node_ids,
        )
        posterior_logage = np.asarray(samples[:, logage_idx], dtype=np.float64)
        true_logage = float(data_bundle.raw_data[int(case_index), logage_idx, 0])
        young_sample_count = int(np.sum(posterior_logage <= young_logage_max))
        young_probability = float(young_sample_count / int(num_samples))
        smoothed_probability = float((young_sample_count + 0.5) / (int(num_samples) + 1.0))
        odds_ratio = None
        if training_young_fraction is not None and 0.0 < training_young_fraction < 1.0:
            posterior_odds = smoothed_probability / (1.0 - smoothed_probability)
            prior_odds = training_young_fraction / (1.0 - training_young_fraction)
            odds_ratio = float(posterior_odds / prior_odds)
        records.append(
            {
                "case_index": int(case_index),
                "global_row_index": (
                    None if global_row_indices is None else int(global_row_indices[int(case_index)])
                ),
                "true_logage": true_logage,
                "true_young": bool(true_logage <= young_logage_max),
                "young_posterior_sample_count": young_sample_count,
                "young_probability": young_probability,
                "young_probability_smoothed": smoothed_probability,
                "posterior_to_training_prior_odds_ratio": odds_ratio,
                "posterior_logage_mean": float(posterior_logage.mean()),
                "posterior_logage_std": float(posterior_logage.std()),
                "posterior_logage_q16": float(np.quantile(posterior_logage, 0.16)),
                "posterior_logage_median": float(np.quantile(posterior_logage, 0.5)),
                "posterior_logage_q84": float(np.quantile(posterior_logage, 0.84)),
                "conditioned_node_count": int(condition_node_ids.size),
            }
        )
        if int(progress_every) > 0 and (
            (offset + 1) % int(progress_every) == 0 or offset + 1 == case_indices.size
        ):
            print(
                "Young-probability calibration: "
                f"sampled {offset + 1}/{int(case_indices.size)} cases",
                flush=True,
            )

    probabilities = np.asarray([record["young_probability"] for record in records])
    labels = np.asarray([record["true_young"] for record in records], dtype=np.bool_)
    calibration = binary_calibration_metrics(probabilities, labels, num_bins=num_bins)
    precision_recall = binary_precision_recall_curve(probabilities, labels)
    reliability_path = plot_young_probability_reliability(
        output_dir,
        calibration=calibration,
    )
    precision_recall_path = plot_young_probability_precision_recall(
        output_dir,
        precision_recall=precision_recall,
        observed_young_fraction=calibration["observed_young_fraction"],
    )

    predictions_path = output_dir / "young_probability_predictions.csv"
    with predictions_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    arrays_path = output_dir / "young_probability_predictions.npz"
    np.savez_compressed(
        arrays_path,
        case_index=np.asarray([record["case_index"] for record in records], dtype=np.int32),
        global_row_index=np.asarray(
            [
                -1 if record["global_row_index"] is None else record["global_row_index"]
                for record in records
            ],
            dtype=np.int64,
        ),
        true_logage=np.asarray([record["true_logage"] for record in records], dtype=np.float32),
        true_young=labels,
        young_posterior_sample_count=np.asarray(
            [record["young_posterior_sample_count"] for record in records], dtype=np.int32
        ),
        young_probability=probabilities.astype(np.float32),
        young_probability_smoothed=np.asarray(
            [record["young_probability_smoothed"] for record in records], dtype=np.float32
        ),
        posterior_logage_mean=np.asarray(
            [record["posterior_logage_mean"] for record in records], dtype=np.float32
        ),
        posterior_logage_std=np.asarray(
            [record["posterior_logage_std"] for record in records], dtype=np.float32
        ),
    )

    precision_recall_summary = {
        "positive_count": precision_recall["positive_count"],
        "average_precision": precision_recall["average_precision"],
    }
    calibration["training_young_fraction"] = training_young_fraction
    calibration["mean_probability_minus_training_fraction"] = (
        None
        if training_young_fraction is None
        else calibration["mean_predicted_young_probability"] - training_young_fraction
    )
    calibration["young_logage_max"] = float(young_logage_max)
    calibration["posterior_samples_per_case"] = int(num_samples)
    calibration["condition_subset_probability"] = float(subset_probability)
    calibration["probability_quantiles"] = {
        str(quantile): float(np.quantile(probabilities, quantile))
        for quantile in (0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0)
    }
    calibration["precision_recall"] = precision_recall_summary
    calibration["predictions_csv"] = str(predictions_path)
    calibration["predictions_npz"] = str(arrays_path)
    calibration["reliability_plot"] = str(reliability_path)
    calibration["precision_recall_plot"] = (
        None if precision_recall_path is None else str(precision_recall_path)
    )
    return calibration


def compute_tarp_curve(
    posterior_theta: np.ndarray,
    true_theta: np.ndarray,
    *,
    alpha_bins: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    samples_for_tarp = np.swapaxes(posterior_theta, 0, 1)
    ecp, alpha = tarp.get_tarp_coverage(
        samples_for_tarp.copy(),
        true_theta.copy(),
        num_alpha_bins=alpha_bins,
        norm=True,
        bootstrap=False,
        seed=seed,
    )
    return ecp, alpha


def plot_tarp_curve(
    output_dir: Path,
    *,
    split_name: str,
    suffix: str,
    title: str,
    alpha: np.ndarray,
    ecp: np.ndarray,
    ecp_lower: np.ndarray | None = None,
    ecp_upper: np.ndarray | None = None,
) -> Path:
    fig, ax = plt.subplots(figsize=(6.6, 5.0))
    ax.plot([0.0, 1.0], [0.0, 1.0], color="black", linestyle="--", linewidth=1.5, label="ideal")
    ax.plot(alpha, ecp, color=POSTERIOR_SAMPLE_COLOR, linewidth=2.2, label=split_name)
    if ecp_lower is not None and ecp_upper is not None:
        ax.fill_between(alpha, ecp_lower, ecp_upper, color=POSTERIOR_SAMPLE_COLOR, alpha=0.22)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Credibility level")
    ax.set_ylabel("Expected coverage probability")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    path = output_dir / f"tarp_{split_name}{suffix}.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def posterior_sample_metrics(
    posterior_theta: np.ndarray,
    true_theta: np.ndarray,
    theta_labels: list[str],
) -> dict[str, dict[str, float]]:
    posterior_mean = posterior_theta.mean(axis=1)
    posterior_std = posterior_theta.std(axis=1)
    safe_std = np.maximum(posterior_std, 1e-6)
    residual = posterior_mean - true_theta
    z_score = residual / safe_std
    metrics = {}
    for dim, label in enumerate(theta_labels):
        metrics[label] = {
            "bias": float(np.mean(residual[:, dim])),
            "rmse": float(np.sqrt(np.mean(residual[:, dim] ** 2))),
            "mean_posterior_std": float(np.mean(posterior_std[:, dim])),
            "median_abs_z": float(np.median(np.abs(z_score[:, dim]))),
            "frac_abs_z_lt_1": float(np.mean(np.abs(z_score[:, dim]) < 1.0)),
            "frac_abs_z_lt_2": float(np.mean(np.abs(z_score[:, dim]) < 2.0)),
        }
    return metrics


def plot_per_parameter_tarp(
    output_dir: Path,
    *,
    split_name: str,
    per_parameter: dict[str, dict[str, Any]],
) -> Path:
    labels = list(per_parameter)
    ncols = 4
    nrows = int(np.ceil(len(labels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.0 * ncols, 3.5 * nrows), squeeze=False)
    axes_flat = axes.ravel()
    for ax, label in zip(axes_flat, labels):
        payload = per_parameter[label]
        alpha = np.asarray(payload["alpha"], dtype=np.float32)
        ecp = np.asarray(payload["ecp"], dtype=np.float32)
        ax.plot([0.0, 1.0], [0.0, 1.0], color="black", linestyle="--", linewidth=1.0)
        ax.plot(alpha, ecp, color=POSTERIOR_SAMPLE_COLOR, linewidth=1.8)
        ax.set_title(label)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.grid(alpha=0.2)
    for ax in axes_flat[len(labels):]:
        ax.axis("off")
    fig.supxlabel("Credibility level")
    fig.supylabel("Expected coverage probability")
    fig.suptitle(f"Per-parameter TARP coverage: {split_name}")
    fig.tight_layout()
    path = output_dir / f"tarp_{split_name}_by_theta.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def run_tarp_split(
    experiment: SimformerExperiment,
    data_bundle: ExperimentDataBundle,
    output_dir: Path,
    *,
    split_name: str,
    case_indices: np.ndarray,
    num_samples: int,
    alpha_bins: int,
    bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    node_labels, theta_node_ids, _, _ = node_metadata(data_bundle)
    if case_indices.size < 2:
        return {"split": split_name, "case_count": int(case_indices.size), "skipped": True}

    posterior_theta = []
    true_theta = []
    for offset, case_index in enumerate(case_indices):
        condition_node_ids = get_condition_node_ids(data_bundle, int(case_index))
        samples = sample_case(
            experiment,
            data_bundle,
            key=jrandom.PRNGKey(seed + 30_000 + offset),
            case_index=int(case_index),
            num_samples=int(num_samples),
            condition_node_ids=condition_node_ids,
        )
        posterior_theta.append(samples[:, theta_node_ids])
        true_theta.append(np.asarray(data_bundle.raw_data[int(case_index), theta_node_ids, 0]))
    posterior_theta = np.asarray(posterior_theta)
    true_theta = np.asarray(true_theta)
    alpha_bins = int(alpha_bins) if int(alpha_bins) > 0 else max(4, int(case_indices.size) // 4)
    theta_labels = [node_labels[node_id] for node_id in theta_node_ids]
    ecp, alpha = compute_tarp_curve(
        posterior_theta,
        true_theta,
        alpha_bins=alpha_bins,
        seed=seed,
    )

    ecp_lower = None
    ecp_upper = None
    if int(bootstrap) > 0:
        rng = np.random.default_rng(seed)
        bootstrap_ecps = []
        for _ in range(int(bootstrap)):
            indices = rng.integers(0, posterior_theta.shape[0], size=posterior_theta.shape[0])
            bootstrap_ecp, bootstrap_alpha = compute_tarp_curve(
                posterior_theta[indices],
                true_theta[indices],
                alpha_bins=alpha_bins,
                seed=int(rng.integers(0, 2**31 - 1)),
            )
            bootstrap_ecps.append(np.interp(alpha, bootstrap_alpha, bootstrap_ecp))
        bootstrap_ecps = np.asarray(bootstrap_ecps)
        ecp_lower = np.quantile(bootstrap_ecps, 0.1, axis=0)
        ecp_upper = np.quantile(bootstrap_ecps, 0.9, axis=0)

    path = plot_tarp_curve(
        output_dir,
        split_name=split_name,
        suffix="",
        title=f"TARP coverage: {split_name}",
        alpha=alpha,
        ecp=ecp,
        ecp_lower=ecp_lower,
        ecp_upper=ecp_upper,
    )

    per_parameter = {}
    for dim, label in enumerate(theta_labels):
        dim_ecp, dim_alpha = compute_tarp_curve(
            posterior_theta[:, :, dim : dim + 1],
            true_theta[:, dim : dim + 1],
            alpha_bins=alpha_bins,
            seed=seed + 1_000 + dim,
        )
        dim_path = plot_tarp_curve(
            output_dir,
            split_name=split_name,
            suffix=f"_{label}",
            title=f"TARP coverage: {split_name} / {label}",
            alpha=dim_alpha,
            ecp=dim_ecp,
        )
        per_parameter[label] = {
            "alpha": dim_alpha.round(6).tolist(),
            "ecp": dim_ecp.round(6).tolist(),
            "plot": str(dim_path),
        }
    per_parameter_plot = plot_per_parameter_tarp(
        output_dir,
        split_name=split_name,
        per_parameter=per_parameter,
    )

    return {
        "split": split_name,
        "theta_columns": theta_labels,
        "case_count": int(case_indices.size),
        "case_indices": case_indices.astype(int).tolist(),
        "alpha": alpha.round(6).tolist(),
        "ecp": ecp.round(6).tolist(),
        "ecp_lower_10pct": None if ecp_lower is None else ecp_lower.round(6).tolist(),
        "ecp_upper_90pct": None if ecp_upper is None else ecp_upper.round(6).tolist(),
        "posterior_sample_metrics": posterior_sample_metrics(posterior_theta, true_theta, theta_labels),
        "per_parameter": per_parameter,
        "per_parameter_plot": str(per_parameter_plot),
        "plot": str(path),
    }


def main() -> None:
    args = parse_args()
    if args.young_probability_cases < 0:
        raise ValueError("young_probability_cases must be non-negative.")
    if args.young_probability_cases > 0 and args.young_probability_samples <= 0:
        raise ValueError("young_probability_samples must be positive when calibration is enabled.")
    if args.young_probability_cases > 0 and args.young_probability_bins <= 0:
        raise ValueError("young_probability_bins must be positive when calibration is enabled.")
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")
    setup_path = (
        Path(args.setup_json).expanduser().resolve()
        if args.setup_json is not None
        else checkpoint_path.parent / "astro_training_setup.json"
    )
    if not setup_path.exists():
        raise FileNotFoundError(f"Training setup JSON does not exist: {setup_path}")

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    setup = json.loads(setup_path.read_text(encoding="utf-8"))
    is_streaming_checkpoint = bool(
        setup.get("data_build_args", {}).get("streaming_full_parquet")
    )
    if args.test_source == "validation" and not is_streaming_checkpoint:
        raise ValueError(
            "--test-source validation is only available for streaming checkpoints with a saved "
            "validation subset. Use --test-source draw for subset-trained checkpoints."
        )
    if args.test_source == "validation" and args.strict_holdout:
        raise ValueError(
            "--strict-holdout is unnecessary with --test-source validation; the saved validation "
            "rows were already excluded from streaming training."
        )
    if args.test_source == "draw" and args.strict_holdout and is_streaming_checkpoint:
        raise ValueError(
            "--strict-holdout cannot reconstruct all rows seen by a streaming checkpoint. Use "
            "--test-source validation to evaluate the exact subset excluded during training."
        )

    training_bundle = build_training_bundle_from_setup(
        setup,
        include_global_row_indices=args.test_source == "draw" and args.strict_holdout,
    )
    excluded_row_indices = None
    if args.test_source == "validation":
        test_bundle = build_streaming_validation_bundle_from_setup(setup)
        holdout_mode = "saved_streaming_validation"
        excluded_training_row_count = int(test_bundle.raw_data.shape[0])
    else:
        holdout_mode = "fresh_draw"
    if args.test_source == "draw" and args.strict_holdout:
        if "global_row_indices" not in training_bundle.metadata:
            raise ValueError("strict holdout requested, but training row IDs were not reconstructed.")
        excluded_row_indices = np.asarray(training_bundle.metadata["global_row_indices"], dtype=np.int64)
        holdout_mode = "training_rows_excluded_from_draw"
    if args.test_source == "draw":
        test_bundle = build_test_bundle_from_setup(
            setup,
            test_rows=args.test_rows,
            test_scan_rows=args.test_scan_rows,
            test_seed=args.test_seed,
            young_logage_max=args.young_logage_max,
            exclude_global_row_indices=excluded_row_indices,
            include_global_row_indices=args.strict_holdout,
        )
        excluded_training_row_count = (
            0 if excluded_row_indices is None else int(excluded_row_indices.size)
        )
    config = config_from_setup(setup)
    experiment = SimformerExperiment(
        config,
        training_bundle,
        init_key=jrandom.PRNGKey(int(setup.get("data_build_args", {}).get("seed", 5))),
        checkpoint_dir=str(checkpoint_path.parent),
        batch_size=int(setup.get("batch_size", 1024)),
        learning_rate=float(setup.get("learning_rate", 1e-3)),
        inner_train_loop_size=int(setup.get("inner_train_loop_size", 200)),
        early_stopping_patience=int(setup.get("early_stopping_patience", 20)),
    )
    experiment.load_best_model(str(checkpoint_path))
    experiment.model.time_steps = int(args.sample_time_steps)

    young_mask, old_mask = logage_masks(test_bundle, args.young_logage_max)
    all_indices = select_cases(
        test_bundle,
        candidate_mask=np.ones(test_bundle.raw_data.shape[0], dtype=bool),
        max_cases=max(args.posterior_mean_cases, args.tarp_cases),
        seed=args.eval_seed,
    )
    young_probability_indices = select_cases(
        test_bundle,
        candidate_mask=np.ones(test_bundle.raw_data.shape[0], dtype=bool),
        max_cases=args.young_probability_cases,
        seed=args.eval_seed + 3,
    )
    include_young_corners = args.corner_splits in {"both", "young"}
    include_old_corners = args.corner_splits in {"both", "old"}
    young_indices = select_cases(
        test_bundle,
        candidate_mask=young_mask,
        max_cases=max(args.corner_cases if include_young_corners else 0, args.tarp_cases),
        seed=args.eval_seed + 1,
    )
    old_indices = select_cases(
        test_bundle,
        candidate_mask=old_mask,
        max_cases=max(args.corner_cases if include_old_corners else 0, args.tarp_cases),
        seed=args.eval_seed + 2,
    )

    theta_columns = [part.strip() for part in args.corner_theta_columns.split(",") if part.strip()]
    plot_summaries = {
        "logage_distribution": plot_logage_distribution(
            test_bundle,
            output_dir,
            young_logage_max=args.young_logage_max,
        )
    }

    corner_summaries = []
    if include_young_corners:
        corner_summaries.extend(
            plot_corner_cases(
                experiment,
                test_bundle,
                output_dir,
                split_name="young",
                case_indices=young_indices[: args.corner_cases],
                theta_columns=theta_columns,
                num_samples=args.corner_samples,
                subset_probability=args.condition_subset_probability,
                seed=args.eval_seed + 10,
            )
        )
    if include_old_corners:
        corner_summaries.extend(
            plot_corner_cases(
                experiment,
                test_bundle,
                output_dir,
                split_name="old",
                case_indices=old_indices[: args.corner_cases],
                theta_columns=theta_columns,
                num_samples=args.corner_samples,
                subset_probability=args.condition_subset_probability,
                seed=args.eval_seed + 20,
            )
        )

    posterior_mean = posterior_mean_diagnostic(
        experiment,
        test_bundle,
        output_dir,
        case_indices=all_indices[: args.posterior_mean_cases],
        num_samples=args.posterior_mean_samples,
        seed=args.eval_seed + 30,
    )

    young_probability_calibration = young_probability_calibration_diagnostic(
        experiment,
        test_bundle,
        output_dir,
        case_indices=young_probability_indices,
        num_samples=args.young_probability_samples,
        num_bins=args.young_probability_bins,
        young_logage_max=args.young_logage_max,
        subset_probability=args.condition_subset_probability,
        training_young_fraction=training_young_fraction_from_setup(setup),
        progress_every=args.young_probability_progress_every,
        seed=args.eval_seed + 70,
    )

    tarp_summaries = {
        "all": run_tarp_split(
            experiment,
            test_bundle,
            output_dir,
            split_name="all",
            case_indices=all_indices[: args.tarp_cases],
            num_samples=args.tarp_samples,
            alpha_bins=args.tarp_alpha_bins,
            bootstrap=args.tarp_bootstrap,
            seed=args.eval_seed + 40,
        ),
        "young": run_tarp_split(
            experiment,
            test_bundle,
            output_dir,
            split_name="young",
            case_indices=young_indices[: args.tarp_cases],
            num_samples=args.tarp_samples,
            alpha_bins=args.tarp_alpha_bins,
            bootstrap=args.tarp_bootstrap,
            seed=args.eval_seed + 50,
        ),
        "old": run_tarp_split(
            experiment,
            test_bundle,
            output_dir,
            split_name="old",
            case_indices=old_indices[: args.tarp_cases],
            num_samples=args.tarp_samples,
            alpha_bins=args.tarp_alpha_bins,
            bootstrap=args.tarp_bootstrap,
            seed=args.eval_seed + 60,
        ),
    }

    summary = {
        "checkpoint": str(checkpoint_path),
        "setup_json": str(setup_path),
        "output_dir": str(output_dir),
        "test_shape": tuple(test_bundle.raw_data.shape),
        "training_shape": tuple(training_bundle.raw_data.shape),
        "young_logage_max": args.young_logage_max,
        "test_source": args.test_source,
        "holdout_mode": holdout_mode,
        "strict_holdout": bool(args.strict_holdout or args.test_source == "validation"),
        "strict_holdout_requested": bool(args.strict_holdout),
        "excluded_training_row_count": excluded_training_row_count,
        "test_global_row_indices": test_bundle.metadata.get("global_row_indices", None),
        "test_sampling_stats": test_bundle.metadata["sampling_stats"],
        "plots": plot_summaries,
        "corners": corner_summaries,
        "posterior_mean": posterior_mean,
        "young_probability_calibration": young_probability_calibration,
        "tarp": tarp_summaries,
    }
    summary_path = output_dir / "astro_evaluation_summary.json"
    save_json(summary, summary_path)
    print(f"Saved astro evaluation outputs to {output_dir}")
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
