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

from train_interface.astro_data import (
    DEFAULT_YOUNG_LOGAGE_MAX,
    assign_logage_bins,
    build_astro_data_bundle,
)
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
    parser.add_argument(
        "--young-cmd-samples",
        type=int,
        default=0,
        help=(
            "Posterior samples per true-young test star for the recovered-versus-missed "
            "Gaia CMD diagnostic; 0 disables it."
        ),
    )
    parser.add_argument(
        "--young-cmd-probability-threshold",
        type=float,
        default=0.10,
        help=(
            "Classify a star as young when its scoring posterior young probability is at "
            "least this value. This threshold is shared by the true-young recovery and "
            "true-old false-positive CMD diagnostics."
        ),
    )
    parser.add_argument("--young-cmd-progress-every", type=int, default=25)
    parser.add_argument(
        "--old-cmd-samples",
        type=int,
        default=0,
        help=(
            "Posterior samples per true-old test star for the false-positive-versus-"
            "correct-rejection Gaia CMD diagnostic; 0 disables it."
        ),
    )
    parser.add_argument("--old-cmd-progress-every", type=int, default=100)
    parser.add_argument(
        "--young-probability-target-young-fraction",
        type=float,
        default=None,
        help=(
            "Optional target-population P(logAge <= threshold). When set, restore the "
            "target prior from the checkpoint's recorded effective training prior."
        ),
    )
    parser.add_argument(
        "--young-probability-target-logage-bin-fractions",
        default=None,
        help=(
            "Target logAge-bin fractions for a multi-bin-resampled checkpoint. Use 'source' "
            "to restore the original catalog prior, or provide comma-separated fractions."
        ),
    )
    parser.add_argument(
        "--young-probability-post-calibration-fraction",
        type=float,
        default=0.0,
        help=(
            "Fraction of sampled cases reserved to fit a one-parameter logit-intercept "
            "calibrator. Metrics are reported on the untouched remainder; 0 disables it."
        ),
    )
    parser.add_argument(
        "--information-degradation-cases",
        type=int,
        default=0,
        help=(
            "Number of holdout cases used for posterior quality versus SNR, natural "
            "measurement availability, and controlled evidence removal; 0 disables it."
        ),
    )
    parser.add_argument("--information-degradation-samples", type=int, default=128)
    parser.add_argument(
        "--information-degradation-fractions",
        default="1.0,0.75,0.5,0.25,0.0",
        help=(
            "Comma-separated fractions of each star's naturally available observable values "
            "to condition on. A fixed per-star ordering makes the subsets nested."
        ),
    )
    parser.add_argument(
        "--information-degradation-bins",
        type=int,
        default=4,
        help="Number of quantile strata for parallax SNR and natural measurement availability.",
    )
    parser.add_argument("--information-degradation-progress-every", type=int, default=10)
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
            "randomized_row_group_sampling": metadata.get(
                "randomized_row_group_sampling", "equal"
            ),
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
            "Retrain with train_astro_model_streaming.py, or use the archived subset pilot only "
            "for its historical checkpoints."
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
        randomized_row_group_sampling=build_args.get(
            "randomized_row_group_sampling", "equal"
        ),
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
        randomized_row_group_sampling=build_args.get(
            "randomized_row_group_sampling", "equal"
        ),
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
        randomized_row_group_sampling=metadata.get(
            "randomized_row_group_sampling", "equal"
        ),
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
    training_age_prior = setup.get("training_age_prior") or {}
    if training_age_prior.get("model_young_fraction") is not None:
        return float(training_age_prior["model_young_fraction"])
    if "streaming_stats" in setup:
        value = setup["streaming_stats"].get("young_fraction")
    else:
        value = setup.get("data_metadata", {}).get("sampling_stats", {}).get("loaded_young_fraction")
    return None if value is None else float(value)


def training_logage_bin_prior_from_setup(setup: dict[str, Any]) -> dict[str, Any] | None:
    prior = setup.get("training_age_prior") or {}
    if prior.get("kind") != "logage_bin_resampling":
        return None
    required = {
        "logage_bin_boundaries",
        "source_bin_fractions",
        "model_bin_fractions",
    }
    missing = sorted(required.difference(prior))
    if missing:
        raise ValueError(
            "Multi-bin training_age_prior is missing required fields: " + ", ".join(missing)
        )
    return prior


def resolve_target_logage_bin_fractions(
    value: str | None,
    training_bin_prior: dict[str, Any] | None,
) -> np.ndarray | None:
    if value is None:
        return None
    if training_bin_prior is None:
        raise ValueError(
            "LogAge-bin prior correction requires a checkpoint trained with multi-bin resampling."
        )
    if value.strip().lower() == "source":
        target = np.asarray(training_bin_prior["source_bin_fractions"], dtype=np.float64)
    else:
        try:
            target = np.asarray(
                [float(part.strip()) for part in value.split(",") if part.strip()],
                dtype=np.float64,
            )
        except ValueError as exc:
            raise ValueError(
                "Target logAge-bin fractions must be 'source' or comma-separated numbers."
            ) from exc
    model = np.asarray(training_bin_prior["model_bin_fractions"], dtype=np.float64)
    if target.ndim != 1 or target.size != model.size:
        raise ValueError(
            "Target logAge-bin fraction count must match the checkpoint model-bin count."
        )
    if not np.all(np.isfinite(target)) or np.any(target <= 0.0):
        raise ValueError("Every target logAge-bin fraction must be finite and positive.")
    if not np.isclose(target.sum(), 1.0, rtol=0.0, atol=1e-8):
        raise ValueError("Target logAge-bin fractions must sum to 1.")
    return target


def binary_prior_odds_multiplier(
    source_young_fraction: float,
    target_young_fraction: float,
) -> float:
    source = float(source_young_fraction)
    target = float(target_young_fraction)
    if not 0.0 < source < 1.0:
        raise ValueError("source_young_fraction must be strictly between 0 and 1.")
    if not 0.0 < target < 1.0:
        raise ValueError("target_young_fraction must be strictly between 0 and 1.")
    return float((target / (1.0 - target)) / (source / (1.0 - source)))


def prior_correct_binary_probabilities(
    probabilities: np.ndarray,
    *,
    source_young_fraction: float,
    target_young_fraction: float,
) -> np.ndarray:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if not np.all(np.isfinite(probabilities)):
        raise ValueError("probabilities must be finite.")
    if np.any((probabilities < 0.0) | (probabilities > 1.0)):
        raise ValueError("probabilities must lie in [0, 1].")
    multiplier = binary_prior_odds_multiplier(
        source_young_fraction,
        target_young_fraction,
    )
    denominator = 1.0 - probabilities + multiplier * probabilities
    return np.divide(
        multiplier * probabilities,
        denominator,
        out=np.zeros_like(probabilities),
        where=denominator > 0.0,
    )


def logage_bin_importance_correction(
    posterior_logage: np.ndarray,
    *,
    young_logage_max: float,
    bin_boundaries: Any,
    model_bin_fractions: Any,
    target_bin_fractions: Any,
) -> dict[str, Any]:
    """Importance-correct posterior samples from a model age prior to a target prior."""
    posterior_logage = np.asarray(posterior_logage)
    model = np.asarray(model_bin_fractions, dtype=np.float64)
    target = np.asarray(target_bin_fractions, dtype=np.float64)
    assignments = assign_logage_bins(posterior_logage, bin_boundaries)
    expected_bin_count = int(np.asarray(bin_boundaries).size + 1)
    if model.ndim != 1 or target.ndim != 1 or model.size != expected_bin_count:
        raise ValueError("Model age-bin fractions do not match the bin boundaries.")
    if target.size != model.size:
        raise ValueError("Target and model age-bin fractions must have the same length.")
    if (
        not np.all(np.isfinite(model))
        or not np.all(np.isfinite(target))
        or np.any(model <= 0.0)
        or np.any(target <= 0.0)
    ):
        raise ValueError("Model and target age-bin fractions must be finite and positive.")
    if not np.isclose(model.sum(), 1.0, rtol=0.0, atol=1e-8):
        raise ValueError("Model age-bin fractions must sum to 1.")
    if not np.isclose(target.sum(), 1.0, rtol=0.0, atol=1e-8):
        raise ValueError("Target age-bin fractions must sum to 1.")

    importance_weights = target / model
    sample_weights = importance_weights[assignments]
    total_weight = float(sample_weights.sum())
    comparison_threshold = np.asarray(young_logage_max, dtype=posterior_logage.dtype)
    young_weight = float(sample_weights[posterior_logage <= comparison_threshold].sum())
    if total_weight <= 0.0:
        raise ValueError("Posterior importance weights sum to zero.")
    effective_sample_size = float(
        total_weight * total_weight / np.square(sample_weights).sum()
    )
    return {
        "probability": young_weight / total_weight,
        "smoothed_probability": (young_weight + 0.5) / (total_weight + 1.0),
        "effective_sample_size": effective_sample_size,
        "importance_weights": importance_weights.astype(float).tolist(),
        "sample_bin_counts": np.bincount(
            assignments,
            minlength=model.size,
        ).astype(int).tolist(),
    }
def apply_binary_logit_intercept(
    probabilities: np.ndarray,
    intercept: float,
) -> np.ndarray:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if not np.all(np.isfinite(probabilities)):
        raise ValueError("probabilities must be finite.")
    if np.any((probabilities < 0.0) | (probabilities > 1.0)):
        raise ValueError("probabilities must lie in [0, 1].")
    clipped = np.clip(probabilities, 1e-7, 1.0 - 1e-7)
    logits = np.log(clipped) - np.log1p(-clipped) + float(intercept)
    positive = logits >= 0.0
    calibrated = np.empty_like(logits)
    calibrated[positive] = 1.0 / (1.0 + np.exp(-logits[positive]))
    exp_logits = np.exp(logits[~positive])
    calibrated[~positive] = exp_logits / (1.0 + exp_logits)
    return calibrated


def fit_binary_logit_intercept(
    probabilities: np.ndarray,
    labels: np.ndarray,
) -> float:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.bool_)
    if probabilities.ndim != 1 or labels.ndim != 1 or probabilities.size != labels.size:
        raise ValueError("probabilities and labels must be one-dimensional arrays of equal length.")
    if probabilities.size == 0:
        raise ValueError("At least one calibration case is required.")
    positive_count = int(labels.sum())
    if positive_count == 0 or positive_count == labels.size:
        raise ValueError("Logit-intercept calibration requires both young and old cases.")

    target_mean = float(labels.mean())
    lower = -40.0
    upper = 40.0
    for _ in range(100):
        midpoint = 0.5 * (lower + upper)
        fitted_mean = float(apply_binary_logit_intercept(probabilities, midpoint).mean())
        if fitted_mean < target_mean:
            lower = midpoint
        else:
            upper = midpoint
    return float(0.5 * (lower + upper))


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
        confidence_lower = float(
            max(0.0, min(observed_fraction, confidence_center - confidence_half_width))
        )
        confidence_upper = float(
            min(1.0, max(observed_fraction, confidence_center + confidence_half_width))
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
                "observed_young_lower_95pct": confidence_lower,
                "observed_young_upper_95pct": confidence_upper,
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
    filename: str = "young_probability_reliability.png",
    title: str = "Young-star posterior probability calibration",
    posterior_label: str = "posterior",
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
        yerr=np.vstack(
            (
                np.maximum(observed_fraction - lower, 0.0),
                np.maximum(upper - observed_fraction, 0.0),
            )
        ),
        color=POSTERIOR_SAMPLE_COLOR,
        marker="o",
        linewidth=1.8,
        capsize=3,
        label=posterior_label,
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
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    path = output_dir / filename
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
    target_young_fraction: float | None,
    training_logage_bin_prior: dict[str, Any] | None,
    target_logage_bin_fractions: np.ndarray | None,
    post_calibration_fraction: float,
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
    multibin_corrected_probabilities: list[float] = []
    multibin_corrected_smoothed_probabilities: list[float] = []
    multibin_effective_sample_sizes: list[float] = []
    multibin_sample_counts: list[list[int]] = []
    if target_logage_bin_fractions is not None:
        if training_logage_bin_prior is None:
            raise ValueError(
                "Multi-bin prior correction requires logAge-bin metadata from the checkpoint."
            )
        boundaries = np.asarray(
            training_logage_bin_prior["logage_bin_boundaries"],
            dtype=np.float64,
        )
        if not np.any(np.isclose(boundaries, young_logage_max, atol=1e-12)):
            raise ValueError(
                "The evaluation young threshold must be an explicit checkpoint logAge boundary."
            )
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
        posterior_logage = np.asarray(samples[:, logage_idx])
        true_logage_value = np.asarray(data_bundle.raw_data[int(case_index), logage_idx, 0])
        true_logage = float(true_logage_value)
        posterior_threshold = np.asarray(young_logage_max, dtype=posterior_logage.dtype)
        true_threshold = np.asarray(young_logage_max, dtype=true_logage_value.dtype)
        young_sample_count = int(np.sum(posterior_logage <= posterior_threshold))
        young_probability = float(young_sample_count / int(num_samples))
        smoothed_probability = float((young_sample_count + 0.5) / (int(num_samples) + 1.0))
        if target_logage_bin_fractions is not None:
            corrected = logage_bin_importance_correction(
                posterior_logage,
                young_logage_max=young_logage_max,
                bin_boundaries=training_logage_bin_prior["logage_bin_boundaries"],
                model_bin_fractions=training_logage_bin_prior["model_bin_fractions"],
                target_bin_fractions=target_logage_bin_fractions,
            )
            multibin_corrected_probabilities.append(float(corrected["probability"]))
            multibin_corrected_smoothed_probabilities.append(
                float(corrected["smoothed_probability"])
            )
            multibin_effective_sample_sizes.append(
                float(corrected["effective_sample_size"])
            )
            multibin_sample_counts.append(corrected["sample_bin_counts"])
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
                "true_young": bool(true_logage_value <= true_threshold),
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
    smoothed_probabilities = np.asarray(
        [record["young_probability_smoothed"] for record in records]
    )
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

    corrected_probabilities = None
    corrected_smoothed_probabilities = None
    prior_correction = None
    if target_logage_bin_fractions is not None:
        corrected_probabilities = np.asarray(
            multibin_corrected_probabilities,
            dtype=np.float64,
        )
        corrected_smoothed_probabilities = np.asarray(
            multibin_corrected_smoothed_probabilities,
            dtype=np.float64,
        )
        boundaries = np.asarray(
            training_logage_bin_prior["logage_bin_boundaries"],
            dtype=np.float64,
        )
        young_boundary_index = int(
            np.flatnonzero(np.isclose(boundaries, young_logage_max, atol=1e-12))[0]
        )
        model_bin_fractions = np.asarray(
            training_logage_bin_prior["model_bin_fractions"],
            dtype=np.float64,
        )
        importance_weights = target_logage_bin_fractions / model_bin_fractions
        effective_sample_sizes = np.asarray(
            multibin_effective_sample_sizes,
            dtype=np.float64,
        )
        prior_correction = {
            "enabled": True,
            "method": "logage_bin_importance_weighting",
            "probability_input": "posterior_logage_samples",
            "logage_bin_boundaries": boundaries.astype(float).tolist(),
            "source_bin_fractions": training_logage_bin_prior[
                "source_bin_fractions"
            ],
            "model_bin_fractions": model_bin_fractions.astype(float).tolist(),
            "target_bin_fractions": target_logage_bin_fractions.astype(float).tolist(),
            "importance_weights": importance_weights.astype(float).tolist(),
            "model_young_fraction": float(
                model_bin_fractions[: young_boundary_index + 1].sum()
            ),
            "target_young_fraction": float(
                target_logage_bin_fractions[: young_boundary_index + 1].sum()
            ),
            "effective_sample_size_quantiles": {
                str(quantile): float(np.quantile(effective_sample_sizes, quantile))
                for quantile in (0.0, 0.1, 0.5, 0.9, 1.0)
            },
        }
    elif target_young_fraction is not None:
        if training_young_fraction is None:
            raise ValueError(
                "Prior correction requires a training young fraction in the checkpoint setup."
            )
        odds_multiplier = binary_prior_odds_multiplier(
            training_young_fraction,
            target_young_fraction,
        )
        corrected_probabilities = prior_correct_binary_probabilities(
            probabilities,
            source_young_fraction=training_young_fraction,
            target_young_fraction=target_young_fraction,
        )
        corrected_smoothed_probabilities = prior_correct_binary_probabilities(
            smoothed_probabilities,
            source_young_fraction=training_young_fraction,
            target_young_fraction=target_young_fraction,
        )
        prior_correction = {
            "enabled": True,
            "method": "binary_prior_odds",
            "probability_input": "raw_monte_carlo_fraction",
            "source_young_fraction": float(training_young_fraction),
            "target_young_fraction": float(target_young_fraction),
            "odds_multiplier": float(odds_multiplier),
        }

    if corrected_probabilities is not None:
        corrected_calibration = binary_calibration_metrics(
            corrected_probabilities,
            labels,
            num_bins=num_bins,
        )
        corrected_precision_recall = binary_precision_recall_curve(
            corrected_probabilities,
            labels,
        )
        corrected_reliability_path = plot_young_probability_reliability(
            output_dir,
            calibration=corrected_calibration,
            filename="young_probability_reliability_prior_corrected.png",
            title="Prior-corrected young-star probability calibration",
            posterior_label="prior-corrected posterior",
        )
        corrected_calibration["probability_quantiles"] = {
            str(quantile): float(np.quantile(corrected_probabilities, quantile))
            for quantile in (0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0)
        }
        corrected_calibration["precision_recall"] = {
            "positive_count": corrected_precision_recall["positive_count"],
            "average_precision": corrected_precision_recall["average_precision"],
        }
        corrected_calibration["reliability_plot"] = str(corrected_reliability_path)
        prior_correction["metrics"] = corrected_calibration

    post_calibrated_probabilities = None
    post_calibration = None
    if float(post_calibration_fraction) > 0.0:
        calibration_input = (
            smoothed_probabilities
            if corrected_smoothed_probabilities is None
            else corrected_smoothed_probabilities
        )
        split_rng = np.random.default_rng(seed + 90_000)
        permutation = split_rng.permutation(probabilities.size)
        fit_count = int(round(probabilities.size * float(post_calibration_fraction)))
        fit_count = min(max(1, fit_count), probabilities.size - 1)
        fit_indices = permutation[:fit_count]
        test_indices = permutation[fit_count:]
        intercept = fit_binary_logit_intercept(
            calibration_input[fit_indices],
            labels[fit_indices],
        )
        post_calibrated_probabilities = apply_binary_logit_intercept(
            calibration_input,
            intercept,
        )
        before_metrics = binary_calibration_metrics(
            calibration_input[test_indices],
            labels[test_indices],
            num_bins=num_bins,
        )
        after_metrics = binary_calibration_metrics(
            post_calibrated_probabilities[test_indices],
            labels[test_indices],
            num_bins=num_bins,
        )
        after_precision_recall = binary_precision_recall_curve(
            post_calibrated_probabilities[test_indices],
            labels[test_indices],
        )
        post_calibration_plot = plot_young_probability_reliability(
            output_dir,
            calibration=after_metrics,
            filename="young_probability_reliability_post_calibrated.png",
            title="Held-out post-calibrated young-star probabilities",
            posterior_label="post-calibrated posterior",
        )
        post_calibration = {
            "enabled": True,
            "method": "logit_intercept",
            "probability_input": (
                "jeffreys_smoothed_monte_carlo_fraction"
                if corrected_smoothed_probabilities is None
                else "prior_corrected_jeffreys_smoothed_monte_carlo_fraction"
            ),
            "fit_fraction": float(post_calibration_fraction),
            "fit_case_count": int(fit_indices.size),
            "fit_young_count": int(labels[fit_indices].sum()),
            "test_case_count": int(test_indices.size),
            "test_young_count": int(labels[test_indices].sum()),
            "logit_intercept": float(intercept),
            "fit_case_indices": case_indices[fit_indices].astype(int).tolist(),
            "test_case_indices": case_indices[test_indices].astype(int).tolist(),
            "before_metrics_on_test_split": before_metrics,
            "after_metrics_on_test_split": after_metrics,
            "precision_recall": {
                "positive_count": after_precision_recall["positive_count"],
                "average_precision": after_precision_recall["average_precision"],
            },
            "reliability_plot": str(post_calibration_plot),
        }

    for index, record in enumerate(records):
        record["young_probability_prior_corrected"] = (
            None if corrected_probabilities is None else float(corrected_probabilities[index])
        )
        record["young_probability_smoothed_prior_corrected"] = (
            None
            if corrected_smoothed_probabilities is None
            else float(corrected_smoothed_probabilities[index])
        )
        record["young_probability_post_calibrated"] = (
            None
            if post_calibrated_probabilities is None
            else float(post_calibrated_probabilities[index])
        )
        record["posterior_importance_effective_sample_size"] = (
            None
            if target_logage_bin_fractions is None
            else float(multibin_effective_sample_sizes[index])
        )
        record["posterior_logage_bin_sample_counts"] = (
            None
            if target_logage_bin_fractions is None
            else ";".join(str(value) for value in multibin_sample_counts[index])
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
        young_probability_smoothed=smoothed_probabilities.astype(np.float32),
        young_probability_prior_corrected=(
            np.full(probabilities.shape, np.nan, dtype=np.float32)
            if corrected_probabilities is None
            else corrected_probabilities.astype(np.float32)
        ),
        young_probability_smoothed_prior_corrected=(
            np.full(probabilities.shape, np.nan, dtype=np.float32)
            if corrected_smoothed_probabilities is None
            else corrected_smoothed_probabilities.astype(np.float32)
        ),
        young_probability_post_calibrated=(
            np.full(probabilities.shape, np.nan, dtype=np.float32)
            if post_calibrated_probabilities is None
            else post_calibrated_probabilities.astype(np.float32)
        ),
        posterior_importance_effective_sample_size=(
            np.full(probabilities.shape, np.nan, dtype=np.float32)
            if target_logage_bin_fractions is None
            else np.asarray(multibin_effective_sample_sizes, dtype=np.float32)
        ),
        posterior_logage_bin_sample_counts=(
            np.empty((probabilities.size, 0), dtype=np.int32)
            if target_logage_bin_fractions is None
            else np.asarray(multibin_sample_counts, dtype=np.int32)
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
    calibration["prior_correction"] = (
        {"enabled": False} if prior_correction is None else prior_correction
    )
    calibration["post_calibration"] = (
        {"enabled": False} if post_calibration is None else post_calibration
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


def parse_evidence_fractions(value: str) -> np.ndarray:
    try:
        fractions = np.asarray(
            [float(part.strip()) for part in value.split(",") if part.strip()],
            dtype=np.float64,
        )
    except ValueError as exc:
        raise ValueError(
            "information-degradation fractions must be comma-separated numbers."
        ) from exc
    if fractions.size == 0:
        raise ValueError("At least one information-degradation fraction is required.")
    if not np.all(np.isfinite(fractions)) or np.any((fractions < 0.0) | (fractions > 1.0)):
        raise ValueError("Information-degradation fractions must lie in [0, 1].")
    fractions = np.asarray(sorted(set(fractions.astype(float)), reverse=True), dtype=np.float64)
    if not np.any(np.isclose(fractions, 1.0, rtol=0.0, atol=1e-12)):
        raise ValueError("Information-degradation fractions must include 1.0 as the baseline.")
    return fractions


def nested_condition_subsets(
    condition_node_ids: np.ndarray,
    *,
    fractions: np.ndarray,
    seed: int,
) -> dict[float, np.ndarray]:
    """Build deterministic nested subsets of the naturally available evidence nodes."""
    node_ids = np.asarray(condition_node_ids, dtype=np.int32)
    rng = np.random.default_rng(seed)
    ordered = rng.permutation(node_ids)
    subsets = {}
    for fraction in np.asarray(fractions, dtype=np.float64):
        count = int(np.floor(float(fraction) * node_ids.size + 1e-12))
        if np.isclose(float(fraction), 1.0, rtol=0.0, atol=1e-12):
            count = int(node_ids.size)
        selected = np.sort(ordered[:count]).astype(np.int32, copy=False)
        subsets[float(fraction)] = selected
    return subsets


def normalized_sample_weights(weights: np.ndarray, *, sample_count: int) -> np.ndarray:
    weights = np.asarray(weights, dtype=np.float64)
    if weights.shape != (int(sample_count),):
        raise ValueError("Posterior sample weights must have one value per sample.")
    if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
        raise ValueError("Posterior sample weights must be finite and non-negative.")
    total = float(weights.sum())
    if total <= 0.0:
        raise ValueError("Posterior sample weights must have a positive sum.")
    return weights / total


def weighted_quantile(
    values: np.ndarray,
    quantiles: float | np.ndarray,
    *,
    weights: np.ndarray,
) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    quantiles_array = np.asarray(quantiles, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("Weighted quantiles require one-dimensional values.")
    if np.any((quantiles_array < 0.0) | (quantiles_array > 1.0)):
        raise ValueError("Quantiles must lie in [0, 1].")
    weights = normalized_sample_weights(weights, sample_count=values.size)
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    cumulative = np.cumsum(weights[order])
    indices = np.searchsorted(cumulative, quantiles_array, side="left")
    indices = np.clip(indices, 0, sorted_values.size - 1)
    return sorted_values[indices]


def empirical_crps(
    posterior_samples: np.ndarray,
    truth: float,
    *,
    weights: np.ndarray | None = None,
) -> float:
    """Empirical CRPS, including the weighted-posterior form used after prior correction."""
    samples = np.asarray(posterior_samples, dtype=np.float64)
    if samples.ndim != 1 or samples.size == 0 or not np.all(np.isfinite(samples)):
        raise ValueError("posterior_samples must be a non-empty finite vector.")
    if weights is None:
        normalized = np.full(samples.size, 1.0 / samples.size, dtype=np.float64)
    else:
        normalized = normalized_sample_weights(weights, sample_count=samples.size)
    first_term = float(np.sum(normalized * np.abs(samples - float(truth))))
    order = np.argsort(samples, kind="mergesort")
    sorted_samples = samples[order]
    sorted_weights = normalized[order]
    cumulative_weight_before = np.r_[0.0, np.cumsum(sorted_weights)[:-1]]
    cumulative_value_before = np.r_[0.0, np.cumsum(sorted_weights * sorted_samples)[:-1]]
    pairwise_term = 2.0 * float(
        np.sum(
            sorted_weights
            * (
                sorted_samples * cumulative_weight_before
                - cumulative_value_before
            )
        )
    )
    return first_term - 0.5 * pairwise_term


def posterior_adjustment_weights(
    posterior_logage: np.ndarray,
    *,
    young_logage_max: float,
    training_young_fraction: float | None,
    target_young_fraction: float | None,
    training_logage_bin_prior: dict[str, Any] | None,
    target_logage_bin_fractions: np.ndarray | None,
    post_calibration_intercept: float | None,
) -> tuple[np.ndarray, str]:
    posterior_logage = np.asarray(posterior_logage, dtype=np.float64)
    weights = np.ones(posterior_logage.size, dtype=np.float64)
    methods = []
    young = posterior_logage <= float(young_logage_max)
    if target_logage_bin_fractions is not None:
        if training_logage_bin_prior is None:
            raise ValueError("Missing multi-bin training prior for posterior adjustment.")
        model = np.asarray(
            training_logage_bin_prior["model_bin_fractions"], dtype=np.float64
        )
        target = np.asarray(target_logage_bin_fractions, dtype=np.float64)
        assignments = assign_logage_bins(
            posterior_logage,
            training_logage_bin_prior["logage_bin_boundaries"],
        )
        weights *= (target / model)[assignments]
        methods.append("logage_bin_prior_importance_weighting")
    elif target_young_fraction is not None:
        if training_young_fraction is None:
            raise ValueError("Missing training young fraction for posterior adjustment.")
        weights[young] *= binary_prior_odds_multiplier(
            training_young_fraction,
            target_young_fraction,
        )
        methods.append("binary_prior_odds")
    if post_calibration_intercept is not None:
        weights[young] *= float(np.exp(post_calibration_intercept))
        methods.append("binary_logit_intercept")
    return normalized_sample_weights(weights, sample_count=posterior_logage.size), (
        "+".join(methods) if methods else "raw_model_posterior"
    )


def posterior_logage_case_metrics(
    posterior_logage: np.ndarray,
    true_logage: float,
    *,
    young_logage_max: float,
    weights: np.ndarray | None = None,
) -> dict[str, Any]:
    samples = np.asarray(posterior_logage, dtype=np.float64)
    if weights is None:
        normalized = np.full(samples.size, 1.0 / samples.size, dtype=np.float64)
    else:
        normalized = normalized_sample_weights(weights, sample_count=samples.size)
    mean = float(np.sum(normalized * samples))
    variance = float(np.sum(normalized * np.square(samples - mean)))
    quantile_values = weighted_quantile(
        samples,
        np.asarray([0.05, 0.10, 0.16, 0.25, 0.50, 0.75, 0.84, 0.90, 0.95]),
        weights=normalized,
    )
    quantiles = dict(
        zip(
            ("q05", "q10", "q16", "q25", "median", "q75", "q84", "q90", "q95"),
            quantile_values.astype(float),
        )
    )
    return {
        "posterior_logage_mean": mean,
        "posterior_logage_std": float(np.sqrt(max(variance, 0.0))),
        **quantiles,
        "logage_mean_error": mean - float(true_logage),
        "logage_median_error": quantiles["median"] - float(true_logage),
        "logage_crps": empirical_crps(samples, true_logage, weights=normalized),
        "pit": float(np.sum(normalized[samples <= float(true_logage)])),
        "coverage_50": bool(quantiles["q25"] <= true_logage <= quantiles["q75"]),
        "coverage_80": bool(quantiles["q10"] <= true_logage <= quantiles["q90"]),
        "coverage_90": bool(quantiles["q05"] <= true_logage <= quantiles["q95"]),
        "young_probability_adjusted": float(
            np.sum(normalized[samples <= float(young_logage_max)])
        ),
        "posterior_effective_sample_size": float(1.0 / np.square(normalized).sum()),
    }


def gaia_cmd_coordinates(
    data_bundle: ExperimentDataBundle,
    case_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return simulated-truth Gaia BP-RP and absolute G for selected cases.

    The catalog stores ``rad`` in kpc, so the distance modulus is
    ``5 log10(rad_kpc) + 10``. Truth coordinates keep intrinsically valid stars in
    this morphology diagnostic even when one or more Gaia measurements are
    naturally missing.
    """

    node_labels = list(data_bundle.metadata["node_labels"])
    required = [
        "rad",
        "GAIA_GAIA3.Gbp_mag",
        "GAIA_GAIA3.G_mag",
        "GAIA_GAIA3.Grp_mag",
    ]
    missing = [label for label in required if label not in node_labels]
    if missing:
        raise ValueError(f"The astro bundle is missing Gaia CMD nodes: {missing}")

    indices = np.asarray(case_indices, dtype=np.int64)
    values = np.asarray(data_bundle.raw_data)
    distance_kpc = values[indices, node_labels.index("rad"), 0].astype(np.float64)
    bp = values[
        indices, node_labels.index("GAIA_GAIA3.Gbp_mag"), 0
    ].astype(np.float64)
    g_mag = values[
        indices, node_labels.index("GAIA_GAIA3.G_mag"), 0
    ].astype(np.float64)
    rp = values[
        indices, node_labels.index("GAIA_GAIA3.Grp_mag"), 0
    ].astype(np.float64)
    color = bp - rp
    with np.errstate(divide="ignore", invalid="ignore"):
        absolute_g = g_mag - 5.0 * np.log10(distance_kpc) - 10.0
    absolute_g = np.where(distance_kpc > 0.0, absolute_g, np.nan)
    return color, absolute_g


def plot_young_star_recovery_cmd(
    output_dir: Path,
    *,
    color: np.ndarray,
    absolute_g: np.ndarray,
    probabilities: np.ndarray,
    probability_threshold: float,
) -> dict[str, Any]:
    color = np.asarray(color, dtype=np.float64)
    absolute_g = np.asarray(absolute_g, dtype=np.float64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if not (color.shape == absolute_g.shape == probabilities.shape):
        raise ValueError("CMD coordinates and probabilities must have identical shapes.")

    finite = (
        np.isfinite(color)
        & np.isfinite(absolute_g)
        & np.isfinite(probabilities)
    )
    recovered = probabilities >= float(probability_threshold)
    groups = [
        (recovered, "Recovered true-young stars", "#16865c", ">="),
        (~recovered, "Missed true-young stars", "#d95f02", "<"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.0), sharex=True, sharey=True)
    for ax, (group_mask, title, point_color, comparison) in zip(axes, groups):
        ax.scatter(
            color[finite],
            absolute_g[finite],
            s=12,
            color="0.82",
            alpha=0.32,
            linewidths=0,
            label="all true-young stars",
        )
        selected = finite & group_mask
        ax.scatter(
            color[selected],
            absolute_g[selected],
            s=24,
            color=point_color,
            alpha=0.82,
            linewidths=0.25,
            edgecolors="white",
            label=f"shown: {int(selected.sum())}",
        )
        ax.set_title(
            f"{title}\n"
            f"$p_{{\\mathrm{{young}}}} {comparison} {100.0 * probability_threshold:g}\\%$"
        )
        ax.set_xlabel(r"True Gaia $G_{\rm BP}-G_{\rm RP}$ [mag]")
        ax.grid(alpha=0.2)
        ax.legend(loc="best", frameon=True)
    axes[0].set_ylabel(r"True absolute Gaia $G$ [mag]")
    axes[0].invert_yaxis()
    fig.suptitle("Recovery of true-young validation stars across the Gaia CMD")
    fig.tight_layout()
    path = output_dir / "young_star_recovery_cmd.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return {
        "plot": str(path),
        "cmd_case_count": int(finite.sum()),
        "cmd_recovered_count": int((finite & recovered).sum()),
        "cmd_missed_count": int((finite & ~recovered).sum()),
    }


def young_star_cmd_diagnostic(
    experiment: SimformerExperiment,
    data_bundle: ExperimentDataBundle,
    output_dir: Path,
    *,
    case_indices: np.ndarray,
    num_samples: int,
    probability_threshold: float,
    young_logage_max: float,
    subset_probability: float,
    training_young_fraction: float | None,
    target_young_fraction: float | None,
    training_logage_bin_prior: dict[str, Any] | None,
    target_logage_bin_fractions: np.ndarray | None,
    post_calibration: dict[str, Any] | None,
    progress_every: int,
    seed: int,
) -> dict[str, Any]:
    if int(num_samples) == 0:
        return {"case_count": 0, "skipped": True}
    if int(num_samples) < 0:
        raise ValueError("young_cmd_samples must be non-negative.")
    if not 0.0 <= float(probability_threshold) <= 1.0:
        raise ValueError("young_cmd_probability_threshold must be in [0, 1].")

    case_indices = np.asarray(case_indices, dtype=np.int32)
    if case_indices.size == 0:
        return {"case_count": 0, "skipped": True}
    node_labels = list(data_bundle.metadata["node_labels"])
    if "logAge" not in node_labels:
        raise ValueError("The astro bundle has no logAge node.")
    logage_idx = node_labels.index("logAge")
    true_logage_values = np.asarray(
        data_bundle.raw_data[case_indices, logage_idx, 0]
    )
    true_threshold = np.asarray(
        young_logage_max,
        dtype=true_logage_values.dtype,
    )
    if np.any(true_logage_values > true_threshold):
        raise ValueError("young_star_cmd_diagnostic received a non-young test case.")
    true_logage = true_logage_values.astype(np.float64)

    cmd_color, cmd_absolute_g = gaia_cmd_coordinates(data_bundle, case_indices)
    global_row_indices = data_bundle.metadata.get("global_row_indices")
    post_calibration_intercept = (
        None
        if not post_calibration or not bool(post_calibration.get("enabled"))
        else float(post_calibration["logit_intercept"])
    )
    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []
    adjustment_methods: set[str] = set()
    for offset, case_index in enumerate(case_indices):
        condition_node_ids = subset_condition_node_ids(
            get_condition_node_ids(data_bundle, int(case_index)),
            rng=rng,
            subset_probability=subset_probability,
        )
        samples = sample_case(
            experiment,
            data_bundle,
            key=jrandom.PRNGKey(seed + 50_000 + offset),
            case_index=int(case_index),
            num_samples=int(num_samples),
            condition_node_ids=condition_node_ids,
        )
        posterior_logage = np.asarray(samples[:, logage_idx], dtype=np.float64)
        weights, adjustment_method = posterior_adjustment_weights(
            posterior_logage,
            young_logage_max=young_logage_max,
            training_young_fraction=training_young_fraction,
            target_young_fraction=target_young_fraction,
            training_logage_bin_prior=training_logage_bin_prior,
            target_logage_bin_fractions=target_logage_bin_fractions,
            post_calibration_intercept=post_calibration_intercept,
        )
        adjustment_methods.add(adjustment_method)
        raw_probability = float(
            np.mean(posterior_logage <= float(young_logage_max))
        )
        scoring_probability = float(
            np.sum(weights[posterior_logage <= float(young_logage_max)])
        )
        records.append(
            {
                "case_index": int(case_index),
                "global_row_index": (
                    None
                    if global_row_indices is None
                    else int(global_row_indices[int(case_index)])
                ),
                "true_logage": float(true_logage[offset]),
                "gaia_bp_rp": float(cmd_color[offset]),
                "absolute_gaia_g": float(cmd_absolute_g[offset]),
                "young_probability_raw": raw_probability,
                "young_probability_scoring": scoring_probability,
                "recovered": bool(scoring_probability >= probability_threshold),
                "conditioned_node_count": int(condition_node_ids.size),
                "posterior_effective_sample_size": float(
                    1.0 / np.square(weights).sum()
                ),
            }
        )
        if int(progress_every) > 0 and (
            (offset + 1) % int(progress_every) == 0
            or offset + 1 == case_indices.size
        ):
            print(
                "Young-star Gaia CMD: "
                f"sampled {offset + 1}/{int(case_indices.size)} true-young cases",
                flush=True,
            )

    if len(adjustment_methods) != 1:
        raise ValueError("Inconsistent posterior adjustments across young-star CMD cases.")
    scoring_probabilities = np.asarray(
        [record["young_probability_scoring"] for record in records],
        dtype=np.float64,
    )
    recovered = scoring_probabilities >= float(probability_threshold)
    plot_summary = plot_young_star_recovery_cmd(
        output_dir,
        color=cmd_color,
        absolute_g=cmd_absolute_g,
        probabilities=scoring_probabilities,
        probability_threshold=probability_threshold,
    )

    predictions_path = output_dir / "young_star_recovery_cmd.csv"
    with predictions_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    summary = {
        "case_count": int(case_indices.size),
        "true_young_count": int(case_indices.size),
        "posterior_samples_per_case": int(num_samples),
        "young_logage_max": float(young_logage_max),
        "probability_threshold": float(probability_threshold),
        "classification_rule": "young_probability_scoring >= probability_threshold",
        "posterior_adjustment": next(iter(adjustment_methods)),
        "recovered_count": int(recovered.sum()),
        "missed_count": int((~recovered).sum()),
        "recovery_fraction": float(recovered.mean()),
        "cmd_coordinate_source": "simulated_truth",
        "cmd_color_definition": "GAIA_GAIA3.Gbp_mag - GAIA_GAIA3.Grp_mag",
        "cmd_absolute_g_definition": (
            "GAIA_GAIA3.G_mag - 5*log10(rad_kpc) - 10"
        ),
        "predictions_csv": str(predictions_path),
        **plot_summary,
    }
    summary_path = output_dir / "young_star_recovery_cmd_summary.json"
    summary["summary_json"] = str(summary_path)
    save_json(summary, summary_path)
    return summary


def plot_old_star_false_positive_cmd(
    output_dir: Path,
    *,
    color: np.ndarray,
    absolute_g: np.ndarray,
    probabilities: np.ndarray,
    probability_threshold: float,
) -> dict[str, Any]:
    color = np.asarray(color, dtype=np.float64)
    absolute_g = np.asarray(absolute_g, dtype=np.float64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if not (color.shape == absolute_g.shape == probabilities.shape):
        raise ValueError("CMD coordinates and probabilities must have identical shapes.")

    finite = (
        np.isfinite(color)
        & np.isfinite(absolute_g)
        & np.isfinite(probabilities)
    )
    false_positive = probabilities >= float(probability_threshold)
    groups = [
        (
            false_positive,
            "False-positive young classifications",
            "#c51b7d",
            ">=",
        ),
        (
            ~false_positive,
            "Correctly rejected true-old stars",
            "#2b8cbe",
            "<",
        ),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.0), sharex=True, sharey=True)
    for ax, (group_mask, title, point_color, comparison) in zip(axes, groups):
        ax.scatter(
            color[finite],
            absolute_g[finite],
            s=7,
            color="0.82",
            alpha=0.18,
            linewidths=0,
            label="all true-old stars",
        )
        selected = finite & group_mask
        ax.scatter(
            color[selected],
            absolute_g[selected],
            s=18,
            color=point_color,
            alpha=0.72,
            linewidths=0.25,
            edgecolors="white",
            label=f"shown: {int(selected.sum())}",
        )
        ax.set_title(
            f"{title}\n"
            f"$p_{{\\mathrm{{young}}}} {comparison} {100.0 * probability_threshold:g}\\%$"
        )
        ax.set_xlabel(r"True Gaia $G_{\rm BP}-G_{\rm RP}$ [mag]")
        ax.grid(alpha=0.2)
        ax.legend(loc="best", frameon=True)
    axes[0].set_ylabel(r"True absolute Gaia $G$ [mag]")
    axes[0].invert_yaxis()
    fig.suptitle("False-positive young classifications across the true-old Gaia CMD")
    fig.tight_layout()
    path = output_dir / "old_star_false_positive_cmd.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return {
        "plot": str(path),
        "cmd_case_count": int(finite.sum()),
        "cmd_false_positive_count": int((finite & false_positive).sum()),
        "cmd_correct_rejection_count": int((finite & ~false_positive).sum()),
    }


def old_star_cmd_diagnostic(
    experiment: SimformerExperiment,
    data_bundle: ExperimentDataBundle,
    output_dir: Path,
    *,
    case_indices: np.ndarray,
    num_samples: int,
    probability_threshold: float,
    young_logage_max: float,
    subset_probability: float,
    training_young_fraction: float | None,
    target_young_fraction: float | None,
    training_logage_bin_prior: dict[str, Any] | None,
    target_logage_bin_fractions: np.ndarray | None,
    post_calibration: dict[str, Any] | None,
    progress_every: int,
    seed: int,
) -> dict[str, Any]:
    if int(num_samples) == 0:
        return {"case_count": 0, "skipped": True}
    if int(num_samples) < 0:
        raise ValueError("old_cmd_samples must be non-negative.")
    if not 0.0 <= float(probability_threshold) <= 1.0:
        raise ValueError("young_cmd_probability_threshold must be in [0, 1].")

    case_indices = np.asarray(case_indices, dtype=np.int32)
    if case_indices.size == 0:
        return {"case_count": 0, "skipped": True}
    node_labels = list(data_bundle.metadata["node_labels"])
    if "logAge" not in node_labels:
        raise ValueError("The astro bundle has no logAge node.")
    logage_idx = node_labels.index("logAge")
    true_logage_values = np.asarray(
        data_bundle.raw_data[case_indices, logage_idx, 0]
    )
    true_threshold = np.asarray(
        young_logage_max,
        dtype=true_logage_values.dtype,
    )
    if np.any(true_logage_values <= true_threshold):
        raise ValueError("old_star_cmd_diagnostic received a non-old test case.")
    true_logage = true_logage_values.astype(np.float64)

    cmd_color, cmd_absolute_g = gaia_cmd_coordinates(data_bundle, case_indices)
    global_row_indices = data_bundle.metadata.get("global_row_indices")
    post_calibration_intercept = (
        None
        if not post_calibration or not bool(post_calibration.get("enabled"))
        else float(post_calibration["logit_intercept"])
    )
    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []
    adjustment_methods: set[str] = set()
    for offset, case_index in enumerate(case_indices):
        condition_node_ids = subset_condition_node_ids(
            get_condition_node_ids(data_bundle, int(case_index)),
            rng=rng,
            subset_probability=subset_probability,
        )
        samples = sample_case(
            experiment,
            data_bundle,
            key=jrandom.PRNGKey(seed + 60_000 + offset),
            case_index=int(case_index),
            num_samples=int(num_samples),
            condition_node_ids=condition_node_ids,
        )
        posterior_logage = np.asarray(samples[:, logage_idx], dtype=np.float64)
        weights, adjustment_method = posterior_adjustment_weights(
            posterior_logage,
            young_logage_max=young_logage_max,
            training_young_fraction=training_young_fraction,
            target_young_fraction=target_young_fraction,
            training_logage_bin_prior=training_logage_bin_prior,
            target_logage_bin_fractions=target_logage_bin_fractions,
            post_calibration_intercept=post_calibration_intercept,
        )
        adjustment_methods.add(adjustment_method)
        raw_probability = float(
            np.mean(posterior_logage <= float(young_logage_max))
        )
        scoring_probability = float(
            np.sum(weights[posterior_logage <= float(young_logage_max)])
        )
        records.append(
            {
                "case_index": int(case_index),
                "global_row_index": (
                    None
                    if global_row_indices is None
                    else int(global_row_indices[int(case_index)])
                ),
                "true_logage": float(true_logage[offset]),
                "gaia_bp_rp": float(cmd_color[offset]),
                "absolute_gaia_g": float(cmd_absolute_g[offset]),
                "young_probability_raw": raw_probability,
                "young_probability_scoring": scoring_probability,
                "false_positive": bool(
                    scoring_probability >= probability_threshold
                ),
                "conditioned_node_count": int(condition_node_ids.size),
                "posterior_effective_sample_size": float(
                    1.0 / np.square(weights).sum()
                ),
            }
        )
        if int(progress_every) > 0 and (
            (offset + 1) % int(progress_every) == 0
            or offset + 1 == case_indices.size
        ):
            print(
                "Old-star Gaia CMD: "
                f"sampled {offset + 1}/{int(case_indices.size)} true-old cases",
                flush=True,
            )

    if len(adjustment_methods) != 1:
        raise ValueError("Inconsistent posterior adjustments across old-star CMD cases.")
    scoring_probabilities = np.asarray(
        [record["young_probability_scoring"] for record in records],
        dtype=np.float64,
    )
    false_positive = scoring_probabilities >= float(probability_threshold)
    plot_summary = plot_old_star_false_positive_cmd(
        output_dir,
        color=cmd_color,
        absolute_g=cmd_absolute_g,
        probabilities=scoring_probabilities,
        probability_threshold=probability_threshold,
    )

    predictions_path = output_dir / "old_star_false_positive_cmd.csv"
    with predictions_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    summary = {
        "case_count": int(case_indices.size),
        "true_old_count": int(case_indices.size),
        "posterior_samples_per_case": int(num_samples),
        "young_logage_max": float(young_logage_max),
        "probability_threshold": float(probability_threshold),
        "classification_rule": "young_probability_scoring >= probability_threshold",
        "posterior_adjustment": next(iter(adjustment_methods)),
        "false_positive_count": int(false_positive.sum()),
        "correct_rejection_count": int((~false_positive).sum()),
        "false_positive_rate": float(false_positive.mean()),
        "cmd_coordinate_source": "simulated_truth",
        "cmd_color_definition": "GAIA_GAIA3.Gbp_mag - GAIA_GAIA3.Grp_mag",
        "cmd_absolute_g_definition": (
            "GAIA_GAIA3.G_mag - 5*log10(rad_kpc) - 10"
        ),
        "predictions_csv": str(predictions_path),
        **plot_summary,
    }
    summary_path = output_dir / "old_star_false_positive_cmd_summary.json"
    summary["summary_json"] = str(summary_path)
    save_json(summary, summary_path)
    return summary


def _mean_standard_error(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    if values.size < 2:
        return 0.0
    return float(values.std(ddof=1) / np.sqrt(values.size))


def compact_binary_metrics(
    probabilities: np.ndarray,
    labels: np.ndarray,
    *,
    num_bins: int,
) -> dict[str, Any]:
    calibration = binary_calibration_metrics(
        probabilities,
        labels,
        num_bins=max(1, min(int(num_bins), int(np.asarray(probabilities).size))),
    )
    precision_recall = binary_precision_recall_curve(probabilities, labels)
    prevalence_brier = float(
        calibration["observed_young_fraction"]
        * (1.0 - calibration["observed_young_fraction"])
    )
    return {
        key: calibration[key]
        for key in (
            "case_count",
            "young_count",
            "observed_young_fraction",
            "mean_predicted_young_probability",
            "mean_probability_minus_observed_fraction",
            "brier_score",
            "log_loss",
            "expected_calibration_error",
        )
    } | {
        "prevalence_only_brier_score": prevalence_brier,
        "brier_skill_score": (
            None
            if prevalence_brier <= 0.0
            else float(1.0 - calibration["brier_score"] / prevalence_brier)
        ),
        "average_precision": precision_recall["average_precision"],
        "average_precision_baseline": calibration["observed_young_fraction"],
    }


def aggregate_information_records(
    records: list[dict[str, Any]],
    *,
    num_bins: int,
) -> dict[str, Any]:
    if not records:
        return {"case_count": 0, "skipped": True}
    mean_errors = np.asarray([record["logage_mean_error"] for record in records])
    median_errors = np.asarray([record["logage_median_error"] for record in records])
    crps = np.asarray([record["logage_crps"] for record in records])
    posterior_std = np.asarray([record["posterior_logage_std"] for record in records])
    pit = np.sort(np.asarray([record["pit"] for record in records]))
    sample_count = pit.size
    uniform_upper = np.arange(1, sample_count + 1, dtype=np.float64) / sample_count
    uniform_lower = np.arange(0, sample_count, dtype=np.float64) / sample_count
    pit_ks = float(max(np.max(uniform_upper - pit), np.max(pit - uniform_lower)))
    coverages = {}
    for level in (50, 80, 90):
        values = np.asarray([record[f"coverage_{level}"] for record in records], dtype=np.float64)
        observed = float(values.mean())
        nominal = level / 100.0
        coverages[str(level / 100.0)] = {
            "nominal": nominal,
            "observed": observed,
            "observed_minus_nominal": observed - nominal,
            "standard_error": float(
                np.sqrt(observed * (1.0 - observed) / max(1, values.size))
            ),
        }
    labels = np.asarray([record["true_young"] for record in records], dtype=np.bool_)
    raw_probabilities = np.asarray(
        [record["young_probability_raw"] for record in records], dtype=np.float64
    )
    scoring_probabilities = np.asarray(
        [record["young_probability_scoring"] for record in records], dtype=np.float64
    )
    return {
        "case_count": int(len(records)),
        "conditioned_node_count_mean": float(
            np.mean([record["conditioned_node_count"] for record in records])
        ),
        "conditioned_node_fraction_mean": float(
            np.mean([record["conditioned_node_fraction"] for record in records])
        ),
        "logage": {
            "mean_bias": float(mean_errors.mean()),
            "mean_bias_standard_error": _mean_standard_error(mean_errors),
            "mean_rmse": float(np.sqrt(np.mean(np.square(mean_errors)))),
            "median_mae": float(np.mean(np.abs(median_errors))),
            "mean_crps": float(crps.mean()),
            "mean_crps_standard_error": _mean_standard_error(crps),
            "mean_posterior_std": float(posterior_std.mean()),
            "mean_posterior_std_standard_error": _mean_standard_error(posterior_std),
            "mean_effective_sample_size": float(
                np.mean([record["posterior_effective_sample_size"] for record in records])
            ),
            "pit_mean": float(pit.mean()),
            "pit_ks_distance": pit_ks,
            "central_credible_interval_coverage": coverages,
        },
        "young_probability_raw": compact_binary_metrics(
            raw_probabilities,
            labels,
            num_bins=num_bins,
        ),
        "young_probability_scoring": compact_binary_metrics(
            scoring_probabilities,
            labels,
            num_bins=num_bins,
        ),
    }


def quantile_stratified_information_metrics(
    records: list[dict[str, Any]],
    *,
    value_key: str,
    num_bins: int,
    metric_bins: int,
) -> dict[str, Any]:
    finite_records = [
        record
        for record in records
        if record.get(value_key) is not None and np.isfinite(record[value_key])
    ]
    missing_count = len(records) - len(finite_records)
    if not finite_records:
        return {"case_count": 0, "missing_count": missing_count, "bins": []}
    values = np.asarray([record[value_key] for record in finite_records], dtype=np.float64)
    requested_bins = min(max(1, int(num_bins)), values.size)
    edges = np.unique(np.quantile(values, np.linspace(0.0, 1.0, requested_bins + 1)))
    if edges.size == 1:
        assignments = np.zeros(values.size, dtype=np.int32)
    else:
        assignments = np.searchsorted(edges[1:-1], values, side="right")
    bins = []
    for bin_id in range(int(assignments.max()) + 1):
        indices = np.flatnonzero(assignments == bin_id)
        bin_values = values[indices]
        bin_records = [finite_records[int(index)] for index in indices]
        bins.append(
            {
                "bin": bin_id,
                "value_min": float(bin_values.min()),
                "value_max": float(bin_values.max()),
                "value_mean": float(bin_values.mean()),
                "metrics": aggregate_information_records(bin_records, num_bins=metric_bins),
            }
        )
    return {
        "case_count": int(len(finite_records)),
        "missing_count": int(missing_count),
        "requested_bin_count": int(num_bins),
        "actual_bin_count": int(len(bins)),
        "bin_strategy": "quantile_edges_with_ties_preserved",
        "bins": bins,
    }


def _plot_stratified_metric(
    ax: Any,
    payload: dict[str, Any],
    *,
    x_label: str,
    metric_key: str,
    standard_error_key: str | None,
    y_label: str,
    nominal: float | None = None,
) -> None:
    bins = payload["bins"]
    if not bins:
        ax.axis("off")
        return
    x = np.asarray([item["value_mean"] for item in bins], dtype=np.float64)
    if metric_key.startswith("coverage_"):
        level = metric_key.split("_", 1)[1]
        y = np.asarray(
            [
                item["metrics"]["logage"]["central_credible_interval_coverage"][level][
                    "observed"
                ]
                for item in bins
            ]
        )
        yerr = np.asarray(
            [
                item["metrics"]["logage"]["central_credible_interval_coverage"][level][
                    "standard_error"
                ]
                for item in bins
            ]
        )
    else:
        y = np.asarray([item["metrics"]["logage"][metric_key] for item in bins])
        yerr = (
            None
            if standard_error_key is None
            else np.asarray(
                [item["metrics"]["logage"][standard_error_key] for item in bins]
            )
        )
    ax.errorbar(x, y, yerr=yerr, color=POSTERIOR_SAMPLE_COLOR, marker="o", capsize=3)
    if nominal is not None:
        ax.axhline(nominal, color="black", linestyle="--", linewidth=1.2)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.grid(alpha=0.25)


def plot_information_strata(
    output_dir: Path,
    *,
    snr: dict[str, Any],
    availability: dict[str, Any],
) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.0), squeeze=False)
    rows = (
        (snr, "|observed parallax SNR|", "Parallax-SNR strata"),
        (availability, "available base measurements", "Natural-availability strata"),
    )
    for row, (payload, x_label, title) in enumerate(rows):
        _plot_stratified_metric(
            axes[row, 0], payload, x_label=x_label, metric_key="mean_crps",
            standard_error_key="mean_crps_standard_error", y_label="logAge CRPS",
        )
        _plot_stratified_metric(
            axes[row, 1], payload, x_label=x_label, metric_key="mean_posterior_std",
            standard_error_key="mean_posterior_std_standard_error",
            y_label="mean posterior SD(logAge)",
        )
        _plot_stratified_metric(
            axes[row, 2], payload, x_label=x_label, metric_key="coverage_0.9",
            standard_error_key=None, y_label="90% interval coverage", nominal=0.9,
        )
        if row == 0:
            for ax in axes[row]:
                ax.set_xscale("symlog", linthresh=1.0)
        axes[row, 0].annotate(
            title,
            xy=(0.0, 1.13),
            xycoords="axes fraction",
            fontsize=12,
            fontweight="bold",
        )
    fig.suptitle("Posterior age quality by observed information", y=1.01)
    fig.tight_layout()
    path = output_dir / "posterior_quality_by_information.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_information_degradation(
    output_dir: Path,
    *,
    fraction_metrics: list[dict[str, Any]],
) -> Path:
    ordered = sorted(fraction_metrics, key=lambda item: item["evidence_fraction"])
    fractions = np.asarray([item["evidence_fraction"] for item in ordered])
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))
    plot_specs = (
        ("mean_crps", "mean_crps_standard_error", "logAge CRPS", None),
        (
            "mean_posterior_std",
            "mean_posterior_std_standard_error",
            "mean posterior SD(logAge)",
            None,
        ),
        ("coverage", "coverage_se", "90% interval coverage", 0.9),
    )
    for ax, (metric, error, label, nominal) in zip(axes, plot_specs):
        if metric == "coverage":
            y = np.asarray(
                [
                    item["metrics"]["logage"]["central_credible_interval_coverage"]["0.9"][
                        "observed"
                    ]
                    for item in ordered
                ]
            )
            yerr = np.asarray(
                [
                    item["metrics"]["logage"]["central_credible_interval_coverage"]["0.9"][
                        "standard_error"
                    ]
                    for item in ordered
                ]
            )
        else:
            y = np.asarray([item["metrics"]["logage"][metric] for item in ordered])
            yerr = np.asarray([item["metrics"]["logage"][error] for item in ordered])
        ax.errorbar(
            fractions,
            y,
            yerr=yerr,
            color=POSTERIOR_SAMPLE_COLOR,
            marker="o",
            capsize=3,
        )
        if nominal is not None:
            ax.axhline(nominal, color="black", linestyle="--", linewidth=1.2)
        ax.set_xlabel("fraction of available values conditioned on")
        ax.set_ylabel(label)
        ax.set_xlim(-0.03, 1.03)
        ax.grid(alpha=0.25)
    fig.suptitle("Controlled evidence-removal stress test")
    fig.tight_layout()
    path = output_dir / "posterior_information_degradation.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def information_degradation_diagnostic(
    experiment: SimformerExperiment,
    data_bundle: ExperimentDataBundle,
    output_dir: Path,
    *,
    case_indices: np.ndarray,
    num_samples: int,
    fractions: np.ndarray,
    num_bins: int,
    young_logage_max: float,
    training_young_fraction: float | None,
    target_young_fraction: float | None,
    training_logage_bin_prior: dict[str, Any] | None,
    target_logage_bin_fractions: np.ndarray | None,
    post_calibration: dict[str, Any] | None,
    progress_every: int,
    seed: int,
) -> dict[str, Any]:
    if case_indices.size == 0:
        return {"case_count": 0, "skipped": True}
    if int(num_samples) <= 0:
        raise ValueError("information_degradation_samples must be positive.")
    if int(num_bins) <= 0:
        raise ValueError("information_degradation_bins must be positive.")

    metadata = data_bundle.metadata
    node_labels, _, observable_node_ids, observable_feature_index = node_metadata(data_bundle)
    if "logAge" not in node_labels:
        raise ValueError("The astro bundle has no logAge node.")
    logage_idx = node_labels.index("logAge")
    observable_kinds = list(metadata.get("observable_kinds", []))
    if len(observable_kinds) != observable_node_ids.size:
        observable_kinds = ["column"] * observable_node_ids.size
    base_observable_node_ids = observable_node_ids[
        np.asarray([kind == "column" for kind in observable_kinds], dtype=np.bool_)
    ]
    parallax_snr_idx = node_labels.index("parallax_snr") if "parallax_snr" in node_labels else None
    global_row_indices = metadata.get("global_row_indices")
    post_calibration_intercept = None
    if post_calibration and post_calibration.get("enabled"):
        post_calibration_intercept = float(post_calibration["logit_intercept"])

    records = []
    adjustment_method = None
    for case_offset, case_index_value in enumerate(case_indices):
        case_index = int(case_index_value)
        available_node_ids = get_condition_node_ids(data_bundle, case_index)
        subsets = nested_condition_subsets(
            available_node_ids,
            fractions=fractions,
            seed=seed + 10_000 + case_index,
        )
        node_features, _ = get_case_context(data_bundle, case_index)
        if node_features is None:
            available_base_count = int(base_observable_node_ids.size)
        else:
            available_base_count = int(
                np.sum(node_features[base_observable_node_ids, observable_feature_index] > 0.5)
            )
        parallax_abs_snr = None
        if parallax_snr_idx is not None and parallax_snr_idx in set(available_node_ids.tolist()):
            parallax_abs_snr = float(
                abs(np.asarray(data_bundle.raw_data[case_index, parallax_snr_idx, 0]).item())
            )
        true_logage = float(np.asarray(data_bundle.raw_data[case_index, logage_idx, 0]).item())
        true_young = bool(true_logage <= float(young_logage_max))
        shared_key = jrandom.PRNGKey(seed + 200_000 + case_offset)
        for fraction in fractions:
            conditioned_node_ids = subsets[float(fraction)]
            samples = sample_case(
                experiment,
                data_bundle,
                key=shared_key,
                case_index=case_index,
                num_samples=int(num_samples),
                condition_node_ids=conditioned_node_ids,
            )
            posterior_logage = np.asarray(samples[:, logage_idx], dtype=np.float64)
            young_count = int(np.sum(posterior_logage <= float(young_logage_max)))
            raw_probability = float(young_count / int(num_samples))
            raw_smoothed_probability = float((young_count + 0.5) / (int(num_samples) + 1.0))
            weights, current_adjustment_method = posterior_adjustment_weights(
                posterior_logage,
                young_logage_max=young_logage_max,
                training_young_fraction=training_young_fraction,
                target_young_fraction=target_young_fraction,
                training_logage_bin_prior=training_logage_bin_prior,
                target_logage_bin_fractions=target_logage_bin_fractions,
                post_calibration_intercept=post_calibration_intercept,
            )
            if adjustment_method is None:
                adjustment_method = current_adjustment_method
            metrics = posterior_logage_case_metrics(
                posterior_logage,
                true_logage,
                young_logage_max=young_logage_max,
                weights=weights,
            )
            scoring_probability = metrics["young_probability_adjusted"]
            if target_logage_bin_fractions is not None:
                corrected = logage_bin_importance_correction(
                    posterior_logage,
                    young_logage_max=young_logage_max,
                    bin_boundaries=training_logage_bin_prior["logage_bin_boundaries"],
                    model_bin_fractions=training_logage_bin_prior["model_bin_fractions"],
                    target_bin_fractions=target_logage_bin_fractions,
                )
                scoring_probability = float(corrected["probability"])
                smoothed_for_intercept = float(corrected["smoothed_probability"])
            elif target_young_fraction is not None:
                scoring_probability = float(
                    prior_correct_binary_probabilities(
                        np.asarray([raw_probability]),
                        source_young_fraction=training_young_fraction,
                        target_young_fraction=target_young_fraction,
                    )[0]
                )
                smoothed_for_intercept = float(
                    prior_correct_binary_probabilities(
                        np.asarray([raw_smoothed_probability]),
                        source_young_fraction=training_young_fraction,
                        target_young_fraction=target_young_fraction,
                    )[0]
                )
            else:
                smoothed_for_intercept = raw_smoothed_probability
            if post_calibration_intercept is not None:
                scoring_probability = float(
                    apply_binary_logit_intercept(
                        np.asarray([smoothed_for_intercept]),
                        post_calibration_intercept,
                    )[0]
                )
            records.append(
                {
                    "case_index": case_index,
                    "global_row_index": (
                        None if global_row_indices is None else int(global_row_indices[case_index])
                    ),
                    "evidence_fraction": float(fraction),
                    "true_logage": true_logage,
                    "true_young": true_young,
                    "naturally_available_condition_node_count": int(available_node_ids.size),
                    "naturally_available_base_measurement_count": available_base_count,
                    "parallax_abs_snr": parallax_abs_snr,
                    "conditioned_node_count": int(conditioned_node_ids.size),
                    "conditioned_node_ids": ";".join(
                        str(int(node_id)) for node_id in conditioned_node_ids
                    ),
                    "conditioned_node_labels": ";".join(
                        node_labels[int(node_id)] for node_id in conditioned_node_ids
                    ),
                    "conditioned_node_fraction": (
                        0.0
                        if available_node_ids.size == 0
                        else float(conditioned_node_ids.size / available_node_ids.size)
                    ),
                    "young_probability_raw": raw_probability,
                    "young_probability_scoring": scoring_probability,
                    **metrics,
                }
            )
        if int(progress_every) > 0 and (
            (case_offset + 1) % int(progress_every) == 0
            or case_offset + 1 == case_indices.size
        ):
            print(
                "Information degradation: "
                f"sampled {case_offset + 1}/{int(case_indices.size)} cases "
                f"across {int(fractions.size)} evidence levels",
                flush=True,
            )

    baseline_records = [
        record
        for record in records
        if np.isclose(record["evidence_fraction"], 1.0, rtol=0.0, atol=1e-12)
    ]
    fraction_metrics = []
    for fraction in fractions:
        fraction_records = [
            record
            for record in records
            if np.isclose(
                record["evidence_fraction"], float(fraction), rtol=0.0, atol=1e-12
            )
        ]
        fraction_metrics.append(
            {
                "evidence_fraction": float(fraction),
                "metrics": aggregate_information_records(
                    fraction_records,
                    num_bins=num_bins,
                ),
            }
        )
    snr_metrics = quantile_stratified_information_metrics(
        baseline_records,
        value_key="parallax_abs_snr",
        num_bins=num_bins,
        metric_bins=num_bins,
    )
    availability_metrics = quantile_stratified_information_metrics(
        baseline_records,
        value_key="naturally_available_base_measurement_count",
        num_bins=num_bins,
        metric_bins=num_bins,
    )
    strata_plot = plot_information_strata(
        output_dir,
        snr=snr_metrics,
        availability=availability_metrics,
    )
    degradation_plot = plot_information_degradation(
        output_dir,
        fraction_metrics=fraction_metrics,
    )

    predictions_path = output_dir / "posterior_information_predictions.csv"
    with predictions_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    summary = {
        "case_count": int(case_indices.size),
        "case_indices": case_indices.astype(int).tolist(),
        "posterior_samples_per_case_and_level": int(num_samples),
        "evidence_fractions": fractions.astype(float).tolist(),
        "evidence_definition": (
            "Nested subsets of naturally observable value nodes; node/global detection metadata "
            "and other global context remain fixed. Fraction zero is metadata-only, not an "
            "unconditional population prior."
        ),
        "snr_definition": "absolute observed parallax_obs / parallax_err for detected parallaxes",
        "availability_definition": (
            "count of naturally detected base measurement columns; derived colors and "
            "parallax_snr are not double-counted"
        ),
        "posterior_adjustment": adjustment_method,
        "probability_scoring_definition": (
            "raw Monte Carlo posterior mass unless a requested prior correction and/or held-out "
            "logit-intercept calibration is active"
        ),
        "baseline": aggregate_information_records(baseline_records, num_bins=num_bins),
        "by_parallax_snr": snr_metrics,
        "by_natural_measurement_availability": availability_metrics,
        "by_evidence_fraction": fraction_metrics,
        "predictions_csv": str(predictions_path),
        "quality_by_information_plot": str(strata_plot),
        "information_degradation_plot": str(degradation_plot),
    }
    summary_path = output_dir / "posterior_information_summary.json"
    save_json(summary, summary_path)
    summary["summary_json"] = str(summary_path)
    return summary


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
    if args.young_cmd_samples < 0:
        raise ValueError("young_cmd_samples must be non-negative.")
    if args.old_cmd_samples < 0:
        raise ValueError("old_cmd_samples must be non-negative.")
    if not 0.0 <= args.young_cmd_probability_threshold <= 1.0:
        raise ValueError("young_cmd_probability_threshold must be in [0, 1].")
    if (
        args.young_probability_target_young_fraction is not None
        and not 0.0 < args.young_probability_target_young_fraction < 1.0
    ):
        raise ValueError("young_probability_target_young_fraction must be strictly between 0 and 1.")
    if (
        args.young_probability_target_young_fraction is not None
        and args.young_probability_target_logage_bin_fractions is not None
    ):
        raise ValueError(
            "Binary and multi-bin young-probability prior corrections are mutually exclusive."
        )
    if not 0.0 <= args.young_probability_post_calibration_fraction < 1.0:
        raise ValueError("young_probability_post_calibration_fraction must be in [0, 1).")
    if args.information_degradation_cases < 0:
        raise ValueError("information_degradation_cases must be non-negative.")
    if (
        args.information_degradation_cases > 0
        and args.information_degradation_samples <= 0
    ):
        raise ValueError(
            "information_degradation_samples must be positive when the diagnostic is enabled."
        )
    if args.information_degradation_cases > 0 and args.information_degradation_bins <= 0:
        raise ValueError(
            "information_degradation_bins must be positive when the diagnostic is enabled."
        )
    information_degradation_fractions = parse_evidence_fractions(
        args.information_degradation_fractions
    )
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
    training_age_prior = setup.get("training_age_prior") or {}
    training_logage_bin_prior = training_logage_bin_prior_from_setup(setup)
    target_logage_bin_fractions = resolve_target_logage_bin_fractions(
        args.young_probability_target_logage_bin_fractions,
        training_logage_bin_prior,
    )
    recorded_young_logage_max = training_age_prior.get("young_logage_max")
    if (
        (
            args.young_probability_target_young_fraction is not None
            or target_logage_bin_fractions is not None
        )
        and recorded_young_logage_max is not None
        and not np.isclose(float(recorded_young_logage_max), float(args.young_logage_max))
    ):
        raise ValueError(
            "Prior correction threshold does not match the checkpoint training_age_prior: "
            f"{args.young_logage_max} != {recorded_young_logage_max}."
        )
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
    information_candidate_mask = np.ones(test_bundle.raw_data.shape[0], dtype=bool)
    information_candidate_mask[young_probability_indices] = False
    information_degradation_indices = select_cases(
        test_bundle,
        candidate_mask=information_candidate_mask,
        max_cases=args.information_degradation_cases,
        seed=args.eval_seed + 4,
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
        target_young_fraction=args.young_probability_target_young_fraction,
        training_logage_bin_prior=training_logage_bin_prior,
        target_logage_bin_fractions=target_logage_bin_fractions,
        post_calibration_fraction=args.young_probability_post_calibration_fraction,
        progress_every=args.young_probability_progress_every,
        seed=args.eval_seed + 70,
    )

    young_star_cmd = young_star_cmd_diagnostic(
        experiment,
        test_bundle,
        output_dir,
        case_indices=np.flatnonzero(young_mask).astype(np.int32),
        num_samples=args.young_cmd_samples,
        probability_threshold=args.young_cmd_probability_threshold,
        young_logage_max=args.young_logage_max,
        subset_probability=args.condition_subset_probability,
        training_young_fraction=training_young_fraction_from_setup(setup),
        target_young_fraction=args.young_probability_target_young_fraction,
        training_logage_bin_prior=training_logage_bin_prior,
        target_logage_bin_fractions=target_logage_bin_fractions,
        post_calibration=young_probability_calibration.get("post_calibration"),
        progress_every=args.young_cmd_progress_every,
        seed=args.eval_seed + 75,
    )

    old_star_cmd = old_star_cmd_diagnostic(
        experiment,
        test_bundle,
        output_dir,
        case_indices=np.flatnonzero(old_mask).astype(np.int32),
        num_samples=args.old_cmd_samples,
        probability_threshold=args.young_cmd_probability_threshold,
        young_logage_max=args.young_logage_max,
        subset_probability=args.condition_subset_probability,
        training_young_fraction=training_young_fraction_from_setup(setup),
        target_young_fraction=args.young_probability_target_young_fraction,
        training_logage_bin_prior=training_logage_bin_prior,
        target_logage_bin_fractions=target_logage_bin_fractions,
        post_calibration=young_probability_calibration.get("post_calibration"),
        progress_every=args.old_cmd_progress_every,
        seed=args.eval_seed + 76,
    )

    information_degradation = information_degradation_diagnostic(
        experiment,
        test_bundle,
        output_dir,
        case_indices=information_degradation_indices,
        num_samples=args.information_degradation_samples,
        fractions=information_degradation_fractions,
        num_bins=args.information_degradation_bins,
        young_logage_max=args.young_logage_max,
        training_young_fraction=training_young_fraction_from_setup(setup),
        target_young_fraction=args.young_probability_target_young_fraction,
        training_logage_bin_prior=training_logage_bin_prior,
        target_logage_bin_fractions=target_logage_bin_fractions,
        post_calibration=young_probability_calibration.get("post_calibration"),
        progress_every=args.information_degradation_progress_every,
        seed=args.eval_seed + 80,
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
        "young_star_cmd": young_star_cmd,
        "old_star_cmd": old_star_cmd,
        "information_degradation": information_degradation,
        "tarp": tarp_summaries,
    }
    summary_path = output_dir / "astro_evaluation_summary.json"
    save_json(summary, summary_path)
    print(f"Saved astro evaluation outputs to {output_dir}")
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
