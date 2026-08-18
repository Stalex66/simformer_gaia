from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import jax
import jax.random as jrandom
import numpy as np

from train_interface.astro_data import (
    DEFAULT_YOUNG_LOGAGE_MAX,
    age_bin_resampling_probabilities,
    assign_logage_bins,
    build_astro_data_bundle,
    compute_astro_streaming_stats,
    iter_normalized_astro_training_batches,
    select_age_bin_resampled_indices,
    select_binary_resampled_indices,
    validate_logage_bin_boundaries,
    young_resampling_probabilities,
)
from train_interface.experiment import ExperimentConfig, SimformerExperiment


DEFAULT_PARQUET_PATH = (
    "/n/holystore01/LABS/itc_lab/Lab/to-Sebastian/"
    "filledNANs_emulator_galaxyfull/"
    "galaxia_clusters_fields1234_balanced_young_filledNANs.parquet"
)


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
    if not 0.0 <= parsed <= 1.0:
        raise argparse.ArgumentTypeError("Value must be in [0, 1], or 'none'.")
    return parsed


def _csv_or_none(value: str | None) -> list[str] | None:
    if value is None or value.strip() == "":
        return None
    return [part.strip() for part in value.split(",") if part.strip()]


def _csv_floats_or_none(value: str | None) -> list[float] | None:
    parts = _csv_or_none(value)
    return None if parts is None else [float(part) for part in parts]


def _config_to_dict(config: ExperimentConfig) -> dict[str, object]:
    return {
        "SDEConfig": asdict(config.sde),
        "SimformerConfig": asdict(config.simformer),
        "TransformerConfig": asdict(config.transformer),
        "TrainingConfig": asdict(config.training),
        "DiffusionConfig": asdict(config.diffusion),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train astro Simformer by streaming the parquet dataset instead of materializing it."
    )
    parser.add_argument("--parquet-path", default=DEFAULT_PARQUET_PATH)
    parser.add_argument("--config-path", default="simformer_config_astro_medium.json")
    parser.add_argument("--checkpoint-dir", default="model_checkpoint_astro_streaming")
    parser.add_argument("--stats-json", default=None, help="Defaults to <checkpoint-dir>/astro_streaming_stats.json.")
    parser.add_argument("--recompute-stats", action="store_true")
    parser.add_argument("--stats-only", action="store_true")
    parser.add_argument(
        "--resume-from",
        default=None,
        help="Optional parameter checkpoint to warm-start from. Use 'best' for <checkpoint-dir>/best_model.pkl.",
    )
    parser.add_argument("--theta-columns", default=None)
    parser.add_argument("--observable-columns", default=None)
    parser.add_argument("--no-derived-observables", action="store_true")
    parser.add_argument("--dust-column", default="Av_2d_infinity")
    parser.add_argument("--no-detection-global-features", action="store_true")
    parser.add_argument("--no-global-normalization", action="store_true")
    parser.add_argument("--stream-batch-rows", type=int, default=65_536)
    parser.add_argument("--stats-scan-rows", type=_none_or_int, default=None)
    parser.add_argument("--validation-rows", type=int, default=16_384)
    parser.add_argument("--validation-scan-rows", type=_none_or_int, default=2_000_000)
    parser.add_argument("--init-rows", type=int, default=2048)
    parser.add_argument("--init-scan-rows", type=_none_or_int, default=200_000)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--steps-per-epoch", type=_none_or_int, default=None)
    parser.add_argument("--batch-size", type=int, default=1024, help="Per-device batch size.")
    parser.add_argument(
        "--age-stratified-batches",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Spread young logAge rows across streaming batches without changing epoch-level row weights.",
    )
    parser.add_argument(
        "--stratified-young-fraction",
        type=_none_or_float,
        default=None,
        help="Young fraction used by streaming stratified batches. Defaults to full-parquet stats.",
    )
    parser.add_argument(
        "--resample-young-fraction",
        type=_none_or_float,
        default=None,
        help=(
            "Change the expected training age prior by retaining all rows from the rarer "
            "young/old stratum and reproducibly thinning the other stratum. Disabled by default."
        ),
    )
    parser.add_argument(
        "--resample-logage-bin-boundaries",
        default=None,
        help=(
            "Comma-separated interior logAge boundaries for multi-bin resampling. Bins are "
            "(-inf,b0], (b0,b1], ..., (bN,+inf); include the young threshold explicitly."
        ),
    )
    parser.add_argument(
        "--resample-logage-target-weights",
        default=None,
        help=(
            "Comma-separated positive target weights, one per logAge bin. Weights are "
            "normalized to fractions and require --resample-logage-bin-boundaries."
        ),
    )
    parser.add_argument(
        "--min-young-per-batch",
        type=int,
        default=0,
        help="Optional minimum young rows per global batch. Nonzero values can change effective age weighting.",
    )
    parser.add_argument(
        "--max-stratification-buffer-batches",
        type=int,
        default=256,
        help="Maximum global batches to buffer while waiting for the requested young/old mix.",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--inner-train-loop-size", type=int, default=200)
    parser.add_argument("--early-stopping-patience", type=int, default=20)
    parser.add_argument("--validation-steps", type=int, default=5)
    parser.add_argument("--validation-batch-size", type=int, default=0)
    parser.add_argument("--log-every-steps", type=int, default=500)
    parser.add_argument("--young-logage-max", type=float, default=DEFAULT_YOUNG_LOGAGE_MAX)
    parser.add_argument("--wandb-project", default=None)
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--wandb-run-name", default=None)
    parser.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default=None)
    parser.add_argument("--disable-wandb", action="store_true")
    return parser.parse_args()


def _load_or_compute_stats(args: argparse.Namespace, stats_path: Path) -> dict[str, Any]:
    requested_boundaries = validate_logage_bin_boundaries(
        _csv_floats_or_none(args.resample_logage_bin_boundaries)
    )
    if stats_path.exists() and not args.recompute_stats:
        cached = json.loads(stats_path.read_text(encoding="utf-8"))
        cached_boundaries = cached.get("logage_bin_boundaries")
        if requested_boundaries is None:
            return cached
        if (
            cached_boundaries is not None
            and np.array_equal(
                np.asarray(cached_boundaries, dtype=np.float64),
                requested_boundaries,
            )
            and len(cached.get("logage_bin_counts", [])) == requested_boundaries.size + 1
        ):
            return cached
        print("Cached streaming stats do not contain the requested logAge bins; recomputing.")

    stats = compute_astro_streaming_stats(
        args.parquet_path,
        theta_columns=_csv_or_none(args.theta_columns),
        observable_columns=_csv_or_none(args.observable_columns),
        batch_rows=args.stream_batch_rows,
        max_rows=args.stats_scan_rows,
        include_derived_observables=not args.no_derived_observables,
        dust_column=None if args.dust_column.lower() in {"none", "null"} else args.dust_column,
        include_detection_global_features=not args.no_detection_global_features,
        normalize_global_features=not args.no_global_normalization,
        young_logage_max=args.young_logage_max,
        logage_bin_boundaries=requested_boundaries,
    )
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def _configure_wandb(config: ExperimentConfig, args: argparse.Namespace) -> None:
    if args.disable_wandb or args.wandb_mode == "disabled":
        config.training.wandb_project = ""
    elif args.wandb_project is not None:
        config.training.wandb_project = args.wandb_project
    if args.wandb_entity is not None:
        config.training.wandb_entity = args.wandb_entity
    if args.wandb_run_name is not None:
        config.training.wandb_run_name = args.wandb_run_name
    if args.wandb_mode is not None and args.wandb_mode != "disabled":
        config.training.wandb_mode = args.wandb_mode


def _resolve_resume_path(value: str | None, checkpoint_dir: Path, config: ExperimentConfig) -> Path | None:
    if value is None or str(value).strip().lower() in {"", "none", "null"}:
        return None
    if str(value).strip().lower() == "best":
        candidate = checkpoint_dir / config.training.best_model_filename
    else:
        candidate = Path(value).expanduser()
        if not candidate.is_absolute():
            candidate = (Path.cwd() / candidate).resolve()
    if not candidate.exists():
        raise FileNotFoundError(f"Resume checkpoint does not exist: {candidate}")
    return candidate


def _bundle_with_stats(args: argparse.Namespace, stats: dict[str, Any], *, max_rows: int, scan_rows: int | None, seed: int):
    return build_astro_data_bundle(
        args.parquet_path,
        theta_columns=_csv_or_none(args.theta_columns),
        observable_columns=_csv_or_none(args.observable_columns),
        max_rows=max_rows,
        scan_rows=scan_rows,
        batch_rows=args.stream_batch_rows,
        seed=seed,
        randomize_scan_rows=True,
        randomized_row_group_sampling="proportional",
        include_derived_observables=not args.no_derived_observables,
        dust_column=None if args.dust_column.lower() in {"none", "null"} else args.dust_column,
        include_detection_global_features=not args.no_detection_global_features,
        normalize_global_features=not args.no_global_normalization,
        global_feature_stats=stats["global_feature_stats"],
        uncertainty_stats=stats["uncertainty_stats"],
        means=stats["value_means"],
        stds=stats["value_stds"],
        include_global_row_indices=True,
    )


def main() -> None:
    args = parse_args()
    if args.resample_young_fraction is not None and not 0.0 < args.resample_young_fraction < 1.0:
        raise ValueError("resample_young_fraction must be strictly between 0 and 1.")
    logage_bin_boundaries = validate_logage_bin_boundaries(
        _csv_floats_or_none(args.resample_logage_bin_boundaries)
    )
    logage_target_weights = _csv_floats_or_none(args.resample_logage_target_weights)
    if logage_bin_boundaries is None and logage_target_weights is not None:
        raise ValueError(
            "--resample-logage-target-weights requires --resample-logage-bin-boundaries."
        )
    if (
        logage_bin_boundaries is not None
        and logage_target_weights is None
        and not args.stats_only
    ):
        raise ValueError(
            "--resample-logage-target-weights is required for training; omit it only "
            "with --stats-only to inspect source bucket counts."
        )
    if args.resample_young_fraction is not None and logage_bin_boundaries is not None:
        raise ValueError(
            "--resample-young-fraction cannot be combined with multi-bin logAge resampling."
        )
    logage_target_fractions = None
    if logage_bin_boundaries is not None and logage_target_weights is not None:
        if not np.any(np.isclose(logage_bin_boundaries, args.young_logage_max, atol=1e-12)):
            raise ValueError(
                "Multi-bin logAge resampling requires --young-logage-max to appear exactly "
                "among --resample-logage-bin-boundaries."
            )
        weights = np.asarray(logage_target_weights, dtype=np.float64)
        if weights.ndim != 1 or weights.size != logage_bin_boundaries.size + 1:
            raise ValueError(
                "The number of target weights must equal the number of logAge boundaries + 1."
            )
        if not np.all(np.isfinite(weights)) or np.any(weights <= 0.0):
            raise ValueError("All logAge target weights must be finite and strictly positive.")
        logage_target_fractions = weights / weights.sum()
    checkpoint_dir = Path(args.checkpoint_dir).expanduser().resolve()
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    stats_path = (
        checkpoint_dir / "astro_streaming_stats.json"
        if args.stats_json is None
        else Path(args.stats_json).expanduser().resolve()
    )

    stats = _load_or_compute_stats(args, stats_path)
    print(
        "Streaming stats: "
        f"rows={stats['rows']} young_fraction={stats['young_fraction']:.4f} "
        f"stats_json={stats_path}"
    )
    if stats.get("logage_bin_counts") is not None:
        print(
            "Streaming logAge-bin stats: "
            f"boundaries={stats['logage_bin_boundaries']} "
            f"counts={stats['logage_bin_counts']} "
            f"fractions={stats['logage_bin_fractions']}"
        )
    if args.stats_only:
        if logage_target_fractions is not None:
            source_preview = np.asarray(stats["logage_bin_fractions"], dtype=np.float64)
            preview = age_bin_resampling_probabilities(
                source_preview,
                logage_target_fractions,
            )
            young_boundary_index = int(
                np.flatnonzero(
                    np.isclose(logage_bin_boundaries, args.young_logage_max, atol=1e-12)
                )[0]
            )
            print(
                "Streaming logAge-bin resampling preview: "
                f"target={preview['target_bin_fractions']} "
                f"keep={preview['bin_inclusion_probabilities']} "
                f"expected_rows_kept={preview['expected_retained_fraction']:.6f} "
                f"estimated_rows={round(int(stats['rows']) * preview['expected_retained_fraction'])} "
                f"model_young_fraction="
                f"{sum(preview['target_bin_fractions'][: young_boundary_index + 1]):.6f}"
            )
        return

    config = ExperimentConfig.from_json(args.config_path)
    _configure_wandb(config, args)
    config.training.validation_fraction = 0.0
    config.training.validation_steps = int(args.validation_steps)
    config.training.validation_batch_size = int(args.validation_batch_size)
    config.training.stratified_batching = False

    validation_bundle = _bundle_with_stats(
        args,
        stats,
        max_rows=args.validation_rows,
        scan_rows=args.validation_scan_rows,
        seed=args.seed + 10_000,
    )
    validation_rows = validation_bundle.metadata.get("global_row_indices", [])
    init_bundle = _bundle_with_stats(
        args,
        stats,
        max_rows=args.init_rows,
        scan_rows=args.init_scan_rows,
        seed=args.seed + 20_000,
    )

    source_young_fraction = float(stats["young_fraction"])
    binary_age_resampling = (
        None
        if args.resample_young_fraction is None
        else young_resampling_probabilities(
            source_young_fraction,
            float(args.resample_young_fraction),
        )
    )
    multibin_age_resampling = None
    source_logage_bin_counts = None
    source_logage_bin_fractions = None
    young_bin_count = None
    if logage_bin_boundaries is not None:
        cached_boundaries = np.asarray(stats.get("logage_bin_boundaries"), dtype=np.float64)
        if not np.array_equal(cached_boundaries, logage_bin_boundaries):
            raise ValueError("Streaming statistics do not match the requested logAge boundaries.")
        source_logage_bin_counts = np.asarray(stats["logage_bin_counts"], dtype=np.int64)
        if source_logage_bin_counts.size != logage_bin_boundaries.size + 1:
            raise ValueError("Streaming statistics contain the wrong number of logAge bins.")
        source_logage_bin_fractions = (
            source_logage_bin_counts.astype(np.float64) / source_logage_bin_counts.sum()
        )
        multibin_age_resampling = age_bin_resampling_probabilities(
            source_logage_bin_fractions,
            logage_target_fractions,
        )
        young_boundary_index = int(
            np.flatnonzero(
                np.isclose(logage_bin_boundaries, args.young_logage_max, atol=1e-12)
            )[0]
        )
        young_bin_count = young_boundary_index + 1

    if multibin_age_resampling is not None:
        effective_training_young_fraction = float(
            np.sum(logage_target_fractions[:young_bin_count])
        )
    elif binary_age_resampling is not None:
        effective_training_young_fraction = float(
            binary_age_resampling["target_young_fraction"]
        )
    else:
        effective_training_young_fraction = source_young_fraction
    age_resampling_enabled = (
        binary_age_resampling is not None or multibin_age_resampling is not None
    )
    if (
        age_resampling_enabled
        and args.stratified_young_fraction is not None
        and not math.isclose(
            float(args.stratified_young_fraction),
            effective_training_young_fraction,
            rel_tol=0.0,
            abs_tol=1e-12,
        )
    ):
        raise ValueError(
            "When age resampling is enabled, --stratified-young-fraction must be "
            "omitted or match the resulting model young fraction."
        )
    if multibin_age_resampling is not None:
        expected_retained_fraction = float(
            multibin_age_resampling["expected_retained_fraction"]
        )
    elif binary_age_resampling is not None:
        expected_retained_fraction = float(
            binary_age_resampling["expected_retained_fraction"]
        )
    else:
        expected_retained_fraction = 1.0

    validation_loss_indices = np.arange(validation_bundle.training_data.shape[0], dtype=np.int64)
    validation_node_labels = list(validation_bundle.metadata["node_labels"])
    validation_logage_idx = validation_node_labels.index("logAge")
    validation_logage = validation_bundle.raw_data[:, validation_logage_idx, 0]
    validation_bin_assignments = None
    if multibin_age_resampling is not None:
        validation_bin_assignments = assign_logage_bins(
            validation_logage,
            logage_bin_boundaries,
        )
        validation_loss_indices = select_age_bin_resampled_indices(
            validation_bin_assignments,
            logage_target_fractions,
            seed=args.seed + 30_000,
        )
    elif binary_age_resampling is not None:
        validation_young_mask = (
            validation_logage <= args.young_logage_max
        )
        validation_loss_indices = select_binary_resampled_indices(
            validation_young_mask,
            effective_training_young_fraction,
            seed=args.seed + 30_000,
        )
    validation_loss_logage_idx = list(validation_bundle.metadata["node_labels"]).index("logAge")
    validation_loss_young = (
        validation_bundle.raw_data[validation_loss_indices, validation_loss_logage_idx, 0]
        <= args.young_logage_max
    )
    validation_loss_sampling = {
        "kind": "full_saved_validation" if not age_resampling_enabled else "model_prior_view",
        "rows": int(validation_loss_indices.size),
        "young_rows": int(validation_loss_young.sum()),
        "young_fraction": float(validation_loss_young.mean()),
        "global_row_indices": np.asarray(validation_rows, dtype=np.int64)[
            np.asarray(validation_loss_indices, dtype=np.int64)
        ].tolist(),
    }
    if validation_bin_assignments is not None:
        selected_bin_counts = np.bincount(
            validation_bin_assignments[validation_loss_indices],
            minlength=logage_target_fractions.size,
        )
        validation_loss_sampling["logage_bin_counts"] = selected_bin_counts.tolist()
        validation_loss_sampling["logage_bin_fractions"] = (
            selected_bin_counts / selected_bin_counts.sum()
        ).astype(float).tolist()

    config.training.posterior_condition_node_ids = list(init_bundle.metadata["observable_node_ids"])
    config.training.posterior_observable_feature_index = int(
        init_bundle.metadata["node_feature_names"].index("observable_flag")
    )

    experiment = SimformerExperiment(
        config,
        init_bundle,
        init_key=jrandom.PRNGKey(args.seed),
        checkpoint_dir=str(checkpoint_dir),
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        inner_train_loop_size=args.inner_train_loop_size,
        early_stopping_patience=args.early_stopping_patience,
    )
    resume_path = _resolve_resume_path(args.resume_from, checkpoint_dir, config)
    if resume_path is not None:
        experiment.load_best_model(str(resume_path))
        print(f"Warm-started parameters from: {resume_path}")

    experiment.model.validation_data = validation_bundle.training_data[validation_loss_indices]
    experiment.model.validation_node_features = validation_bundle.node_features[validation_loss_indices]
    experiment.model.validation_global_features = validation_bundle.global_features[validation_loss_indices]
    experiment.model.validation_steps = int(args.validation_steps)
    if args.validation_batch_size:
        experiment.model.validation_batch_size = int(args.validation_batch_size)

    global_batch_size = int(args.batch_size) * int(jax.local_device_count())
    estimated_training_rows = max(1, int(stats["rows"]) - len(validation_rows))
    estimated_training_rows = max(
        1,
        int(round(estimated_training_rows * expected_retained_fraction)),
    )
    estimated_steps = math.ceil(
        estimated_training_rows / max(1, global_batch_size)
    )
    steps_per_epoch = args.steps_per_epoch if args.steps_per_epoch is not None else estimated_steps
    stratified_young_fraction = (
        effective_training_young_fraction
        if args.stratified_young_fraction is None
        else float(args.stratified_young_fraction)
    )

    training_age_prior: dict[str, Any] = {
        "kind": (
            "logage_bin_resampling"
            if multibin_age_resampling is not None
            else "binary_young_resampling"
            if binary_age_resampling is not None
            else "natural_streaming"
        ),
        "young_logage_max": float(args.young_logage_max),
        "source_young_fraction": source_young_fraction,
        "model_young_fraction": effective_training_young_fraction,
        "expected_retained_fraction": expected_retained_fraction,
    }
    if multibin_age_resampling is not None:
        training_age_prior.update(
            {
                "logage_bin_boundaries": logage_bin_boundaries.astype(float).tolist(),
                "source_bin_counts": source_logage_bin_counts.astype(int).tolist(),
                "source_bin_fractions": source_logage_bin_fractions.astype(float).tolist(),
                "model_bin_fractions": logage_target_fractions.astype(float).tolist(),
                "bin_inclusion_probabilities": multibin_age_resampling[
                    "bin_inclusion_probabilities"
                ],
            }
        )
    else:
        training_age_prior.update(
            {
                "young_inclusion_probability": (
                    1.0
                    if binary_age_resampling is None
                    else binary_age_resampling["young_inclusion_probability"]
                ),
                "old_inclusion_probability": (
                    1.0
                    if binary_age_resampling is None
                    else binary_age_resampling["old_inclusion_probability"]
                ),
            }
        )

    run_summary = {
        "config": _config_to_dict(config),
        "streaming_stats_json": str(stats_path),
        "streaming_stats": stats,
        "training_age_prior": training_age_prior,
        "validation_loss_sampling": validation_loss_sampling,
        "data_build_args": {
            "parquet_path": args.parquet_path,
            "theta_columns": _csv_or_none(args.theta_columns),
            "observable_columns": _csv_or_none(args.observable_columns),
            "include_derived_observables": not args.no_derived_observables,
            "dust_column": None if args.dust_column.lower() in {"none", "null"} else args.dust_column,
            "include_detection_global_features": not args.no_detection_global_features,
            "normalize_global_features": not args.no_global_normalization,
            "stream_batch_rows": args.stream_batch_rows,
            "randomized_row_group_sampling": "proportional",
            "resume_from": None if resume_path is None else str(resume_path),
            "resume_mode": None if resume_path is None else "params_only",
            "age_stratified_batches": args.age_stratified_batches,
            "stratified_young_fraction": stratified_young_fraction,
            "resample_young_fraction": args.resample_young_fraction,
            "resample_source_young_fraction": source_young_fraction,
            "resample_young_inclusion_probability": training_age_prior.get(
                "young_inclusion_probability"
            ),
            "resample_old_inclusion_probability": training_age_prior.get(
                "old_inclusion_probability"
            ),
            "resample_logage_bin_boundaries": training_age_prior.get(
                "logage_bin_boundaries"
            ),
            "resample_logage_source_fractions": training_age_prior.get(
                "source_bin_fractions"
            ),
            "resample_logage_target_fractions": training_age_prior.get(
                "model_bin_fractions"
            ),
            "resample_logage_bin_inclusion_probabilities": training_age_prior.get(
                "bin_inclusion_probabilities"
            ),
            "resample_expected_retained_fraction": expected_retained_fraction,
            "min_young_per_batch": args.min_young_per_batch,
            "max_stratification_buffer_batches": args.max_stratification_buffer_batches,
            "validation_rows": args.validation_rows,
            "validation_scan_rows": args.validation_scan_rows,
            "init_rows": args.init_rows,
            "init_scan_rows": args.init_scan_rows,
            "seed": args.seed,
            "normalize_values": True,
            "streaming_full_parquet": True,
        },
        "data_metadata": init_bundle.metadata,
        "validation_metadata": validation_bundle.metadata,
        "value_normalization": {
            "means": stats["value_means"],
            "stds": stats["value_stds"],
        },
        "checkpoint_dir": str(checkpoint_dir),
        "batch_size": args.batch_size,
        "global_batch_size": global_batch_size,
        "learning_rate": args.learning_rate,
        "steps_per_epoch": steps_per_epoch,
        "param_count": experiment.param_count,
    }
    setup_path = checkpoint_dir / "astro_training_setup.json"
    setup_path.write_text(json.dumps(run_summary, indent=2), encoding="utf-8")
    print(f"Run setup written to: {setup_path}")
    print(f"Validation rows: {len(validation_rows)}")
    print(
        "Validation loss view: "
        f"rows={validation_loss_sampling['rows']} "
        f"young_fraction={validation_loss_sampling['young_fraction']:.6f}"
    )
    print(f"Estimated retained training rows per epoch: {estimated_training_rows}")
    print(f"Estimated streaming steps per epoch: {estimated_steps}")
    print(f"Using steps per epoch: {steps_per_epoch}")
    print(
        "Streaming age stratification: "
        f"enabled={args.age_stratified_batches} "
        f"mode={'logage_bins' if multibin_age_resampling is not None else 'young_old'} "
        f"young_fraction={stratified_young_fraction:.6f} "
        f"expected_young_per_global_batch={global_batch_size * stratified_young_fraction:.2f} "
        f"min_young_per_batch={args.min_young_per_batch} "
        f"max_buffer_batches={args.max_stratification_buffer_batches}"
    )
    print(
        "Streaming age resampling: "
        f"enabled={age_resampling_enabled} "
        f"kind={training_age_prior['kind']} "
        f"source_young_fraction={source_young_fraction:.6f} "
        f"model_young_fraction={effective_training_young_fraction:.6f} "
        f"expected_rows_kept={expected_retained_fraction:.6f}"
    )
    if multibin_age_resampling is not None:
        print(
            "Streaming logAge bins: "
            f"boundaries={training_age_prior['logage_bin_boundaries']} "
            f"source={training_age_prior['source_bin_fractions']} "
            f"model={training_age_prior['model_bin_fractions']} "
            f"keep={training_age_prior['bin_inclusion_probabilities']}"
        )
    else:
        print(
            "Streaming young/old inclusion: "
            f"young_keep={training_age_prior['young_inclusion_probability']:.6f} "
            f"old_keep={training_age_prior['old_inclusion_probability']:.6f}"
        )

    def batch_iterator_factory(*, epoch: int, global_batch_size: int):
        return iter_normalized_astro_training_batches(
            args.parquet_path,
            value_means=stats["value_means"],
            value_stds=stats["value_stds"],
            uncertainty_stats=stats["uncertainty_stats"],
            global_feature_stats=stats["global_feature_stats"],
            global_batch_size=global_batch_size,
            theta_columns=_csv_or_none(args.theta_columns),
            observable_columns=_csv_or_none(args.observable_columns),
            batch_rows=args.stream_batch_rows,
            seed=args.seed + epoch,
            shuffle_row_groups=True,
            shuffle_rows=True,
            include_derived_observables=not args.no_derived_observables,
            dust_column=None if args.dust_column.lower() in {"none", "null"} else args.dust_column,
            include_detection_global_features=not args.no_detection_global_features,
            exclude_global_row_indices=validation_rows,
            stratify_logage_batches=args.age_stratified_batches,
            stratified_young_fraction=stratified_young_fraction,
            resample_young_fraction=args.resample_young_fraction,
            source_young_fraction=source_young_fraction,
            resample_logage_bin_boundaries=training_age_prior.get(
                "logage_bin_boundaries"
            ),
            resample_logage_source_fractions=training_age_prior.get(
                "source_bin_fractions"
            ),
            resample_logage_target_fractions=training_age_prior.get(
                "model_bin_fractions"
            ),
            min_young_per_batch=args.min_young_per_batch,
            max_stratification_buffer_batches=args.max_stratification_buffer_batches,
            young_logage_max=args.young_logage_max,
        )

    target_epochs = args.epochs if args.epochs is not None else config.training.epochs
    experiment.model.fit_streaming(
        epochs=target_epochs,
        batch_iterator_factory=batch_iterator_factory,
        steps_per_epoch=steps_per_epoch,
        log_every_steps=args.log_every_steps,
    )


if __name__ == "__main__":
    main()
