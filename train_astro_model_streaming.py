from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import jax
import jax.random as jrandom

from train_interface.astro_data import (
    DEFAULT_YOUNG_LOGAGE_MAX,
    build_astro_data_bundle,
    compute_astro_streaming_stats,
    iter_normalized_astro_training_batches,
)
from train_interface.experiment import ExperimentConfig, SimformerExperiment


DEFAULT_PARQUET_PATH = (
    "/Users/ratzenboe/Documents/work/data_local/mock_galaxy/processed/"
    "filledNANs_emulator_gaiafull/"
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
    if parsed < 0.0:
        raise argparse.ArgumentTypeError("Value must be non-negative, or 'none'.")
    return parsed


def _csv_or_none(value: str | None) -> list[str] | None:
    if value is None or value.strip() == "":
        return None
    return [part.strip() for part in value.split(",") if part.strip()]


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
    if stats_path.exists() and not args.recompute_stats:
        return json.loads(stats_path.read_text(encoding="utf-8"))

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
    if args.stats_only:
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

    experiment.model.validation_data = validation_bundle.training_data
    experiment.model.validation_node_features = validation_bundle.node_features
    experiment.model.validation_global_features = validation_bundle.global_features
    experiment.model.validation_steps = int(args.validation_steps)
    if args.validation_batch_size:
        experiment.model.validation_batch_size = int(args.validation_batch_size)

    global_batch_size = int(args.batch_size) * int(jax.local_device_count())
    estimated_steps = math.ceil(
        max(1, int(stats["rows"]) - len(validation_rows))
        / max(1, global_batch_size)
    )
    steps_per_epoch = args.steps_per_epoch if args.steps_per_epoch is not None else estimated_steps
    stratified_young_fraction = (
        float(stats["young_fraction"])
        if args.stratified_young_fraction is None
        else float(args.stratified_young_fraction)
    )

    run_summary = {
        "config": _config_to_dict(config),
        "streaming_stats_json": str(stats_path),
        "streaming_stats": stats,
        "data_build_args": {
            "parquet_path": args.parquet_path,
            "theta_columns": _csv_or_none(args.theta_columns),
            "observable_columns": _csv_or_none(args.observable_columns),
            "include_derived_observables": not args.no_derived_observables,
            "dust_column": None if args.dust_column.lower() in {"none", "null"} else args.dust_column,
            "include_detection_global_features": not args.no_detection_global_features,
            "normalize_global_features": not args.no_global_normalization,
            "stream_batch_rows": args.stream_batch_rows,
            "resume_from": None if resume_path is None else str(resume_path),
            "resume_mode": None if resume_path is None else "params_only",
            "age_stratified_batches": args.age_stratified_batches,
            "stratified_young_fraction": stratified_young_fraction,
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
    print(f"Estimated streaming steps per epoch: {estimated_steps}")
    print(f"Using steps per epoch: {steps_per_epoch}")
    print(
        "Streaming age stratification: "
        f"enabled={args.age_stratified_batches} "
        f"young_fraction={stratified_young_fraction:.6f} "
        f"expected_young_per_global_batch={global_batch_size * stratified_young_fraction:.2f} "
        f"min_young_per_batch={args.min_young_per_batch} "
        f"max_buffer_batches={args.max_stratification_buffer_batches}"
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
