from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import jax.random as jrandom

from train_interface.astro_data import DEFAULT_YOUNG_LOGAGE_MAX, build_astro_data_bundle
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
    parser = argparse.ArgumentParser(description="Train Simformer on the mock-galaxy astro parquet.")
    parser.add_argument("--parquet-path", default=DEFAULT_PARQUET_PATH)
    parser.add_argument("--config-path", default="simformer_config_astro_medium.json")
    parser.add_argument("--checkpoint-dir", default="model_checkpoint_astro")
    parser.add_argument("--theta-columns", default=None, help="Comma-separated theta columns. Defaults to adapter theta columns.")
    parser.add_argument(
        "--observable-columns",
        default=None,
        help="Comma-separated base observable columns. Defaults to adapter observables.",
    )
    parser.add_argument("--max-rows", type=_none_or_int, default=100_000)
    parser.add_argument(
        "--scan-rows",
        type=_none_or_int,
        default=2_000_000,
        help="Rows scanned before final subset selection. Increase this if young-source target is not reached.",
    )
    parser.add_argument(
        "--randomize-scan-rows",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Randomly sample rows within parquet row groups before final selection.",
    )
    parser.add_argument("--batch-rows", type=int, default=16_384)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--no-derived-observables", action="store_true")
    parser.add_argument("--dust-column", default="Av_2d_infinity")
    parser.add_argument("--no-detection-global-features", action="store_true")
    parser.add_argument("--no-global-normalization", action="store_true")
    parser.add_argument(
        "--target-young-fraction",
        type=_none_or_float,
        default=None,
        help="Requested fraction of loaded rows with logAge <= young-logage-max. Use 'none' to disable.",
    )
    parser.add_argument("--young-logage-max", type=float, default=DEFAULT_YOUNG_LOGAGE_MAX)
    parser.add_argument(
        "--logage-bin-count",
        type=int,
        default=0,
        help="If >0, sample the loaded training set evenly across this many logAge bins.",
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
    parser.add_argument(
        "--stratified-logage-batches",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Spread logAge <= young-logage-max rows across batches without changing their epoch-level count.",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--inner-train-loop-size", type=int, default=200)
    parser.add_argument("--early-stopping-patience", type=int, default=20)
    parser.add_argument("--wandb-project", default=None)
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--wandb-run-name", default=None)
    parser.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default=None)
    parser.add_argument("--disable-wandb", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.logage_bin_count and args.target_young_fraction is not None:
        raise ValueError("--logage-bin-count and --target-young-fraction are mutually exclusive.")
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    config = ExperimentConfig.from_json(args.config_path)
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
    config.training.stratified_batching = bool(args.stratified_logage_batches)
    config.training.stratified_batch_node_id = -1
    config.training.stratified_batch_threshold = float(args.young_logage_max)

    data_bundle = build_astro_data_bundle(
        args.parquet_path,
        theta_columns=_csv_or_none(args.theta_columns),
        observable_columns=_csv_or_none(args.observable_columns),
        max_rows=args.max_rows,
        scan_rows=args.scan_rows,
        batch_rows=args.batch_rows,
        seed=args.seed,
        randomize_scan_rows=args.randomize_scan_rows,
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
    )

    config.training.posterior_condition_node_ids = list(data_bundle.metadata["observable_node_ids"])
    config.training.posterior_observable_feature_index = int(
        data_bundle.metadata["node_feature_names"].index("observable_flag")
    )

    experiment = SimformerExperiment(
        config,
        data_bundle,
        init_key=jrandom.PRNGKey(args.seed),
        checkpoint_dir=str(checkpoint_dir),
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        inner_train_loop_size=args.inner_train_loop_size,
        early_stopping_patience=args.early_stopping_patience,
    )

    run_summary = {
        "config": _config_to_dict(config),
        "data_metadata": data_bundle.metadata,
        "data_build_args": {
            "parquet_path": args.parquet_path,
            "theta_columns": _csv_or_none(args.theta_columns),
            "observable_columns": _csv_or_none(args.observable_columns),
            "max_rows": args.max_rows,
            "scan_rows": args.scan_rows,
            "batch_rows": args.batch_rows,
            "seed": args.seed,
            "randomize_scan_rows": args.randomize_scan_rows,
            "include_derived_observables": not args.no_derived_observables,
            "dust_column": None if args.dust_column.lower() in {"none", "null"} else args.dust_column,
            "include_detection_global_features": not args.no_detection_global_features,
            "normalize_global_features": not args.no_global_normalization,
            "target_young_fraction": args.target_young_fraction,
            "young_logage_max": args.young_logage_max,
            "logage_bin_count": args.logage_bin_count,
            "logage_bin_strategy": args.logage_bin_strategy,
            "logage_bin_allow_replacement": not args.no_logage_bin_replacement,
            "logage_bin_min": args.logage_bin_min,
            "logage_bin_max": args.logage_bin_max,
            "normalize_values": True,
        },
        "value_normalization": {
            "means": data_bundle.means.tolist(),
            "stds": data_bundle.stds.tolist(),
        },
        "checkpoint_dir": str(checkpoint_dir),
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "inner_train_loop_size": args.inner_train_loop_size,
        "early_stopping_patience": args.early_stopping_patience,
        "param_count": experiment.param_count,
        "stratified_batching": {
            "enabled": experiment.model.stratified_batching,
            "train_count": experiment.model.stratified_batch_count,
            "train_fraction": experiment.model.stratified_batch_fraction,
        },
    }
    summary_path = checkpoint_dir / "astro_training_setup.json"
    summary_path.write_text(json.dumps(run_summary, indent=2), encoding="utf-8")

    sampling_stats = data_bundle.metadata["sampling_stats"]
    print(f"Training data: {tuple(data_bundle.training_data.shape)}")
    print(f"Node features: {None if data_bundle.node_features is None else tuple(data_bundle.node_features.shape)}")
    print(f"Global features: {None if data_bundle.global_features is None else tuple(data_bundle.global_features.shape)}")
    print(f"Sampling strategy: {sampling_stats['strategy']}")
    print(f"Young fraction: {sampling_stats['loaded_young_fraction']:.4f}")
    if args.logage_bin_count:
        print(
            "logAge bins: "
            f"{args.logage_bin_count} {args.logage_bin_strategy} bins, "
            f"replacement_rows={sampling_stats['logage_bin_replacement_rows']}"
        )
    print(
        "Train batch-stratum fraction: "
        f"{experiment.model.stratified_batch_fraction:.4f} "
        f"({experiment.model.stratified_batch_count} rows)"
    )
    print(f"Run setup written to: {summary_path}")

    experiment.fit(epochs=args.epochs)


if __name__ == "__main__":
    main()
