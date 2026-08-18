from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


TRAINER_PATH = Path(__file__).with_name("train_logage_regressor.py")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run enriched-pretrain then faithful-finetune logAge regressor.")
    parser.add_argument(
        "--parquet-path",
        default=None,
        help="Optional astro parquet path forwarded to both training stages.",
    )
    parser.add_argument("--output-root", default="logage_two_stage_uniform10min6_to_faithful")
    parser.add_argument("--stage1-max-rows", type=int, default=50_000)
    parser.add_argument("--stage1-scan-rows", type=int, default=2_000_000)
    parser.add_argument("--stage2-max-rows", type=int, default=50_000)
    parser.add_argument("--stage2-scan-rows", type=int, default=2_000_000)
    parser.add_argument("--test-rows", type=int, default=4096)
    parser.add_argument("--test-scan-rows", type=int, default=300_000)
    parser.add_argument("--stage1-epochs", type=int, default=100)
    parser.add_argument("--stage2-epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--stage1-learning-rate", type=float, default=3e-4)
    parser.add_argument("--stage2-learning-rate", type=float, default=3e-5)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def run(command: list[str], *, output_dir: Path, force: bool) -> None:
    summary = output_dir / "logage_regression_summary.json"
    if summary.exists() and not force:
        print(f"Skipping existing run: {output_dir}", flush=True)
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "command.json").write_text(json.dumps(command, indent=2), encoding="utf-8")
    print("Running:", " ".join(command), flush=True)
    completed = subprocess.run(command, check=False)
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)


def main() -> None:
    args = parse_args()
    root = Path(args.output_root).expanduser().resolve()
    stage1 = root / "stage1_uniform10_min6_pretrain"
    stage2 = root / "stage2_faithful_finetune"

    stage1_command = [
        sys.executable,
        "-u",
        str(TRAINER_PATH),
        "--output-dir",
        str(stage1),
        "--max-rows",
        str(args.stage1_max_rows),
        "--scan-rows",
        str(args.stage1_scan_rows),
        "--logage-bin-count",
        "10",
        "--logage-bin-strategy",
        "uniform",
        "--logage-bin-min",
        "6.0",
        "--test-rows",
        str(args.test_rows),
        "--test-scan-rows",
        str(args.test_scan_rows),
        "--epochs",
        str(args.stage1_epochs),
        "--batch-size",
        str(args.batch_size),
        "--learning-rate",
        str(args.stage1_learning_rate),
        "--patience",
        str(args.patience),
        "--value-embedding",
        "repeat",
        "--seed",
        str(args.seed),
    ]
    if args.parquet_path is not None:
        stage1_command.extend(["--parquet-path", args.parquet_path])
    run(stage1_command, output_dir=stage1, force=args.force)

    stage1_summary = stage1 / "logage_regression_summary.json"
    stage1_checkpoint = stage1 / "best_logage_regressor.pkl"
    stage2_command = [
        sys.executable,
        "-u",
        str(TRAINER_PATH),
        "--output-dir",
        str(stage2),
        "--max-rows",
        str(args.stage2_max_rows),
        "--scan-rows",
        str(args.stage2_scan_rows),
        "--test-rows",
        str(args.test_rows),
        "--test-scan-rows",
        str(args.test_scan_rows),
        "--epochs",
        str(args.stage2_epochs),
        "--batch-size",
        str(args.batch_size),
        "--learning-rate",
        str(args.stage2_learning_rate),
        "--patience",
        str(args.patience),
        "--value-embedding",
        "repeat",
        "--seed",
        str(args.seed + 100),
        "--init-checkpoint",
        str(stage1_checkpoint),
        "--stats-source-summary",
        str(stage1_summary),
        "--extra-test-exclude-row-indices",
        str(stage1_summary),
    ]
    if args.parquet_path is not None:
        stage2_command.extend(["--parquet-path", args.parquet_path])
    run(stage2_command, output_dir=stage2, force=args.force)

    summaries = {
        "stage1": json.loads(stage1_summary.read_text(encoding="utf-8")),
        "stage2": json.loads((stage2 / "logage_regression_summary.json").read_text(encoding="utf-8")),
    }
    compact = {}
    for name, summary in summaries.items():
        compact[name] = {
            "best_val_loss": summary["best_val_loss"],
            "train_young_fraction": summary["train_sampling_stats"]["loaded_young_fraction"],
            "replacement_rows": summary["train_sampling_stats"]["logage_bin_replacement_rows"],
            "test_all_rmse": summary["metrics"]["test"]["all"]["rmse"],
            "test_old_rmse": summary["metrics"]["test"]["old"]["rmse"],
            "test_young_rmse": summary["metrics"]["test"]["young"]["rmse"],
            "test_young_bias": summary["metrics"]["test"]["young"]["bias"],
            "test_young_corr": summary["metrics"]["test"]["young"]["corr"],
        }
    (root / "two_stage_summary.json").write_text(json.dumps(compact, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(compact, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
