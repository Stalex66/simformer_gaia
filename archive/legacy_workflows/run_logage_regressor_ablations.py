from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


TRAINER_PATH = Path(__file__).with_name("train_logage_regressor.py")


ABLATIONS = {
    "medium_repeat": ["--value-embedding", "repeat"],
    "medium_linear_value": ["--value-embedding", "linear"],
    "medium_mlp_value": ["--value-embedding", "mlp"],
    "small_repeat": [
        "--value-embedding",
        "repeat",
        "--dim-value",
        "20",
        "--dim-id",
        "20",
        "--dim-condition",
        "10",
        "--num-heads",
        "2",
        "--num-layers",
        "3",
        "--attn-size",
        "30",
        "--widening-factor",
        "3",
    ],
    "deeper_mlp_value": [
        "--value-embedding",
        "mlp",
        "--num-layers",
        "6",
    ],
    "wider_mlp_value": [
        "--value-embedding",
        "mlp",
        "--dim-value",
        "64",
        "--dim-id",
        "48",
        "--dim-condition",
        "24",
        "--attn-size",
        "96",
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run logAge regressor architecture ablations.")
    parser.add_argument("--output-root", default="logage_regressor_ablations_quick")
    parser.add_argument("--max-rows", type=int, default=20_000)
    parser.add_argument("--scan-rows", type=int, default=1_000_000)
    parser.add_argument("--test-rows", type=int, default=4096)
    parser.add_argument("--test-scan-rows", type=int, default=300_000)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--target-young-fraction", type=float, default=0.5)
    parser.add_argument(
        "--names",
        default="medium_repeat,medium_linear_value,medium_mlp_value,small_repeat,deeper_mlp_value,wider_mlp_value",
        help="Comma-separated ablation names.",
    )
    return parser.parse_args()


def load_summary(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    names = [name.strip() for name in args.names.split(",") if name.strip()]
    unknown = [name for name in names if name not in ABLATIONS]
    if unknown:
        raise ValueError(f"Unknown ablation names: {unknown}. Available: {sorted(ABLATIONS)}")

    python = sys.executable
    results = []
    for name in names:
        output_dir = output_root / name
        command = [
            python,
            str(TRAINER_PATH),
            "--output-dir",
            str(output_dir),
            "--max-rows",
            str(args.max_rows),
            "--scan-rows",
            str(args.scan_rows),
            "--target-young-fraction",
            str(args.target_young_fraction),
            "--test-rows",
            str(args.test_rows),
            "--test-scan-rows",
            str(args.test_scan_rows),
            "--epochs",
            str(args.epochs),
            "--batch-size",
            str(args.batch_size),
            "--patience",
            str(args.patience),
            *ABLATIONS[name],
        ]
        print(f"\n=== Running {name} ===", flush=True)
        print(" ".join(command), flush=True)
        subprocess.run(command, check=True)
        summary = load_summary(output_dir / "logage_regression_summary.json")
        test_metrics = summary["metrics"]["test"]
        results.append(
            {
                "name": name,
                "param_count": summary["param_count"],
                "best_val_loss": summary["best_val_loss"],
                "all_rmse": test_metrics["all"]["rmse"],
                "all_mae": test_metrics["all"]["mae"],
                "all_corr": test_metrics["all"]["corr"],
                "young_rmse": test_metrics["young"]["rmse"],
                "young_mae": test_metrics["young"]["mae"],
                "young_bias": test_metrics["young"]["bias"],
                "young_corr": test_metrics["young"]["corr"],
                "old_rmse": test_metrics["old"]["rmse"],
                "summary_path": str(output_dir / "logage_regression_summary.json"),
                "plot_path": summary["plots"]["test_logage_prediction"],
                "config": summary["config"],
            }
        )

    result_path = output_root / "ablation_results.json"
    result_path.write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")
    print(f"\nSaved ablation summary to {result_path}", flush=True)
    print("name,param_count,best_val_loss,all_rmse,young_rmse,young_bias,young_corr", flush=True)
    for row in sorted(results, key=lambda item: item["young_rmse"]):
        print(
            f"{row['name']},{row['param_count']},{row['best_val_loss']:.6f},"
            f"{row['all_rmse']:.6f},{row['young_rmse']:.6f},"
            f"{row['young_bias']:.6f},{row['young_corr']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
