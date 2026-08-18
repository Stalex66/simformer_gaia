from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


TRAINER_PATH = Path(__file__).with_name("train_logage_regressor.py")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run compact logAge feature ablations.")
    parser.add_argument("--output-root", default="logage_feature_ablations_20k_uniform10_min6")
    parser.add_argument("--max-rows", type=int, default=20_000)
    parser.add_argument("--scan-rows", type=int, default=1_000_000)
    parser.add_argument("--test-rows", type=int, default=4096)
    parser.add_argument("--test-scan-rows", type=int, default=300_000)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--only", default=None, help="Comma-separated variant names to run.")
    return parser.parse_args()


def base_command(args: argparse.Namespace, output_dir: Path, seed: int) -> list[str]:
    return [
        sys.executable,
        "-u",
        str(TRAINER_PATH),
        "--output-dir",
        str(output_dir),
        "--max-rows",
        str(args.max_rows),
        "--scan-rows",
        str(args.scan_rows),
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
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--patience",
        str(args.patience),
        "--value-embedding",
        "repeat",
        "--seed",
        str(seed),
    ]


def summarize_run(path: Path) -> dict[str, Any]:
    summary_path = path / "logage_regression_summary.json"
    if not summary_path.exists():
        return {"status": "missing_summary"}
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return {
        "status": "completed",
        "best_val_loss": summary["best_val_loss"],
        "train_young_fraction": summary["train_sampling_stats"]["loaded_young_fraction"],
        "replacement_rows": summary["train_sampling_stats"]["logage_bin_replacement_rows"],
        "test_all_rmse": summary["metrics"]["test"]["all"]["rmse"],
        "test_old_rmse": summary["metrics"]["test"]["old"]["rmse"],
        "test_young_rmse": summary["metrics"]["test"]["young"]["rmse"],
        "test_young_bias": summary["metrics"]["test"]["young"]["bias"],
        "test_young_corr": summary["metrics"]["test"]["young"]["corr"],
    }


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    variants: list[tuple[str, list[str]]] = [
        ("full", []),
        (
            "values_only",
            ["--token-feature-mode", "values_only", "--global-feature-mode", "none", "--condition-mask-mode", "all"],
        ),
        (
            "values_plus_uncertainty",
            ["--token-feature-mode", "no_observability", "--global-feature-mode", "none", "--condition-mask-mode", "all"],
        ),
        (
            "values_plus_observability",
            ["--token-feature-mode", "no_uncertainty", "--global-feature-mode", "none", "--condition-mask-mode", "observable"],
        ),
        ("no_global", ["--global-feature-mode", "none"]),
        (
            "gaia_parallax_only",
            [
                "--observable-columns",
                "parallax_obs,GAIA_GAIA3.G_mag_obs,GAIA_GAIA3.Gbp_mag_obs,GAIA_GAIA3.Grp_mag_obs",
                "--no-derived-observables",
            ],
        ),
        (
            "optical_no_ir",
            [
                "--observable-columns",
                ",".join(
                    [
                        "parallax_obs",
                        "GAIA_GAIA3.G_mag_obs",
                        "GAIA_GAIA3.Gbp_mag_obs",
                        "GAIA_GAIA3.Grp_mag_obs",
                        "PS1_g_mag_obs",
                        "PS1_r_mag_obs",
                        "PS1_i_mag_obs",
                        "PS1_z_mag_obs",
                        "PS1_y_mag_obs",
                        "CTIO_DECam.g_mag_obs",
                        "CTIO_DECam.r_mag_obs",
                        "CTIO_DECam.i_mag_obs",
                        "CTIO_DECam.z_mag_obs",
                        "CTIO_DECam.Y_mag_obs",
                    ]
                ),
                "--no-derived-observables",
            ],
        ),
        (
            "ir_only",
            [
                "--observable-columns",
                "2MASS_J_mag_obs,2MASS_H_mag_obs,2MASS_Ks_mag_obs,WISE_WISE.W1_mag_obs,WISE_WISE.W2_mag_obs",
                "--no-derived-observables",
            ],
        ),
    ]
    if args.only:
        selected = {name.strip() for name in args.only.split(",") if name.strip()}
        variants = [variant for variant in variants if variant[0] in selected]

    results: dict[str, Any] = {}
    for offset, (name, extra) in enumerate(variants):
        output_dir = output_root / name
        output_dir.mkdir(parents=True, exist_ok=True)
        command = base_command(args, output_dir, args.seed + offset) + extra
        (output_dir / "command.json").write_text(json.dumps(command, indent=2), encoding="utf-8")
        print(f"Running {name}: {' '.join(command)}", flush=True)
        completed = subprocess.run(command, check=False)
        results[name] = summarize_run(output_dir)
        results[name]["returncode"] = int(completed.returncode)
        (output_root / "ablation_results.json").write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")
        if completed.returncode != 0:
            raise SystemExit(completed.returncode)

    print(json.dumps(results, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
