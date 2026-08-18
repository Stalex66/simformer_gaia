from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/simformer_matplotlib_cache")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from train_logage_regressor import _csv_or_none, build_inputs
from train_interface.astro_data import DEFAULT_YOUNG_LOGAGE_MAX, build_astro_data_bundle


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Nearest-neighbor diagnostics for logAge regressor datasets.")
    parser.add_argument("--run-summary", required=True)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-test-eval", type=int, default=2048)
    parser.add_argument("--block-size", type=int, default=128)
    return parser.parse_args()


def _arg(summary_args: dict[str, Any], name: str, default: Any) -> Any:
    return summary_args[name] if name in summary_args else default


def _feature_matrix(inputs: dict[str, np.ndarray]) -> np.ndarray:
    parts = [
        inputs["x"].reshape(inputs["x"].shape[0], -1),
        inputs["condition_mask"].reshape(inputs["condition_mask"].shape[0], -1),
        inputs["node_features"].reshape(inputs["node_features"].shape[0], -1),
    ]
    if inputs["global_features"].shape[1] > 0:
        parts.append(inputs["global_features"])
    return np.concatenate(parts, axis=1).astype(np.float32, copy=False)


def _standardize(train_features: np.ndarray, test_features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = train_features.mean(axis=0)
    std = train_features.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return (train_features - mean) / std, (test_features - mean) / std


def _nearest_distances(train_features: np.ndarray, test_features: np.ndarray, *, block_size: int) -> np.ndarray:
    train_norm = np.sum(train_features**2, axis=1)[None, :]
    distances = []
    for start in range(0, test_features.shape[0], block_size):
        block = test_features[start : start + block_size]
        block_norm = np.sum(block**2, axis=1)[:, None]
        d2 = block_norm + train_norm - 2.0 * block @ train_features.T
        d2 = np.maximum(d2, 0.0)
        distances.append(np.sqrt(np.min(d2, axis=1)))
    return np.concatenate(distances, axis=0)


def _summary(values: np.ndarray) -> dict[str, Any]:
    if values.size == 0:
        return {"count": 0}
    return {
        "count": int(values.size),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p05": float(np.quantile(values, 0.05)),
        "p25": float(np.quantile(values, 0.25)),
        "p75": float(np.quantile(values, 0.75)),
        "p95": float(np.quantile(values, 0.95)),
        "min": float(np.min(values)),
    }


def main() -> None:
    args = parse_args()
    run_summary_path = Path(args.run_summary).expanduser().resolve()
    run_summary = json.loads(run_summary_path.read_text(encoding="utf-8"))
    run_args = run_summary["args"]
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir is not None
        else run_summary_path.parent / "neighbor_diagnostics"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    train_bundle = build_astro_data_bundle(
        _arg(run_args, "parquet_path", None),
        observable_columns=_csv_or_none(_arg(run_args, "observable_columns", None)),
        max_rows=_arg(run_args, "max_rows", 100_000),
        scan_rows=_arg(run_args, "scan_rows", 2_000_000),
        batch_rows=_arg(run_args, "batch_rows", 16_384),
        seed=_arg(run_args, "seed", 17),
        randomize_scan_rows=True,
        include_derived_observables=not _arg(run_args, "no_derived_observables", False),
        dust_column=None if str(_arg(run_args, "dust_column", "Av_2d_infinity")).lower() in {"none", "null"} else _arg(run_args, "dust_column", "Av_2d_infinity"),
        include_detection_global_features=not _arg(run_args, "no_detection_global_features", False),
        normalize_global_features=not _arg(run_args, "no_global_normalization", False),
        target_young_fraction=_arg(run_args, "target_young_fraction", None),
        young_logage_max=_arg(run_args, "young_logage_max", DEFAULT_YOUNG_LOGAGE_MAX),
        logage_bin_count=_arg(run_args, "logage_bin_count", 0),
        logage_bin_strategy=_arg(run_args, "logage_bin_strategy", "quantile"),
        logage_bin_allow_replacement=not _arg(run_args, "no_logage_bin_replacement", False),
        logage_bin_min=_arg(run_args, "logage_bin_min", None),
        logage_bin_max=_arg(run_args, "logage_bin_max", None),
        include_global_row_indices=True,
    )
    train_inputs = build_inputs(
        train_bundle,
        use_filled_undetected_values=_arg(run_args, "use_filled_undetected_values", False),
        token_feature_mode=_arg(run_args, "token_feature_mode", "full"),
        global_feature_mode=_arg(run_args, "global_feature_mode", "full"),
        condition_mask_mode=_arg(run_args, "condition_mask_mode", "observable"),
    )
    train_rows = np.asarray(train_bundle.metadata["global_row_indices"], dtype=np.int64)
    excluded_rows = np.unique(train_rows)

    test_bundle = build_astro_data_bundle(
        _arg(run_args, "parquet_path", None),
        observable_columns=_csv_or_none(_arg(run_args, "observable_columns", None)),
        max_rows=_arg(run_args, "test_rows", 4096),
        scan_rows=_arg(run_args, "test_scan_rows", 300_000),
        batch_rows=_arg(run_args, "batch_rows", 16_384),
        seed=_arg(run_args, "test_seed", 1017),
        randomize_scan_rows=True,
        include_derived_observables=not _arg(run_args, "no_derived_observables", False),
        dust_column=None if str(_arg(run_args, "dust_column", "Av_2d_infinity")).lower() in {"none", "null"} else _arg(run_args, "dust_column", "Av_2d_infinity"),
        include_detection_global_features=not _arg(run_args, "no_detection_global_features", False),
        normalize_global_features=not _arg(run_args, "no_global_normalization", False),
        global_feature_stats=train_bundle.metadata["global_feature_stats"],
        uncertainty_stats=train_bundle.metadata["uncertainty_stats"],
        target_young_fraction=None,
        young_logage_max=_arg(run_args, "young_logage_max", DEFAULT_YOUNG_LOGAGE_MAX),
        exclude_global_row_indices=excluded_rows,
        include_global_row_indices=True,
        means=train_bundle.means,
        stds=train_bundle.stds,
    )
    test_inputs = build_inputs(
        test_bundle,
        use_filled_undetected_values=_arg(run_args, "use_filled_undetected_values", False),
        token_feature_mode=_arg(run_args, "token_feature_mode", "full"),
        global_feature_mode=_arg(run_args, "global_feature_mode", "full"),
        condition_mask_mode=_arg(run_args, "condition_mask_mode", "observable"),
    )

    train_features = _feature_matrix(train_inputs)
    test_features = _feature_matrix(test_inputs)
    target_raw = test_inputs["target_raw"]
    rng = np.random.default_rng(0)
    eval_indices = np.arange(test_features.shape[0])
    if eval_indices.size > args.max_test_eval:
        young_indices = eval_indices[target_raw <= _arg(run_args, "young_logage_max", DEFAULT_YOUNG_LOGAGE_MAX)]
        old_indices = eval_indices[target_raw > _arg(run_args, "young_logage_max", DEFAULT_YOUNG_LOGAGE_MAX)]
        old_take = max(0, args.max_test_eval - young_indices.size)
        if old_indices.size > old_take:
            old_indices = rng.choice(old_indices, size=old_take, replace=False)
        eval_indices = np.sort(np.concatenate([young_indices, old_indices]))

    train_features, test_features_eval = _standardize(train_features, test_features[eval_indices])
    distances = _nearest_distances(train_features, test_features_eval, block_size=args.block_size)
    eval_targets = target_raw[eval_indices]
    young_mask = eval_targets <= _arg(run_args, "young_logage_max", DEFAULT_YOUNG_LOGAGE_MAX)

    unique_train_rows = np.unique(train_rows)
    diagnostics = {
        "run_summary": str(run_summary_path),
        "train_rows": int(train_rows.size),
        "unique_train_rows": int(unique_train_rows.size),
        "duplicate_train_slots": int(train_rows.size - unique_train_rows.size),
        "test_rows_evaluated": int(eval_indices.size),
        "young_test_rows_evaluated": int(young_mask.sum()),
        "nearest_distance": {
            "all": _summary(distances),
            "young": _summary(distances[young_mask]),
            "old": _summary(distances[~young_mask]),
        },
    }
    (output_dir / "neighbor_diagnostics.json").write_text(json.dumps(diagnostics, indent=2, sort_keys=True), encoding="utf-8")
    np.savez_compressed(
        output_dir / "neighbor_distances.npz",
        nearest_distance=distances,
        target_raw=eval_targets,
        is_young=young_mask,
        eval_indices=eval_indices,
    )

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.hist(distances[~young_mask], bins=40, alpha=0.55, density=True, label="old", color="steelblue")
    ax.hist(distances[young_mask], bins=40, alpha=0.65, density=True, label="young", color="crimson")
    ax.set_xlabel("nearest train distance in standardized regressor feature space")
    ax.set_ylabel("density")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "neighbor_distance_hist.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps(diagnostics, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
