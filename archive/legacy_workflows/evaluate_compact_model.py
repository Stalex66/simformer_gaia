from __future__ import annotations

import argparse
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

from train_interface.experiment import ExperimentDataBundle, SimformerExperiment


NODE_LABELS = ["theta_1", "theta_2", "x_1", "x_2", "x_3"]
LATENT_NODE_IDS = np.array([0, 1], dtype=np.int32)
OBSERVABLE_NODE_IDS = np.array([2, 3, 4], dtype=np.int32)
OBSERVABLE_FEATURE_INDEX = 1
POSTERIOR_SAMPLE_COLOR = "crimson"
DEFAULT_CONFIG_PATH = str(Path(__file__).with_name("simformer_config.json"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a compact synthetic Simformer checkpoint on a fresh held-out "
            "test set and save posterior diagnostics."
        )
    )
    parser.add_argument("--config-path", default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--checkpoint", default="model_checkpoint/best_model.pkl")
    parser.add_argument("--output-dir", default="evaluation_outputs")
    parser.add_argument("--master-seed", type=int, default=5)
    parser.add_argument("--test-seed", type=int, default=500)
    parser.add_argument("--train-num-samples", type=int, default=2**16)
    parser.add_argument("--test-num-samples", type=int, default=2048)
    parser.add_argument("--include-metadata", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--inner-train-loop-size", type=int, default=250)
    parser.add_argument("--early-stopping-patience", type=int, default=100)
    parser.add_argument("--sample-time-steps", type=int, default=256)
    parser.add_argument("--joint-samples", type=int, default=512)
    parser.add_argument("--joint-contexts", type=int, default=128)
    parser.add_argument("--corner-cases", type=int, default=6)
    parser.add_argument("--corner-posterior-samples", type=int, default=512)
    parser.add_argument("--corner-subset-probability", type=float, default=0.7)
    parser.add_argument("--posterior-mean-cases", type=int, default=24)
    parser.add_argument("--posterior-mean-samples", type=int, default=128)
    parser.add_argument("--tarp-observations", type=int, default=32)
    parser.add_argument("--tarp-posterior-samples", type=int, default=128)
    parser.add_argument("--tarp-alpha-bins", type=int, default=0)
    parser.add_argument("--tarp-bootstrap", type=int, default=64)
    parser.add_argument("--tarp-norm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eval-seed", type=int, default=700)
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


def scatter_matrix(
    data: np.ndarray,
    labels: list[str],
    *,
    title: str,
    path: Path,
    color: str = "C0",
    alpha: float = 0.35,
    bins: int = 40,
) -> Path:
    data = np.asarray(data, dtype=np.float64)
    num_dims = data.shape[1]
    fig, axes = plt.subplots(num_dims, num_dims, figsize=(2.25 * num_dims, 2.25 * num_dims))
    axes = np.asarray(axes)
    for row in range(num_dims):
        for col in range(num_dims):
            ax = axes[row, col]
            if row == col:
                ax.hist(data[:, col], bins=bins, color=color, alpha=0.75)
            else:
                ax.scatter(data[:, col], data[:, row], s=7, alpha=alpha, color=color, edgecolors="none")
            if row == num_dims - 1:
                ax.set_xlabel(labels[col])
            else:
                ax.set_xticklabels([])
            if col == 0:
                ax.set_ylabel(labels[row])
            else:
                ax.set_yticklabels([])
    fig.suptitle(title, y=1.01)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def get_bundle_metadata(data_bundle: ExperimentDataBundle, case_index: int) -> tuple[np.ndarray | None, np.ndarray | None]:
    node_features = None
    global_features = None
    if data_bundle.node_features is not None:
        node_features = np.asarray(data_bundle.node_features[case_index], dtype=np.float32)
    if data_bundle.global_features is not None:
        global_features = np.asarray(data_bundle.global_features[case_index], dtype=np.float32)
    return node_features, global_features


def get_observed_node_ids(data_bundle: ExperimentDataBundle, case_index: int) -> np.ndarray:
    node_features, _ = get_bundle_metadata(data_bundle, case_index)
    if node_features is None:
        return OBSERVABLE_NODE_IDS.copy()
    observable = node_features[OBSERVABLE_NODE_IDS, OBSERVABLE_FEATURE_INDEX] > 0.5
    return OBSERVABLE_NODE_IDS[observable]


def make_conditioning(
    experiment: SimformerExperiment,
    data_bundle: ExperimentDataBundle,
    case_index: int,
    observed_node_ids: np.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    observed_node_ids = np.asarray(observed_node_ids, dtype=np.int32)
    normalized_values = np.asarray(data_bundle.observed_training_data[case_index, :, 0], dtype=np.float32)
    condition_mask = np.zeros((experiment.nodes_max,), dtype=np.int32)
    condition_value = np.zeros((experiment.nodes_max,), dtype=np.float32)
    condition_mask[observed_node_ids] = 1
    condition_value[observed_node_ids] = normalized_values[observed_node_ids]
    return jnp.asarray(condition_mask), jnp.asarray(condition_value)


def sample_case(
    experiment: SimformerExperiment,
    data_bundle: ExperimentDataBundle,
    *,
    key: jnp.ndarray,
    case_index: int,
    num_samples: int,
    condition_node_ids: np.ndarray | None = None,
) -> np.ndarray:
    node_features, global_features = get_bundle_metadata(data_bundle, case_index)
    if condition_node_ids is None:
        condition_node_ids = np.array([], dtype=np.int32)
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


def random_observed_subset(observed_node_ids: np.ndarray, rng: np.random.Generator, subset_probability: float) -> np.ndarray:
    observed_node_ids = np.asarray(observed_node_ids, dtype=np.int32)
    if observed_node_ids.size == 0:
        return observed_node_ids
    keep = rng.random(observed_node_ids.size) < subset_probability
    if not np.any(keep):
        keep[int(rng.integers(0, observed_node_ids.size))] = True
    return observed_node_ids[keep]


def plot_test_distribution(data_bundle: ExperimentDataBundle, output_dir: Path, max_points: int = 2000) -> Path:
    values = np.asarray(data_bundle.observed_data[:max_points, :, 0])
    return scatter_matrix(
        values,
        NODE_LABELS,
        title="Held-out synthetic observed-state distribution",
        path=output_dir / "heldout_observed_distribution.png",
        color="C0",
    )


def plot_model_joint_samples(
    experiment: SimformerExperiment,
    data_bundle: ExperimentDataBundle,
    output_dir: Path,
    *,
    num_samples: int,
    num_contexts: int,
    seed: int,
) -> tuple[Path, list[int]]:
    total_cases = int(data_bundle.raw_data.shape[0])
    num_contexts = max(1, min(int(num_contexts), total_cases, int(num_samples)))
    rng = np.random.default_rng(seed)
    case_indices = rng.choice(total_cases, size=num_contexts, replace=False)
    counts = np.full(num_contexts, int(num_samples) // num_contexts, dtype=np.int32)
    counts[: int(num_samples) % num_contexts] += 1

    chunks = []
    for offset, (case_index, count) in enumerate(zip(case_indices, counts)):
        if count <= 0:
            continue
        chunk = sample_case(
            experiment,
            data_bundle,
            key=jrandom.PRNGKey(seed + 1_000 + offset),
            case_index=int(case_index),
            num_samples=int(count),
        )
        chunks.append(chunk)

    samples = np.concatenate(chunks, axis=0)
    path = scatter_matrix(
        samples,
        NODE_LABELS,
        title="Model joint samples over held-out metadata contexts",
        path=output_dir / "model_joint_samples.png",
        color="C1",
    )
    return path, case_indices.astype(int).tolist()


def plot_corner_posteriors(
    experiment: SimformerExperiment,
    data_bundle: ExperimentDataBundle,
    output_dir: Path,
    *,
    num_cases: int,
    num_samples: int,
    subset_probability: float,
    seed: int,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    candidate_indices = [
        case_index
        for case_index in range(data_bundle.raw_data.shape[0])
        if get_observed_node_ids(data_bundle, case_index).size > 0
    ]
    if not candidate_indices:
        raise ValueError("No held-out cases with observable x-nodes were found.")

    selected_indices = rng.choice(
        np.asarray(candidate_indices, dtype=np.int32),
        size=min(int(num_cases), len(candidate_indices)),
        replace=False,
    )
    summaries = []
    latent_labels = [NODE_LABELS[index] for index in LATENT_NODE_IDS]

    for offset, case_index in enumerate(selected_indices):
        observable_node_ids = get_observed_node_ids(data_bundle, int(case_index))
        conditioned_node_ids = random_observed_subset(
            observable_node_ids,
            rng,
            subset_probability=subset_probability,
        )
        samples = sample_case(
            experiment,
            data_bundle,
            key=jrandom.PRNGKey(seed + 10_000 + offset),
            case_index=int(case_index),
            num_samples=int(num_samples),
            condition_node_ids=conditioned_node_ids,
        )
        posterior_latents = samples[:, LATENT_NODE_IDS]
        raw_values = np.asarray(data_bundle.raw_data[int(case_index), :, 0])
        observed_values = np.asarray(data_bundle.observed_data[int(case_index), :, 0])
        conditioned_labels = [NODE_LABELS[index] for index in conditioned_node_ids]

        fig = corner.corner(
            posterior_latents,
            labels=latent_labels,
            truths=raw_values[LATENT_NODE_IDS],
            truth_color="black",
            color=POSTERIOR_SAMPLE_COLOR,
            show_titles=True,
            title_quantiles=[0.16, 0.5, 0.84],
            plot_datapoints=True,
            fill_contours=True,
        )
        condition_suffix = "_".join(conditioned_labels) if conditioned_labels else "none"
        path = output_dir / f"corner_case_{int(case_index):05d}_conditioned_{condition_suffix}.png"
        fig.suptitle(
            f"Held-out case {int(case_index)} conditioned on "
            + (", ".join(conditioned_labels) if conditioned_labels else "nothing"),
            y=1.02,
        )
        fig.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        summaries.append(
            {
                "case_index": int(case_index),
                "conditioned_nodes": conditioned_labels,
                "true_latent": raw_values[LATENT_NODE_IDS].round(6).tolist(),
                "posterior_mean": posterior_latents.mean(axis=0).round(6).tolist(),
                "posterior_std": posterior_latents.std(axis=0).round(6).tolist(),
                "observed_values": observed_values.round(6).tolist(),
                "plot": str(path),
            }
        )
    return summaries


def plot_posterior_mean_diagnostic(
    experiment: SimformerExperiment,
    data_bundle: ExperimentDataBundle,
    output_dir: Path,
    *,
    num_cases: int,
    num_samples: int,
    seed: int,
) -> dict[str, Any]:
    candidate_indices = np.asarray(
        [
            case_index
            for case_index in range(data_bundle.raw_data.shape[0])
            if get_observed_node_ids(data_bundle, case_index).size == OBSERVABLE_NODE_IDS.size
        ],
        dtype=np.int32,
    )
    if candidate_indices.size == 0:
        candidate_indices = np.asarray(
            [
                case_index
                for case_index in range(data_bundle.raw_data.shape[0])
                if get_observed_node_ids(data_bundle, case_index).size > 0
            ],
            dtype=np.int32,
        )
    if candidate_indices.size == 0:
        raise ValueError("No held-out cases with observable x-nodes were found.")

    selected_indices = candidate_indices[: min(int(num_cases), candidate_indices.size)]
    posterior_means = []
    true_latents = []
    for offset, case_index in enumerate(selected_indices):
        observed_node_ids = get_observed_node_ids(data_bundle, int(case_index))
        samples = sample_case(
            experiment,
            data_bundle,
            key=jrandom.PRNGKey(seed + 20_000 + offset),
            case_index=int(case_index),
            num_samples=int(num_samples),
            condition_node_ids=observed_node_ids,
        )
        posterior_means.append(samples[:, LATENT_NODE_IDS].mean(axis=0))
        true_latents.append(np.asarray(data_bundle.raw_data[int(case_index), LATENT_NODE_IDS, 0]))

    posterior_means = np.asarray(posterior_means)
    true_latents = np.asarray(true_latents)
    correlations = {
        NODE_LABELS[index]: float(np.corrcoef(true_latents[:, dim], posterior_means[:, dim])[0, 1])
        for dim, index in enumerate(LATENT_NODE_IDS)
        if true_latents.shape[0] > 1
    }

    fig, axes = plt.subplots(1, len(LATENT_NODE_IDS), figsize=(5.0 * len(LATENT_NODE_IDS), 4.4))
    axes = np.atleast_1d(axes)
    for dim, index in enumerate(LATENT_NODE_IDS):
        ax = axes[dim]
        ax.scatter(true_latents[:, dim], posterior_means[:, dim], s=22, color="C2", alpha=0.75)
        lower = min(true_latents[:, dim].min(), posterior_means[:, dim].min())
        upper = max(true_latents[:, dim].max(), posterior_means[:, dim].max())
        ax.plot([lower, upper], [lower, upper], color="black", linestyle="--", linewidth=1.0)
        ax.set_xlabel(f"true {NODE_LABELS[index]}")
        ax.set_ylabel(f"posterior mean {NODE_LABELS[index]}")
        ax.grid(alpha=0.25)
    fig.suptitle("Held-out posterior mean diagnostic")
    fig.tight_layout()
    path = output_dir / "posterior_mean_vs_truth.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    return {
        "case_count": int(selected_indices.size),
        "case_indices": selected_indices.astype(int).tolist(),
        "correlations": correlations,
        "plot": str(path),
    }


def run_tarp_diagnostic(
    experiment: SimformerExperiment,
    data_bundle: ExperimentDataBundle,
    output_dir: Path,
    *,
    num_observations: int,
    num_samples: int,
    alpha_bins: int,
    bootstrap: int,
    norm: bool,
    seed: int,
) -> dict[str, Any]:
    candidate_indices = np.asarray(
        [
            case_index
            for case_index in range(data_bundle.raw_data.shape[0])
            if get_observed_node_ids(data_bundle, case_index).size == OBSERVABLE_NODE_IDS.size
        ],
        dtype=np.int32,
    )
    if candidate_indices.size == 0:
        raise ValueError("TARP needs held-out cases with all observable x-nodes.")
    selected_indices = candidate_indices[: min(int(num_observations), candidate_indices.size)]
    if selected_indices.size < 2:
        raise ValueError("TARP needs at least two held-out posterior cases.")

    posterior_latents = []
    true_latents = []
    for offset, case_index in enumerate(selected_indices):
        observed_node_ids = get_observed_node_ids(data_bundle, int(case_index))
        samples = sample_case(
            experiment,
            data_bundle,
            key=jrandom.PRNGKey(seed + 30_000 + offset),
            case_index=int(case_index),
            num_samples=int(num_samples),
            condition_node_ids=observed_node_ids,
        )
        posterior_latents.append(samples[:, LATENT_NODE_IDS])
        true_latents.append(np.asarray(data_bundle.raw_data[int(case_index), LATENT_NODE_IDS, 0]))

    posterior_latents = np.asarray(posterior_latents)
    true_latents = np.asarray(true_latents)
    samples_for_tarp = np.swapaxes(posterior_latents, 0, 1)
    alpha_bins = int(alpha_bins) if int(alpha_bins) > 0 else max(4, int(selected_indices.size) // 4)

    ecp, alpha = tarp.get_tarp_coverage(
        samples_for_tarp.copy(),
        true_latents.copy(),
        num_alpha_bins=alpha_bins,
        norm=bool(norm),
        bootstrap=False,
        seed=seed,
    )

    ecp_lower = None
    ecp_upper = None
    if int(bootstrap) > 0:
        rng = np.random.default_rng(seed)
        bootstrap_ecps = []
        for _ in range(int(bootstrap)):
            indices = rng.integers(0, samples_for_tarp.shape[1], size=samples_for_tarp.shape[1])
            bootstrap_ecp, bootstrap_alpha = tarp.get_tarp_coverage(
                samples_for_tarp[:, indices, :].copy(),
                true_latents[indices].copy(),
                num_alpha_bins=alpha_bins,
                norm=bool(norm),
                bootstrap=False,
                seed=int(rng.integers(0, 2**31 - 1)),
            )
            bootstrap_ecps.append(np.interp(alpha, bootstrap_alpha, bootstrap_ecp))
        bootstrap_ecps = np.asarray(bootstrap_ecps)
        ecp_lower = np.quantile(bootstrap_ecps, 0.1, axis=0)
        ecp_upper = np.quantile(bootstrap_ecps, 0.9, axis=0)

    fig, ax = plt.subplots(figsize=(6.6, 5.0))
    ax.plot([0.0, 1.0], [0.0, 1.0], color="black", linestyle="--", linewidth=1.5, label="ideal")
    ax.plot(alpha, ecp, color=POSTERIOR_SAMPLE_COLOR, linewidth=2.2, label="tarp")
    if ecp_lower is not None and ecp_upper is not None:
        ax.fill_between(
            alpha,
            ecp_lower,
            ecp_upper,
            color=POSTERIOR_SAMPLE_COLOR,
            alpha=0.22,
            label="10-90% case bootstrap",
        )
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Credibility level")
    ax.set_ylabel("Expected coverage probability")
    ax.set_title("TARP coverage on held-out latent posterior")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    path = output_dir / "tarp_coverage.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    return {
        "case_count": int(selected_indices.size),
        "case_indices": selected_indices.astype(int).tolist(),
        "alpha": alpha.round(6).tolist(),
        "ecp": ecp.round(6).tolist(),
        "ecp_lower_10pct": None if ecp_lower is None else ecp_lower.round(6).tolist(),
        "ecp_upper_90pct": None if ecp_upper is None else ecp_upper.round(6).tolist(),
        "plot": str(path),
    }


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")

    experiment = SimformerExperiment.from_synthetic_example(
        config_path=args.config_path,
        master_key=jrandom.PRNGKey(args.master_seed),
        num_samples=args.train_num_samples,
        include_metadata=args.include_metadata,
        checkpoint_dir=str(checkpoint_path.parent),
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        inner_train_loop_size=args.inner_train_loop_size,
        early_stopping_patience=args.early_stopping_patience,
    )
    experiment.load_best_model(str(checkpoint_path))
    experiment.model.time_steps = int(args.sample_time_steps)

    test_bundle = experiment.make_synthetic_test_data(
        jrandom.PRNGKey(args.test_seed),
        args.test_num_samples,
        include_metadata=args.include_metadata,
    )
    observable_counts = np.asarray(
        [get_observed_node_ids(test_bundle, case_index).size for case_index in range(test_bundle.raw_data.shape[0])]
    )

    plot_paths = {
        "heldout_observed_distribution": str(plot_test_distribution(test_bundle, output_dir)),
    }
    joint_path, joint_context_indices = plot_model_joint_samples(
        experiment,
        test_bundle,
        output_dir,
        num_samples=args.joint_samples,
        num_contexts=args.joint_contexts,
        seed=args.eval_seed,
    )
    plot_paths["model_joint_samples"] = str(joint_path)

    corner_summaries = plot_corner_posteriors(
        experiment,
        test_bundle,
        output_dir,
        num_cases=args.corner_cases,
        num_samples=args.corner_posterior_samples,
        subset_probability=args.corner_subset_probability,
        seed=args.eval_seed + 1,
    )
    posterior_mean_summary = plot_posterior_mean_diagnostic(
        experiment,
        test_bundle,
        output_dir,
        num_cases=args.posterior_mean_cases,
        num_samples=args.posterior_mean_samples,
        seed=args.eval_seed + 2,
    )
    tarp_summary = run_tarp_diagnostic(
        experiment,
        test_bundle,
        output_dir,
        num_observations=args.tarp_observations,
        num_samples=args.tarp_posterior_samples,
        alpha_bins=args.tarp_alpha_bins,
        bootstrap=args.tarp_bootstrap,
        norm=args.tarp_norm,
        seed=args.eval_seed + 3,
    )

    summary = {
        "checkpoint": str(checkpoint_path),
        "output_dir": str(output_dir),
        "config_path": args.config_path,
        "master_seed": args.master_seed,
        "test_seed": args.test_seed,
        "train_num_samples": args.train_num_samples,
        "test_num_samples": args.test_num_samples,
        "include_metadata": args.include_metadata,
        "sample_time_steps": args.sample_time_steps,
        "test_raw_data_shape": tuple(test_bundle.raw_data.shape),
        "test_observed_data_shape": tuple(test_bundle.observed_data.shape),
        "test_observable_count_histogram": {
            int(count): int(total) for count, total in zip(*np.unique(observable_counts, return_counts=True))
        },
        "plots": plot_paths,
        "joint_context_case_indices": joint_context_indices,
        "corners": corner_summaries,
        "posterior_mean": posterior_mean_summary,
        "tarp": tarp_summary,
    }
    summary_path = output_dir / "evaluation_summary.json"
    save_json(summary, summary_path)
    print(f"Saved evaluation outputs to {output_dir}")
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
