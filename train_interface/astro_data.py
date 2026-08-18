from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from train_interface.experiment import ExperimentDataBundle, build_joint_data_bundle


DEFAULT_ASTRO_THETA_COLUMNS = [
    "feh",
    "m_init",
    "logAge",
    "rad",
    "logL",
    "logT",
    "logg",
    "Av",
]

DEFAULT_ASTRO_OBSERVABLE_COLUMNS = [
    "GAIA_GAIA3.Gbp_mag_obs",
    "GAIA_GAIA3.G_mag_obs",
    "GAIA_GAIA3.Grp_mag_obs",
    "parallax_obs",
    "2MASS_H_mag_obs",
    "2MASS_J_mag_obs",
    "2MASS_Ks_mag_obs",
    "WISE_WISE.W1_mag_obs",
    "WISE_WISE.W2_mag_obs",
    "PS1_g_mag_obs",
    "PS1_i_mag_obs",
    "PS1_r_mag_obs",
    "PS1_y_mag_obs",
    "PS1_z_mag_obs",
    "CTIO_DECam.g_mag_obs",
    "CTIO_DECam.r_mag_obs",
    "CTIO_DECam.i_mag_obs",
    "CTIO_DECam.z_mag_obs",
    "CTIO_DECam.Y_mag_obs",
]

DEFAULT_ASTRO_COLOR_DEFINITIONS = [
    ("gaia_bp_rp", "GAIA_GAIA3.Gbp_mag_obs", "GAIA_GAIA3.Grp_mag_obs"),
    ("decam_g_r", "CTIO_DECam.g_mag_obs", "CTIO_DECam.r_mag_obs"),
    ("decam_r_i", "CTIO_DECam.r_mag_obs", "CTIO_DECam.i_mag_obs"),
    ("decam_i_z", "CTIO_DECam.i_mag_obs", "CTIO_DECam.z_mag_obs"),
    ("ps1_g_r", "PS1_g_mag_obs", "PS1_r_mag_obs"),
    ("ps1_r_i", "PS1_r_mag_obs", "PS1_i_mag_obs"),
    ("ps1_i_z", "PS1_i_mag_obs", "PS1_z_mag_obs"),
    ("ps1_z_y", "PS1_z_mag_obs", "PS1_y_mag_obs"),
    ("tmass_j_h", "2MASS_J_mag_obs", "2MASS_H_mag_obs"),
    ("tmass_h_ks", "2MASS_H_mag_obs", "2MASS_Ks_mag_obs"),
    ("wise_w1_w2", "WISE_WISE.W1_mag_obs", "WISE_WISE.W2_mag_obs"),
]

NODE_FEATURE_NAMES = [
    "is_theta",
    "is_measurement",
    "observable_flag",
    "log_uncertainty_norm",
]

OBS_ERROR_FLOOR = 1e-6
DEFAULT_YOUNG_LOGAGE_MAX = 7.8


@dataclass(frozen=True)
class AstroObservableSpec:
    obs_col: str
    err_col: str | None
    true_col: str | None
    det_mask_bit: int | None
    label: str
    kind: str = "column"
    component_obs_cols: tuple[str, ...] = ()
    component_err_cols: tuple[str, ...] = ()
    component_true_cols: tuple[str | None, ...] = ()
    component_det_mask_bits: tuple[int, ...] = ()


def _require_pyarrow_metadata(pf: pq.ParquetFile, key: bytes) -> dict[str, Any]:
    metadata = pf.metadata.metadata or {}
    if key not in metadata:
        raise KeyError(f"Missing parquet metadata key: {key.decode('utf-8', errors='replace')}")
    return json.loads(metadata[key].decode("utf-8"))


def load_det_mask_bits(parquet_path: str | Path) -> dict[int, str]:
    pf = pq.ParquetFile(parquet_path)
    payload = _require_pyarrow_metadata(pf, b"starpipeline_det_mask_meta")
    return {int(bit): str(name) for bit, name in payload["det_mask_bits"].items()}


def _default_error_column(obs_col: str) -> str:
    if obs_col == "parallax_obs":
        return "parallax_err"
    if obs_col.endswith("_obs"):
        return obs_col[:-4] + "_err"
    raise ValueError(f"Cannot infer an error column for observable column {obs_col!r}.")


def _default_true_column(obs_col: str, available_columns: set[str]) -> str | None:
    if obs_col == "parallax_obs":
        return "parallax_from_rad"
    if obs_col.endswith("_obs"):
        candidate = obs_col[:-4]
        if candidate in available_columns:
            return candidate
    return None


def _label_from_obs_col(obs_col: str) -> str:
    if obs_col == "parallax_obs":
        return "parallax"
    if obs_col.endswith("_obs"):
        return obs_col[:-4]
    return obs_col


def _sanitize_detection_name(obs_col: str) -> str:
    return "det_" + obs_col.replace(".", "_")


def build_observable_specs(
    parquet_path: str | Path,
    observable_columns: list[str] | tuple[str, ...] | None = None,
    *,
    include_derived_observables: bool = True,
) -> list[AstroObservableSpec]:
    pf = pq.ParquetFile(parquet_path)
    available_columns = set(pf.schema_arrow.names)
    det_mask_bits = load_det_mask_bits(parquet_path)
    bit_by_col = {name: bit for bit, name in det_mask_bits.items()}

    if observable_columns is None:
        observable_columns = [
            col
            for col in DEFAULT_ASTRO_OBSERVABLE_COLUMNS
            if col in available_columns and col in bit_by_col and _default_error_column(col) in available_columns
        ]

    specs = []
    for obs_col in observable_columns:
        if obs_col not in available_columns:
            raise KeyError(f"Observable column is missing from parquet: {obs_col}")
        if obs_col not in bit_by_col:
            raise KeyError(f"Observable column is missing from det_mask_u32 metadata: {obs_col}")
        err_col = _default_error_column(obs_col)
        if err_col not in available_columns:
            raise KeyError(f"Error column is missing from parquet for {obs_col}: {err_col}")
        specs.append(
            AstroObservableSpec(
                obs_col=obs_col,
                err_col=err_col,
                true_col=_default_true_column(obs_col, available_columns),
                det_mask_bit=bit_by_col[obs_col],
                label=_label_from_obs_col(obs_col),
            )
        )
    if include_derived_observables:
        if "parallax_obs" in bit_by_col and "parallax_obs" in available_columns and "parallax_err" in available_columns:
            specs.append(
                AstroObservableSpec(
                    obs_col="parallax_snr",
                    err_col=None,
                    true_col=None,
                    det_mask_bit=None,
                    label="parallax_snr",
                    kind="parallax_snr",
                    component_obs_cols=("parallax_obs",),
                    component_err_cols=("parallax_err",),
                    component_true_cols=("parallax_from_rad",),
                    component_det_mask_bits=(bit_by_col["parallax_obs"],),
                )
            )
        for label, first_col, second_col in DEFAULT_ASTRO_COLOR_DEFINITIONS:
            if (
                first_col in available_columns
                and second_col in available_columns
                and first_col in bit_by_col
                and second_col in bit_by_col
                and _default_error_column(first_col) in available_columns
                and _default_error_column(second_col) in available_columns
            ):
                specs.append(
                    AstroObservableSpec(
                        obs_col=label,
                        err_col=None,
                        true_col=None,
                        det_mask_bit=None,
                        label=label,
                        kind="color",
                        component_obs_cols=(first_col, second_col),
                        component_err_cols=(_default_error_column(first_col), _default_error_column(second_col)),
                        component_true_cols=(
                            _default_true_column(first_col, available_columns),
                            _default_true_column(second_col, available_columns),
                        ),
                        component_det_mask_bits=(bit_by_col[first_col], bit_by_col[second_col]),
                    )
                )
    if not specs:
        raise ValueError("No observable columns were selected.")
    return specs


def _batch_column(batch: Any, name: str, dtype=np.float32) -> np.ndarray:
    index = batch.schema.get_field_index(name)
    if index < 0:
        raise KeyError(f"Column is missing from record batch: {name}")
    return batch.column(index).to_numpy(zero_copy_only=False).astype(dtype, copy=False)


def _stack_columns(batch: Any, columns: list[str] | tuple[str, ...], dtype=np.float32) -> np.ndarray:
    return np.stack([_batch_column(batch, col, dtype=dtype) for col in columns], axis=1)


def _true_column_values(batch: Any, true_col: str | None, fallback_obs_col: str | None = None) -> np.ndarray:
    if true_col == "parallax_from_rad":
        rad = _batch_column(batch, "rad", dtype=np.float32)
        true_value = np.full(rad.shape, np.nan, dtype=np.float32)
        good = np.isfinite(rad) & (rad > 0.0)
        true_value[good] = 1000.0 / rad[good]
        return true_value
    if true_col is None:
        if fallback_obs_col is None:
            raise ValueError("fallback_obs_col is required when true_col is None.")
        return _batch_column(batch, fallback_obs_col, dtype=np.float32)
    return _batch_column(batch, true_col, dtype=np.float32)


def _compute_observed_observables(batch: Any, specs: list[AstroObservableSpec]) -> np.ndarray:
    values = []
    for spec in specs:
        if spec.kind == "column":
            value = _batch_column(batch, spec.obs_col, dtype=np.float32)
        elif spec.kind == "color":
            first = _batch_column(batch, spec.component_obs_cols[0], dtype=np.float32)
            second = _batch_column(batch, spec.component_obs_cols[1], dtype=np.float32)
            value = first - second
        elif spec.kind == "parallax_snr":
            parallax = _batch_column(batch, "parallax_obs", dtype=np.float32)
            parallax_err = np.maximum(_batch_column(batch, "parallax_err", dtype=np.float32), OBS_ERROR_FLOOR)
            value = parallax / parallax_err
        else:
            raise ValueError(f"Unknown observable spec kind: {spec.kind}")
        values.append(value.astype(np.float32, copy=False))
    return np.stack(values, axis=1)


def _compute_observable_errors(batch: Any, specs: list[AstroObservableSpec]) -> np.ndarray:
    values = []
    for spec in specs:
        if spec.kind == "column":
            if spec.err_col is None:
                raise ValueError(f"Column observable {spec.obs_col} has no err_col.")
            err = _batch_column(batch, spec.err_col, dtype=np.float32)
        elif spec.kind == "color":
            first = _batch_column(batch, spec.component_err_cols[0], dtype=np.float32)
            second = _batch_column(batch, spec.component_err_cols[1], dtype=np.float32)
            err = np.sqrt(first**2 + second**2)
        elif spec.kind == "parallax_snr":
            # If parallax_obs = parallax_true + N(0, parallax_err), then
            # parallax_obs / parallax_err has unit observational noise.
            err = np.ones_like(_batch_column(batch, "parallax_err", dtype=np.float32), dtype=np.float32)
        else:
            raise ValueError(f"Unknown observable spec kind: {spec.kind}")
        values.append(err.astype(np.float32, copy=False))
    return np.stack(values, axis=1)


def _compute_true_observables(batch: Any, specs: list[AstroObservableSpec]) -> np.ndarray:
    values = []
    for spec in specs:
        if spec.kind == "column":
            true_value = _true_column_values(batch, spec.true_col, fallback_obs_col=spec.obs_col)
        elif spec.kind == "color":
            first = _true_column_values(batch, spec.component_true_cols[0], fallback_obs_col=spec.component_obs_cols[0])
            second = _true_column_values(batch, spec.component_true_cols[1], fallback_obs_col=spec.component_obs_cols[1])
            true_value = first - second
        elif spec.kind == "parallax_snr":
            true_parallax = _true_column_values(batch, "parallax_from_rad")
            parallax_err = np.maximum(_batch_column(batch, "parallax_err", dtype=np.float32), OBS_ERROR_FLOOR)
            true_value = true_parallax / parallax_err
        else:
            raise ValueError(f"Unknown observable spec kind: {spec.kind}")
        values.append(true_value.astype(np.float32, copy=False))
    return np.stack(values, axis=1)


def _decode_bit_flags(det_mask: np.ndarray, bits: list[int] | tuple[int, ...]) -> np.ndarray:
    return np.stack(
        [
            ((det_mask.astype(np.uint32) >> np.uint32(bit)) & np.uint32(1)).astype(np.float32)
            for bit in bits
        ],
        axis=1,
    )


def _decode_observable_flags(det_mask: np.ndarray, specs: list[AstroObservableSpec]) -> np.ndarray:
    flags = []
    for spec in specs:
        if spec.kind == "column":
            if spec.det_mask_bit is None:
                raise ValueError(f"Column observable {spec.obs_col} has no det_mask_bit.")
            flag = _decode_bit_flags(det_mask, [spec.det_mask_bit])[:, 0]
        else:
            component_flags = _decode_bit_flags(det_mask, spec.component_det_mask_bits)
            flag = component_flags.min(axis=1)
        flags.append(flag.astype(np.float32, copy=False))
    return np.stack(flags, axis=1)


def _base_detection_flags(det_mask: np.ndarray, det_mask_bits: dict[int, str]) -> tuple[np.ndarray, list[str], dict[str, int]]:
    base_bits = sorted(
        bit
        for bit, col in det_mask_bits.items()
        if col in DEFAULT_ASTRO_OBSERVABLE_COLUMNS
    )
    base_names = [det_mask_bits[bit] for bit in base_bits]
    base_flags = _decode_bit_flags(det_mask, base_bits)
    bit_index_by_col = {name: idx for idx, name in enumerate(base_names)}
    feature_names = [_sanitize_detection_name(name) for name in base_names]
    return base_flags, feature_names, bit_index_by_col


def _compute_global_features(
    batch: Any,
    observable_flags: np.ndarray,
    *,
    det_mask_bits: dict[int, str],
    dust_column: str | None,
    include_detection_global_features: bool,
    include_sky_features: bool,
    include_source_features: bool,
) -> tuple[np.ndarray, list[str]]:
    features = [
        observable_flags.mean(axis=1),
        (observable_flags.sum(axis=1) == observable_flags.shape[1]).astype(np.float32),
    ]
    names = ["observable_fraction", "all_observable_flag"]

    if dust_column is not None:
        features.append(_batch_column(batch, dust_column, dtype=np.float32))
        names.append(dust_column)

    if include_detection_global_features:
        det_mask = _batch_column(batch, "det_mask_u32", dtype=np.uint32)
        base_flags, base_names, col_index = _base_detection_flags(det_mask, det_mask_bits)
        features.extend([base_flags[:, idx] for idx in range(base_flags.shape[1])])
        names.extend(base_names)

        def group_count(columns: list[str]) -> np.ndarray:
            indices = [col_index[col] for col in columns if col in col_index]
            if not indices:
                return np.zeros(base_flags.shape[0], dtype=np.float32)
            return base_flags[:, indices].sum(axis=1)

        gaia_cols = [
            "GAIA_GAIA3.G_mag_obs",
            "GAIA_GAIA3.Gbp_mag_obs",
            "GAIA_GAIA3.Grp_mag_obs",
        ]
        decam_cols = [
            "CTIO_DECam.g_mag_obs",
            "CTIO_DECam.r_mag_obs",
            "CTIO_DECam.i_mag_obs",
            "CTIO_DECam.z_mag_obs",
            "CTIO_DECam.Y_mag_obs",
        ]
        ps1_cols = [
            "PS1_g_mag_obs",
            "PS1_r_mag_obs",
            "PS1_i_mag_obs",
            "PS1_z_mag_obs",
            "PS1_y_mag_obs",
        ]
        tmass_cols = ["2MASS_J_mag_obs", "2MASS_H_mag_obs", "2MASS_Ks_mag_obs"]
        wise_cols = ["WISE_WISE.W1_mag_obs", "WISE_WISE.W2_mag_obs"]
        optical_cols = gaia_cols + decam_cols + ps1_cols
        ir_cols = tmass_cols + wise_cols

        group_values = {
            "det_n_total": base_flags.sum(axis=1),
            "det_n_gaia": group_count(gaia_cols),
            "det_n_optical": group_count(optical_cols),
            "det_n_ir": group_count(ir_cols),
            "det_has_parallax": group_count(["parallax_obs"]) > 0,
            "det_has_gaia_any": group_count(gaia_cols) > 0,
            "det_has_ps1_any": group_count(ps1_cols) > 0,
            "det_has_decam_any": group_count(decam_cols) > 0,
            "det_has_2mass_any": group_count(tmass_cols) > 0,
            "det_has_wise_any": group_count(wise_cols) > 0,
        }
        for name, value in group_values.items():
            features.append(np.asarray(value, dtype=np.float32))
            names.append(name)

    if include_sky_features:
        glon = np.deg2rad(_batch_column(batch, "glon", dtype=np.float32))
        glat = np.deg2rad(_batch_column(batch, "glat", dtype=np.float32))
        cos_lat = np.cos(glat)
        features.extend([cos_lat * np.cos(glon), cos_lat * np.sin(glon), np.sin(glat)])
        names.extend(["sky_ux", "sky_uy", "sky_uz"])

    if include_source_features:
        source_is_cluster = _batch_column(batch, "source_is_cluster", dtype=np.float32)
        source_field_id = _batch_column(batch, "source_field_id", dtype=np.float32)
        max_field = max(1.0, float(np.nanmax(source_field_id))) if source_field_id.size else 1.0
        features.extend([source_is_cluster, source_field_id / max_field])
        names.extend(["source_is_cluster", "source_field_id_norm"])

    return np.stack(features, axis=1).astype(np.float32), names


def _finite_row_mask(
    theta_values: np.ndarray,
    true_observables: np.ndarray,
    observed_values: np.ndarray,
    errors: np.ndarray,
    global_features: np.ndarray,
) -> np.ndarray:
    mask = np.isfinite(theta_values).all(axis=1)
    mask &= np.isfinite(true_observables).all(axis=1)
    mask &= np.isfinite(observed_values).all(axis=1)
    mask &= np.isfinite(errors).all(axis=1)
    mask &= (errors > 0.0).all(axis=1)
    mask &= np.isfinite(global_features).all(axis=1)
    return mask


def _build_node_features(
    *,
    num_rows: int,
    num_theta: int,
    observable_flags: np.ndarray,
    errors: np.ndarray,
    uncertainty_stats: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    num_observables = observable_flags.shape[1]
    num_nodes = num_theta + num_observables
    node_features = np.zeros((num_rows, num_nodes, len(NODE_FEATURE_NAMES)), dtype=np.float32)

    theta_slice = slice(0, num_theta)
    obs_slice = slice(num_theta, num_nodes)
    node_features[:, theta_slice, 0] = 1.0
    node_features[:, theta_slice, 2] = 1.0
    node_features[:, obs_slice, 1] = 1.0
    node_features[:, obs_slice, 2] = observable_flags

    safe_errors = np.maximum(errors.astype(np.float32), OBS_ERROR_FLOOR)
    log_errors = np.log(safe_errors)
    if uncertainty_stats is None:
        log_error_mean = log_errors.mean(axis=0)
        log_error_std = log_errors.std(axis=0)
        log_error_std = np.where(log_error_std < 1e-6, 1.0, log_error_std)
        stats = {
            "log_error_mean": log_error_mean.astype(float).tolist(),
            "log_error_std": log_error_std.astype(float).tolist(),
            "error_floor": OBS_ERROR_FLOOR,
        }
    else:
        log_error_mean = np.asarray(uncertainty_stats["log_error_mean"], dtype=np.float32)
        log_error_std = np.asarray(uncertainty_stats["log_error_std"], dtype=np.float32)
        if log_error_mean.shape[0] != errors.shape[1] or log_error_std.shape[0] != errors.shape[1]:
            raise ValueError(
                "uncertainty_stats length must match the number of observable nodes."
            )
        log_error_std = np.where(log_error_std < 1e-6, 1.0, log_error_std)
        stats = dict(uncertainty_stats)
        stats["reused"] = True
    node_features[:, obs_slice, 3] = (log_errors - log_error_mean) / log_error_std
    return node_features, stats


def _required_columns(
    theta_columns: list[str],
    specs: list[AstroObservableSpec],
    *,
    dust_column: str | None,
    include_detection_global_features: bool,
    include_sky_features: bool,
    include_source_features: bool,
) -> list[str]:
    columns = set(theta_columns)
    columns.add("det_mask_u32")
    for spec in specs:
        if spec.kind == "column":
            columns.add(spec.obs_col)
            if spec.err_col is not None:
                columns.add(spec.err_col)
            if spec.true_col == "parallax_from_rad":
                columns.add("rad")
            elif spec.true_col is not None:
                columns.add(spec.true_col)
        else:
            columns.update(spec.component_obs_cols)
            columns.update(spec.component_err_cols)
            for true_col in spec.component_true_cols:
                if true_col == "parallax_from_rad":
                    columns.add("rad")
                elif true_col is not None:
                    columns.add(true_col)
    if dust_column is not None:
        columns.add(dust_column)
    if include_detection_global_features:
        columns.add("det_mask_u32")
    if include_sky_features:
        columns.update({"glon", "glat"})
    if include_source_features:
        columns.update({"source_is_cluster", "source_field_id"})
    return sorted(columns)


def _iter_limited_batches(
    pf: pq.ParquetFile,
    *,
    columns: list[str],
    max_rows: int | None,
    batch_rows: int,
    seed: int,
    randomize_rows: bool,
    randomized_row_group_sampling: str = "equal",
) -> Any:
    row_group_offsets = np.cumsum(
        [0] + [pf.metadata.row_group(row_group).num_rows for row_group in range(pf.num_row_groups)],
        dtype=np.int64,
    )

    def yield_table_batches(table: pa.Table, global_indices: np.ndarray):
        start = 0
        for batch in table.to_batches(max_chunksize=batch_rows):
            stop = start + batch.num_rows
            yield batch, global_indices[start:stop]
            start = stop

    if max_rows is None:
        for row_group in range(pf.num_row_groups):
            table = pf.read_row_group(row_group, columns=columns)
            global_indices = row_group_offsets[row_group] + np.arange(table.num_rows, dtype=np.int64)
            yield from yield_table_batches(table, global_indices)
        return

    if max_rows <= 0:
        raise ValueError(f"max_rows must be positive or None, got {max_rows}")
    if randomized_row_group_sampling not in {"equal", "proportional"}:
        raise ValueError(
            "randomized_row_group_sampling must be 'equal' or 'proportional'."
        )

    # Spread small debug/training subsets across row groups instead of taking only
    # the first rows of the combined parquet, which can be source-ordered.
    if randomize_rows:
        rng = np.random.default_rng(seed)
        row_group_sizes = np.asarray(
            [pf.metadata.row_group(row_group).num_rows for row_group in range(pf.num_row_groups)],
            dtype=np.int64,
        )
        if randomized_row_group_sampling == "proportional":
            requested_rows = min(int(max_rows), int(row_group_sizes.sum()))
            exact_counts = requested_rows * row_group_sizes / row_group_sizes.sum()
            take_counts = np.floor(exact_counts).astype(np.int64)
            remaining = int(requested_rows - take_counts.sum())
            if remaining:
                order = np.argsort(-(exact_counts - take_counts), kind="stable")
                take_counts[order[:remaining]] += 1
        else:
            per_group_target = max(
                1,
                int(math.ceil(max_rows / max(1, pf.num_row_groups) * 1.25)),
            )
            take_counts = np.minimum(row_group_sizes, per_group_target)
        for row_group, take_count in enumerate(take_counts):
            row_group_rows = int(row_group_sizes[row_group])
            take_count = int(take_count)
            if take_count <= 0:
                continue
            indices = np.sort(rng.choice(row_group_rows, size=take_count, replace=False))
            table = pf.read_row_group(row_group, columns=columns)
            sampled = table.take(pa.array(indices))
            global_indices = row_group_offsets[row_group] + indices.astype(np.int64, copy=False)
            yield from yield_table_batches(sampled, global_indices)
        return

    for row_group in range(pf.num_row_groups):
        row_group_rows = pf.metadata.row_group(row_group).num_rows
        per_group_target = max(1, int(math.ceil(max_rows / max(1, pf.num_row_groups) * 1.25)))
        take_count = min(per_group_target, row_group_rows)
        if take_count <= 0:
            continue
        table = pf.read_row_group(row_group, columns=columns).slice(0, take_count)
        global_indices = row_group_offsets[row_group] + np.arange(take_count, dtype=np.int64)
        yield from yield_table_batches(table, global_indices)


def _normalize_global_features(
    global_features: np.ndarray,
    feature_names: list[str],
    *,
    dust_column: str | None,
    enabled: bool,
    stats: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    normalized = global_features.astype(np.float32, copy=True)
    if stats is not None:
        if not bool(stats.get("enabled", True)):
            return normalized, dict(stats)
        mean_by_name = dict(stats.get("mean", {}))
        std_by_name = dict(stats.get("std", {}))
        normalized_names = list(stats.get("normalized_feature_names", mean_by_name.keys()))
        for name in normalized_names:
            if name not in feature_names:
                continue
            idx = feature_names.index(name)
            std = float(std_by_name.get(name, 1.0))
            if abs(std) < 1e-6:
                std = 1.0
            normalized[:, idx] = (normalized[:, idx] - float(mean_by_name.get(name, 0.0))) / std
        reused = dict(stats)
        reused["reused"] = True
        return normalized, reused

    stats: dict[str, Any] = {
        "enabled": bool(enabled),
        "normalized_feature_names": [],
        "mean": {},
        "std": {},
    }
    if not enabled or not feature_names:
        return normalized, stats

    normalize_names = set(name for name in feature_names if name.startswith("det_n_"))
    if dust_column is not None:
        normalize_names.add(dust_column)
    normalize_indices = [idx for idx, name in enumerate(feature_names) if name in normalize_names]
    if not normalize_indices:
        return normalized, stats

    values = normalized[:, normalize_indices]
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    normalized[:, normalize_indices] = (values - mean) / std

    normalized_names = [feature_names[idx] for idx in normalize_indices]
    stats["normalized_feature_names"] = normalized_names
    stats["mean"] = {name: float(value) for name, value in zip(normalized_names, mean)}
    stats["std"] = {name: float(value) for name, value in zip(normalized_names, std)}
    return normalized, stats


def _select_loaded_rows(
    *,
    state_values: np.ndarray,
    observed_values: np.ndarray,
    observable_flags: np.ndarray,
    errors: np.ndarray,
    global_features: np.ndarray,
    global_row_indices: np.ndarray,
    theta_columns: list[str],
    max_rows: int | None,
    seed: int,
    target_young_fraction: float | None,
    young_logage_max: float,
    logage_bin_count: int = 0,
    logage_bin_strategy: str = "quantile",
    logage_bin_allow_replacement: bool = True,
    logage_bin_min: float | None = None,
    logage_bin_max: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    num_candidates = int(state_values.shape[0])
    stats: dict[str, Any] = {
        "strategy": "all" if max_rows is None or num_candidates <= max_rows else "uniform",
        "candidate_rows": num_candidates,
        "young_logage_max": float(young_logage_max),
        "target_young_fraction": None if target_young_fraction is None else float(target_young_fraction),
        "candidate_young_rows": None,
        "candidate_young_fraction": None,
        "loaded_young_rows": None,
        "loaded_young_fraction": None,
        "logage_bin_count": int(logage_bin_count),
        "logage_bin_strategy": logage_bin_strategy,
        "logage_bin_allow_replacement": bool(logage_bin_allow_replacement),
        "logage_bin_edges": None,
        "logage_bin_min": None if logage_bin_min is None else float(logage_bin_min),
        "logage_bin_max": None if logage_bin_max is None else float(logage_bin_max),
        "logage_bin_candidate_counts": None,
        "logage_bin_loaded_counts": None,
        "logage_bin_replacement_rows": 0,
    }
    candidate_young_mask = None
    logage_values = None
    if "logAge" in theta_columns:
        logage_idx = theta_columns.index("logAge")
        logage_values = state_values[:, logage_idx]
        candidate_young_mask = state_values[:, logage_idx] <= young_logage_max
        stats["candidate_young_rows"] = int(candidate_young_mask.sum())
        stats["candidate_young_fraction"] = (
            float(candidate_young_mask.mean()) if candidate_young_mask.size else 0.0
        )

    if target_young_fraction is not None:
        if "logAge" not in theta_columns:
            raise ValueError("target_young_fraction requires 'logAge' to be present in theta_columns.")
        if not 0.0 <= target_young_fraction <= 1.0:
            raise ValueError(f"target_young_fraction must be in [0, 1], got {target_young_fraction}.")
    if logage_bin_count < 0:
        raise ValueError(f"logage_bin_count must be non-negative, got {logage_bin_count}.")
    if logage_bin_count and target_young_fraction is not None:
        raise ValueError("logage_bin_count and target_young_fraction are mutually exclusive.")
    if logage_bin_count:
        if "logAge" not in theta_columns or logage_values is None:
            raise ValueError("logage_bin_count requires 'logAge' to be present in theta_columns.")
        if logage_bin_count < 2:
            raise ValueError("logage_bin_count must be at least 2 when enabled.")
        if max_rows is not None and logage_bin_count > max_rows:
            raise ValueError("logage_bin_count cannot exceed max_rows.")
        if logage_bin_strategy not in {"quantile", "uniform"}:
            raise ValueError(
                f"logage_bin_strategy must be 'quantile' or 'uniform', got {logage_bin_strategy!r}."
            )
        if logage_bin_min is not None and logage_bin_max is not None and logage_bin_max <= logage_bin_min:
            raise ValueError("logage_bin_max must be greater than logage_bin_min.")

    if max_rows is None or num_candidates <= max_rows:
        keep = np.arange(num_candidates)
    else:
        rng = np.random.default_rng(seed)
        if logage_bin_count:
            stats["strategy"] = f"logage_{logage_bin_strategy}_bins"
            if logage_bin_strategy == "quantile":
                sorted_indices = np.argsort(logage_values, kind="mergesort")
                bin_indices = [
                    np.asarray(indices, dtype=np.int64)
                    for indices in np.array_split(sorted_indices, logage_bin_count)
                    if len(indices)
                ]
                bin_edges = [float(logage_values[bin_indices[0]].min())]
                bin_edges.extend(float(logage_values[indices].max()) for indices in bin_indices)
            else:
                finite_logage = logage_values[np.isfinite(logage_values)]
                if finite_logage.size == 0:
                    raise ValueError("Cannot build logAge bins because all logAge values are non-finite.")
                lower_edge = float(finite_logage.min()) if logage_bin_min is None else float(logage_bin_min)
                upper_edge = float(finite_logage.max()) if logage_bin_max is None else float(logage_bin_max)
                if upper_edge <= lower_edge:
                    raise ValueError("Uniform logAge bin upper edge must be greater than lower edge.")
                bin_edges_arr = np.linspace(
                    lower_edge,
                    upper_edge,
                    logage_bin_count + 1,
                    dtype=np.float64,
                )
                assignments = np.searchsorted(bin_edges_arr, logage_values, side="right") - 1
                assignments = np.clip(assignments, 0, logage_bin_count - 1)
                bin_indices = [
                    np.flatnonzero(assignments == bin_id).astype(np.int64, copy=False)
                    for bin_id in range(logage_bin_count)
                ]
                bin_edges = bin_edges_arr.astype(float).tolist()

            active_bins = [indices for indices in bin_indices if indices.size]
            if not active_bins:
                raise ValueError("No non-empty logAge bins were found.")
            per_bin_targets = np.full(len(active_bins), max_rows // len(active_bins), dtype=np.int64)
            per_bin_targets[: max_rows % len(active_bins)] += 1

            selected = []
            loaded_counts = []
            replacement_rows = 0
            for indices, target_count in zip(active_bins, per_bin_targets):
                if target_count <= 0:
                    loaded_counts.append(0)
                    continue
                replace = bool(target_count > indices.size)
                if replace and not logage_bin_allow_replacement:
                    target_count = int(indices.size)
                    replace = False
                if replace:
                    replacement_rows += int(target_count - indices.size)
                selected_indices = rng.choice(indices, size=int(target_count), replace=replace)
                selected.append(selected_indices)
                loaded_counts.append(int(target_count))

            keep = np.concatenate(selected) if selected else np.array([], dtype=np.int64)
            keep = rng.permutation(keep)
            stats["logage_bin_edges"] = bin_edges
            stats["logage_bin_candidate_counts"] = [int(indices.size) for indices in active_bins]
            stats["logage_bin_loaded_counts"] = loaded_counts
            stats["logage_bin_replacement_rows"] = int(replacement_rows)
        elif target_young_fraction is None:
            keep = rng.permutation(num_candidates)[:max_rows]
        else:
            stats["strategy"] = "logage_young_fraction"
            if candidate_young_mask is None:
                raise ValueError("Internal error: missing logAge candidate mask.")
            young_indices = np.flatnonzero(candidate_young_mask)
            old_indices = np.flatnonzero(~candidate_young_mask)
            target_young = int(round(max_rows * target_young_fraction))
            num_young = min(target_young, young_indices.size)
            num_old = min(max_rows - num_young, old_indices.size)
            if num_young + num_old < max_rows and young_indices.size > num_young:
                num_young = min(young_indices.size, max_rows - num_old)
            if num_young + num_old < max_rows and old_indices.size > num_old:
                num_old = min(old_indices.size, max_rows - num_young)

            selected = []
            if num_young:
                selected.append(rng.choice(young_indices, size=num_young, replace=False))
            if num_old:
                selected.append(rng.choice(old_indices, size=num_old, replace=False))
            keep = np.concatenate(selected) if selected else np.array([], dtype=np.int64)
            keep = rng.permutation(keep)

    state_values = state_values[keep]
    observed_values = observed_values[keep]
    observable_flags = observable_flags[keep]
    errors = errors[keep]
    global_features = global_features[keep]
    global_row_indices = global_row_indices[keep]

    if "logAge" in theta_columns:
        logage_idx = theta_columns.index("logAge")
        loaded_young = state_values[:, logage_idx] <= young_logage_max
        stats["loaded_young_rows"] = int(loaded_young.sum())
        stats["loaded_young_fraction"] = float(loaded_young.mean()) if loaded_young.size else 0.0
    stats["loaded_rows"] = int(state_values.shape[0])
    return state_values, observed_values, observable_flags, errors, global_features, global_row_indices, stats


def build_astro_data_bundle(
    parquet_path: str | Path,
    *,
    theta_columns: list[str] | tuple[str, ...] | None = None,
    observable_columns: list[str] | tuple[str, ...] | None = None,
    max_rows: int | None = 100_000,
    scan_rows: int | None = None,
    batch_rows: int = 16_384,
    seed: int = 0,
    randomize_scan_rows: bool = False,
    randomized_row_group_sampling: str = "equal",
    include_derived_observables: bool = True,
    dust_column: str | None = "Av_2d_infinity",
    include_detection_global_features: bool = True,
    include_sky_features: bool = False,
    include_source_features: bool = False,
    normalize_global_features: bool = True,
    global_feature_stats: dict[str, Any] | None = None,
    uncertainty_stats: dict[str, Any] | None = None,
    target_young_fraction: float | None = None,
    young_logage_max: float = DEFAULT_YOUNG_LOGAGE_MAX,
    logage_bin_count: int = 0,
    logage_bin_strategy: str = "quantile",
    logage_bin_allow_replacement: bool = True,
    logage_bin_min: float | None = None,
    logage_bin_max: float | None = None,
    exclude_global_row_indices: Any = None,
    include_global_row_indices: bool = False,
    normalize_values: bool = True,
    means: Any = None,
    stds: Any = None,
) -> ExperimentDataBundle:
    parquet_path = Path(parquet_path).expanduser()
    pf = pq.ParquetFile(parquet_path)
    available_columns = set(pf.schema_arrow.names)

    theta_columns = list(DEFAULT_ASTRO_THETA_COLUMNS if theta_columns is None else theta_columns)
    missing_theta = [col for col in theta_columns if col not in available_columns]
    if missing_theta:
        raise KeyError(f"Theta columns are missing from parquet: {missing_theta}")

    specs = build_observable_specs(
        parquet_path,
        observable_columns=observable_columns,
        include_derived_observables=include_derived_observables,
    )
    missing_global_columns = []
    if dust_column is not None and dust_column not in available_columns:
        missing_global_columns.append(dust_column)
        dust_column = None
    required_columns = _required_columns(
        theta_columns,
        specs,
        dust_column=dust_column,
        include_detection_global_features=include_detection_global_features,
        include_sky_features=include_sky_features,
        include_source_features=include_source_features,
    )
    det_mask_bits = load_det_mask_bits(parquet_path)

    state_chunks = []
    observed_chunks = []
    flag_chunks = []
    error_chunks = []
    global_chunks = []
    row_index_chunks = []
    global_feature_names: list[str] | None = None
    scanned_rows = 0
    effective_scan_rows = max_rows if scan_rows is None else scan_rows
    excluded_rows = (
        None
        if exclude_global_row_indices is None
        else np.asarray(exclude_global_row_indices, dtype=np.int64)
    )

    for batch, global_row_indices in _iter_limited_batches(
        pf,
        columns=required_columns,
        max_rows=effective_scan_rows,
        batch_rows=batch_rows,
        seed=seed,
        randomize_rows=randomize_scan_rows,
        randomized_row_group_sampling=randomized_row_group_sampling,
    ):
        scanned_rows += int(batch.num_rows)
        theta_values = _stack_columns(batch, theta_columns)
        obs_values = _compute_observed_observables(batch, specs)
        err_values = _compute_observable_errors(batch, specs)
        true_observables = _compute_true_observables(batch, specs)
        det_mask = _batch_column(batch, "det_mask_u32", dtype=np.uint32)
        observable_flags = _decode_observable_flags(det_mask, specs)
        global_features, names = _compute_global_features(
            batch,
            observable_flags,
            det_mask_bits=det_mask_bits,
            dust_column=dust_column,
            include_detection_global_features=include_detection_global_features,
            include_sky_features=include_sky_features,
            include_source_features=include_source_features,
        )
        if global_feature_names is None:
            global_feature_names = names

        finite_mask = _finite_row_mask(theta_values, true_observables, obs_values, err_values, global_features)
        if not np.any(finite_mask):
            continue

        theta_values = theta_values[finite_mask]
        obs_values = obs_values[finite_mask]
        err_values = err_values[finite_mask]
        true_observables = true_observables[finite_mask]
        observable_flags = observable_flags[finite_mask]
        global_features = global_features[finite_mask]
        global_row_indices = global_row_indices[finite_mask]

        if excluded_rows is not None and excluded_rows.size:
            keep_rows = ~np.isin(global_row_indices, excluded_rows, assume_unique=False)
            if not np.any(keep_rows):
                continue
            theta_values = theta_values[keep_rows]
            obs_values = obs_values[keep_rows]
            err_values = err_values[keep_rows]
            true_observables = true_observables[keep_rows]
            observable_flags = observable_flags[keep_rows]
            global_features = global_features[keep_rows]
            global_row_indices = global_row_indices[keep_rows]

        state_chunks.append(np.concatenate([theta_values, true_observables], axis=1))
        observed_chunks.append(np.concatenate([theta_values, obs_values], axis=1))
        flag_chunks.append(observable_flags)
        error_chunks.append(err_values)
        global_chunks.append(global_features)
        row_index_chunks.append(global_row_indices)

    if not state_chunks:
        raise ValueError("No finite astro rows were loaded from the parquet file.")

    state_values = np.concatenate(state_chunks, axis=0).astype(np.float32, copy=False)
    observed_values = np.concatenate(observed_chunks, axis=0).astype(np.float32, copy=False)
    observable_flags = np.concatenate(flag_chunks, axis=0).astype(np.float32, copy=False)
    errors = np.concatenate(error_chunks, axis=0).astype(np.float32, copy=False)
    global_features = np.concatenate(global_chunks, axis=0).astype(np.float32, copy=False)
    global_row_indices = np.concatenate(row_index_chunks, axis=0).astype(np.int64, copy=False)

    (
        state_values,
        observed_values,
        observable_flags,
        errors,
        global_features,
        global_row_indices,
        sampling_stats,
    ) = _select_loaded_rows(
        state_values=state_values,
        observed_values=observed_values,
        observable_flags=observable_flags,
        errors=errors,
        global_features=global_features,
        global_row_indices=global_row_indices,
        theta_columns=theta_columns,
        max_rows=max_rows,
        seed=seed,
        target_young_fraction=target_young_fraction,
        young_logage_max=young_logage_max,
        logage_bin_count=logage_bin_count,
        logage_bin_strategy=logage_bin_strategy,
        logage_bin_allow_replacement=logage_bin_allow_replacement,
        logage_bin_min=logage_bin_min,
        logage_bin_max=logage_bin_max,
    )

    global_features, global_feature_stats = _normalize_global_features(
        global_features,
        [] if global_feature_names is None else list(global_feature_names),
        dust_column=dust_column,
        enabled=normalize_global_features,
        stats=global_feature_stats,
    )

    node_features, uncertainty_stats = _build_node_features(
        num_rows=state_values.shape[0],
        num_theta=len(theta_columns),
        observable_flags=observable_flags,
        errors=errors,
        uncertainty_stats=uncertainty_stats,
    )

    metadata = {
        "kind": "astro_parquet",
        "source_path": str(parquet_path),
        "parquet_rows": int(pf.metadata.num_rows),
        "rows_scanned": int(scanned_rows),
        "rows_loaded": int(state_values.shape[0]),
        "excluded_global_rows": 0 if excluded_rows is None else int(excluded_rows.size),
        "max_rows": None if max_rows is None else int(max_rows),
        "scan_rows": None if effective_scan_rows is None else int(effective_scan_rows),
        "batch_rows": int(batch_rows),
        "seed": int(seed),
        "randomize_scan_rows": bool(randomize_scan_rows),
        "randomized_row_group_sampling": randomized_row_group_sampling,
        "theta_columns": list(theta_columns),
        "observable_columns": [spec.obs_col for spec in specs],
        "observable_kinds": [spec.kind for spec in specs],
        "observable_labels": [spec.label for spec in specs],
        "error_columns": [spec.err_col for spec in specs],
        "true_columns": [spec.true_col for spec in specs],
        "node_labels": list(theta_columns) + [spec.label for spec in specs],
        "theta_node_ids": list(range(len(theta_columns))),
        "observable_node_ids": list(range(len(theta_columns), len(theta_columns) + len(specs))),
        "node_feature_names": list(NODE_FEATURE_NAMES),
        "global_feature_names": [] if global_feature_names is None else list(global_feature_names),
        "det_mask_bits": det_mask_bits,
        "observable_rates": observable_flags.mean(axis=0).astype(float).tolist(),
        "uncertainty_stats": uncertainty_stats,
        "global_feature_stats": global_feature_stats,
        "sampling_stats": sampling_stats,
        "include_derived_observables": bool(include_derived_observables),
        "dust_column": dust_column,
        "missing_global_columns": missing_global_columns,
        "include_detection_global_features": bool(include_detection_global_features),
        "include_sky_features": bool(include_sky_features),
        "include_source_features": bool(include_source_features),
        "normalize_global_features": bool(normalize_global_features),
    }
    if include_global_row_indices:
        metadata["global_row_indices"] = global_row_indices.astype(int).tolist()

    return build_joint_data_bundle(
        jnp.asarray(state_values[..., None]),
        observed_values=jnp.asarray(observed_values[..., None]),
        node_features=jnp.asarray(node_features),
        global_features=jnp.asarray(global_features),
        normalize_values=normalize_values,
        means=means,
        stds=stds,
        metadata=metadata,
    )


def _astro_stream_setup(
    parquet_path: str | Path,
    *,
    theta_columns: list[str] | tuple[str, ...] | None = None,
    observable_columns: list[str] | tuple[str, ...] | None = None,
    include_derived_observables: bool = True,
    dust_column: str | None = "Av_2d_infinity",
    include_detection_global_features: bool = True,
    include_sky_features: bool = False,
    include_source_features: bool = False,
) -> dict[str, Any]:
    parquet_path = Path(parquet_path).expanduser()
    pf = pq.ParquetFile(parquet_path)
    available_columns = set(pf.schema_arrow.names)
    theta_columns = list(DEFAULT_ASTRO_THETA_COLUMNS if theta_columns is None else theta_columns)
    missing_theta = [col for col in theta_columns if col not in available_columns]
    if missing_theta:
        raise KeyError(f"Theta columns are missing from parquet: {missing_theta}")

    specs = build_observable_specs(
        parquet_path,
        observable_columns=observable_columns,
        include_derived_observables=include_derived_observables,
    )
    missing_global_columns = []
    if dust_column is not None and dust_column not in available_columns:
        missing_global_columns.append(dust_column)
        dust_column = None
    required_columns = _required_columns(
        theta_columns,
        specs,
        dust_column=dust_column,
        include_detection_global_features=include_detection_global_features,
        include_sky_features=include_sky_features,
        include_source_features=include_source_features,
    )
    return {
        "parquet_path": parquet_path,
        "pf": pf,
        "theta_columns": theta_columns,
        "specs": specs,
        "required_columns": required_columns,
        "det_mask_bits": load_det_mask_bits(parquet_path),
        "dust_column": dust_column,
        "missing_global_columns": missing_global_columns,
        "include_detection_global_features": bool(include_detection_global_features),
        "include_sky_features": bool(include_sky_features),
        "include_source_features": bool(include_source_features),
        "include_derived_observables": bool(include_derived_observables),
    }


def _process_astro_record_batch(
    batch: Any,
    global_row_indices: np.ndarray,
    setup: dict[str, Any],
    *,
    exclude_global_row_indices: np.ndarray | None = None,
) -> dict[str, Any] | None:
    theta_columns = setup["theta_columns"]
    specs = setup["specs"]
    theta_values = _stack_columns(batch, theta_columns)
    obs_values = _compute_observed_observables(batch, specs)
    err_values = _compute_observable_errors(batch, specs)
    true_observables = _compute_true_observables(batch, specs)
    det_mask = _batch_column(batch, "det_mask_u32", dtype=np.uint32)
    observable_flags = _decode_observable_flags(det_mask, specs)
    global_features, global_feature_names = _compute_global_features(
        batch,
        observable_flags,
        det_mask_bits=setup["det_mask_bits"],
        dust_column=setup["dust_column"],
        include_detection_global_features=setup["include_detection_global_features"],
        include_sky_features=setup["include_sky_features"],
        include_source_features=setup["include_source_features"],
    )

    finite_mask = _finite_row_mask(theta_values, true_observables, obs_values, err_values, global_features)
    if not np.any(finite_mask):
        return None

    theta_values = theta_values[finite_mask]
    obs_values = obs_values[finite_mask]
    err_values = err_values[finite_mask]
    true_observables = true_observables[finite_mask]
    observable_flags = observable_flags[finite_mask]
    global_features = global_features[finite_mask]
    global_row_indices = global_row_indices[finite_mask]

    if exclude_global_row_indices is not None and exclude_global_row_indices.size:
        keep_rows = ~np.isin(global_row_indices, exclude_global_row_indices, assume_unique=False)
        if not np.any(keep_rows):
            return None
        theta_values = theta_values[keep_rows]
        obs_values = obs_values[keep_rows]
        err_values = err_values[keep_rows]
        true_observables = true_observables[keep_rows]
        observable_flags = observable_flags[keep_rows]
        global_features = global_features[keep_rows]
        global_row_indices = global_row_indices[keep_rows]

    return {
        "state_values": np.concatenate([theta_values, true_observables], axis=1).astype(np.float32, copy=False),
        "observed_values": np.concatenate([theta_values, obs_values], axis=1).astype(np.float32, copy=False),
        "observable_flags": observable_flags.astype(np.float32, copy=False),
        "errors": err_values.astype(np.float32, copy=False),
        "global_features": global_features.astype(np.float32, copy=False),
        "global_feature_names": global_feature_names,
        "global_row_indices": global_row_indices.astype(np.int64, copy=False),
    }


def iter_astro_record_arrays(
    parquet_path: str | Path,
    *,
    theta_columns: list[str] | tuple[str, ...] | None = None,
    observable_columns: list[str] | tuple[str, ...] | None = None,
    max_rows: int | None = None,
    batch_rows: int = 65_536,
    seed: int = 0,
    shuffle_row_groups: bool = False,
    shuffle_rows: bool = False,
    include_derived_observables: bool = True,
    dust_column: str | None = "Av_2d_infinity",
    include_detection_global_features: bool = True,
    include_sky_features: bool = False,
    include_source_features: bool = False,
    exclude_global_row_indices: Any = None,
):
    setup = _astro_stream_setup(
        parquet_path,
        theta_columns=theta_columns,
        observable_columns=observable_columns,
        include_derived_observables=include_derived_observables,
        dust_column=dust_column,
        include_detection_global_features=include_detection_global_features,
        include_sky_features=include_sky_features,
        include_source_features=include_source_features,
    )
    pf = setup["pf"]
    row_group_offsets = np.cumsum(
        [0] + [pf.metadata.row_group(row_group).num_rows for row_group in range(pf.num_row_groups)],
        dtype=np.int64,
    )
    row_groups = np.arange(pf.num_row_groups)
    rng = np.random.default_rng(seed)
    if shuffle_row_groups:
        rng.shuffle(row_groups)
    excluded_rows = (
        None
        if exclude_global_row_indices is None
        else np.asarray(exclude_global_row_indices, dtype=np.int64)
    )
    yielded_rows = 0

    for row_group in row_groups:
        if max_rows is not None and yielded_rows >= max_rows:
            break
        table = pf.read_row_group(int(row_group), columns=setup["required_columns"])
        row_indices = np.arange(table.num_rows, dtype=np.int64)
        if shuffle_rows and table.num_rows > 1:
            row_indices = rng.permutation(row_indices)
            table = table.take(pa.array(row_indices))
        global_indices = row_group_offsets[int(row_group)] + row_indices
        start = 0
        for batch in table.to_batches(max_chunksize=batch_rows):
            stop = start + batch.num_rows
            arrays = _process_astro_record_batch(
                batch,
                global_indices[start:stop],
                setup,
                exclude_global_row_indices=excluded_rows,
            )
            start = stop
            if arrays is not None:
                if max_rows is not None:
                    remaining = int(max_rows) - yielded_rows
                    if remaining <= 0:
                        break
                    if arrays["observed_values"].shape[0] > remaining:
                        arrays = {
                            key: (value[:remaining] if hasattr(value, "__getitem__") and getattr(value, "ndim", 0) else value)
                            for key, value in arrays.items()
                        }
                yielded_rows += int(arrays["observed_values"].shape[0])
                yield arrays


def compute_astro_streaming_stats(
    parquet_path: str | Path,
    *,
    theta_columns: list[str] | tuple[str, ...] | None = None,
    observable_columns: list[str] | tuple[str, ...] | None = None,
    max_rows: int | None = None,
    batch_rows: int = 65_536,
    include_derived_observables: bool = True,
    dust_column: str | None = "Av_2d_infinity",
    include_detection_global_features: bool = True,
    include_sky_features: bool = False,
    include_source_features: bool = False,
    normalize_global_features: bool = True,
    young_logage_max: float = DEFAULT_YOUNG_LOGAGE_MAX,
    logage_bin_boundaries: Any = None,
) -> dict[str, Any]:
    value_count = 0
    value_sum = None
    value_sumsq = None
    log_error_count = 0
    log_error_sum = None
    log_error_sumsq = None
    global_count = 0
    global_sum: dict[str, float] = {}
    global_sumsq: dict[str, float] = {}
    global_feature_names: list[str] | None = None
    theta_columns_resolved: list[str] | None = None
    observable_labels: list[str] | None = None
    total_young = 0
    bin_boundaries = validate_logage_bin_boundaries(logage_bin_boundaries)
    logage_bin_counts = (
        None
        if bin_boundaries is None
        else np.zeros(bin_boundaries.size + 1, dtype=np.int64)
    )

    for arrays in iter_astro_record_arrays(
        parquet_path,
        theta_columns=theta_columns,
        observable_columns=observable_columns,
        max_rows=max_rows,
        batch_rows=batch_rows,
        include_derived_observables=include_derived_observables,
        dust_column=dust_column,
        include_detection_global_features=include_detection_global_features,
        include_sky_features=include_sky_features,
        include_source_features=include_source_features,
    ):
        observed_values = arrays["observed_values"].astype(np.float64, copy=False)
        errors = np.maximum(arrays["errors"].astype(np.float64, copy=False), OBS_ERROR_FLOOR)
        log_errors = np.log(errors)
        global_features = arrays["global_features"].astype(np.float64, copy=False)
        global_feature_names = list(arrays["global_feature_names"])

        if value_sum is None:
            value_sum = np.zeros(observed_values.shape[1], dtype=np.float64)
            value_sumsq = np.zeros(observed_values.shape[1], dtype=np.float64)
            log_error_sum = np.zeros(log_errors.shape[1], dtype=np.float64)
            log_error_sumsq = np.zeros(log_errors.shape[1], dtype=np.float64)
            setup = _astro_stream_setup(
                parquet_path,
                theta_columns=theta_columns,
                observable_columns=observable_columns,
                include_derived_observables=include_derived_observables,
                dust_column=dust_column,
                include_detection_global_features=include_detection_global_features,
                include_sky_features=include_sky_features,
                include_source_features=include_source_features,
            )
            theta_columns_resolved = list(setup["theta_columns"])
            observable_labels = [spec.label for spec in setup["specs"]]

        value_count += int(observed_values.shape[0])
        value_sum += observed_values.sum(axis=0)
        value_sumsq += np.square(observed_values).sum(axis=0)
        log_error_count += int(log_errors.shape[0])
        log_error_sum += log_errors.sum(axis=0)
        log_error_sumsq += np.square(log_errors).sum(axis=0)

        if global_feature_names is not None:
            normalize_names = set(name for name in global_feature_names if name.startswith("det_n_"))
            if dust_column is not None:
                normalize_names.add(dust_column)
            if normalize_global_features:
                for idx, name in enumerate(global_feature_names):
                    if name not in normalize_names:
                        continue
                    values = global_features[:, idx]
                    global_sum[name] = global_sum.get(name, 0.0) + float(values.sum())
                    global_sumsq[name] = global_sumsq.get(name, 0.0) + float(np.square(values).sum())
                global_count += int(global_features.shape[0])

        if theta_columns_resolved is not None and "logAge" in theta_columns_resolved:
            logage_idx = theta_columns_resolved.index("logAge")
            logage_values = arrays["state_values"][:, logage_idx]
            total_young += int((logage_values <= young_logage_max).sum())
            if logage_bin_counts is not None:
                assignments = assign_logage_bins(logage_values, bin_boundaries)
                logage_bin_counts += np.bincount(
                    assignments,
                    minlength=logage_bin_counts.size,
                )

    if value_count == 0 or value_sum is None or value_sumsq is None:
        raise ValueError("No finite rows were found while computing streaming astro stats.")

    value_mean = value_sum / value_count
    value_var = np.maximum(value_sumsq / value_count - np.square(value_mean), 0.0)
    value_std = np.sqrt(value_var)
    value_std = np.where(value_std < 1e-8, 1.0, value_std)

    log_error_mean = log_error_sum / max(1, log_error_count)
    log_error_var = np.maximum(log_error_sumsq / max(1, log_error_count) - np.square(log_error_mean), 0.0)
    log_error_std = np.sqrt(log_error_var)
    log_error_std = np.where(log_error_std < 1e-6, 1.0, log_error_std)

    global_stats: dict[str, Any] = {
        "enabled": bool(normalize_global_features),
        "normalized_feature_names": [],
        "mean": {},
        "std": {},
    }
    if normalize_global_features and global_count:
        for name in sorted(global_sum):
            mean = global_sum[name] / global_count
            var = max(global_sumsq[name] / global_count - mean * mean, 0.0)
            std = math.sqrt(var)
            if std < 1e-6:
                std = 1.0
            global_stats["normalized_feature_names"].append(name)
            global_stats["mean"][name] = float(mean)
            global_stats["std"][name] = float(std)

    stats = {
        "kind": "astro_streaming_stats",
        "source_path": str(Path(parquet_path).expanduser()),
        "rows": int(value_count),
        "young_logage_max": float(young_logage_max),
        "young_rows": int(total_young),
        "young_fraction": float(total_young / value_count),
        "theta_columns": [] if theta_columns_resolved is None else list(theta_columns_resolved),
        "observable_labels": [] if observable_labels is None else list(observable_labels),
        "global_feature_names": [] if global_feature_names is None else list(global_feature_names),
        "value_means": value_mean.astype(float).tolist(),
        "value_stds": value_std.astype(float).tolist(),
        "uncertainty_stats": {
            "log_error_mean": log_error_mean.astype(float).tolist(),
            "log_error_std": log_error_std.astype(float).tolist(),
            "error_floor": OBS_ERROR_FLOOR,
        },
        "global_feature_stats": global_stats,
    }
    if logage_bin_counts is not None:
        stats["logage_bin_boundaries"] = bin_boundaries.astype(float).tolist()
        stats["logage_bin_counts"] = logage_bin_counts.astype(int).tolist()
        stats["logage_bin_fractions"] = (
            logage_bin_counts.astype(np.float64) / float(value_count)
        ).tolist()
    return stats


def young_resampling_probabilities(
    source_young_fraction: float,
    target_young_fraction: float,
) -> dict[str, float]:
    """Return Bernoulli inclusion probabilities for binary age resampling.

    The more abundant stratum is thinned while every row from the rarer stratum
    is retained.  This changes the expected young fraction without duplicating
    rows and keeps the sampling density ratio explicit for posterior correction.
    """
    source = float(source_young_fraction)
    target = float(target_young_fraction)
    if not 0.0 <= source <= 1.0:
        raise ValueError("source_young_fraction must be in [0, 1].")
    if not 0.0 <= target <= 1.0:
        raise ValueError("target_young_fraction must be in [0, 1].")
    if source == target:
        young_probability = 1.0
        old_probability = 1.0
    elif source == 0.0:
        if target > 0.0:
            raise ValueError("Cannot create young rows when source_young_fraction is zero.")
        young_probability = 0.0
        old_probability = 1.0
    elif source == 1.0:
        if target < 1.0:
            raise ValueError("Cannot create old rows when source_young_fraction is one.")
        young_probability = 1.0
        old_probability = 0.0
    elif target > source:
        young_probability = 1.0
        old_probability = source * (1.0 - target) / (target * (1.0 - source))
    else:
        young_probability = target * (1.0 - source) / (source * (1.0 - target))
        old_probability = 1.0

    expected_retained_fraction = (
        source * young_probability + (1.0 - source) * old_probability
    )
    return {
        "source_young_fraction": source,
        "target_young_fraction": target,
        "young_inclusion_probability": float(young_probability),
        "old_inclusion_probability": float(old_probability),
        "expected_retained_fraction": float(expected_retained_fraction),
    }


def validate_logage_bin_boundaries(boundaries: Any) -> np.ndarray | None:
    """Validate interior logAge boundaries for bins spanning (-inf, +inf)."""
    if boundaries is None:
        return None
    values = np.asarray(boundaries, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("logage_bin_boundaries must be a non-empty one-dimensional array.")
    if not np.all(np.isfinite(values)):
        raise ValueError("logage_bin_boundaries must contain only finite values.")
    if np.any(np.diff(values) <= 0.0):
        raise ValueError("logage_bin_boundaries must be strictly increasing.")
    return values


def assign_logage_bins(logage_values: Any, boundaries: Any) -> np.ndarray:
    """Assign values to (-inf, b0], (b0, b1], ..., (bN, +inf)."""
    values = np.asarray(logage_values)
    bin_boundaries = validate_logage_bin_boundaries(boundaries)
    if bin_boundaries is None:
        raise ValueError("logage_bin_boundaries are required.")
    if not np.all(np.isfinite(values)):
        raise ValueError("logage_values must contain only finite values.")
    comparison_dtype = (
        values.dtype
        if np.issubdtype(values.dtype, np.floating)
        else np.dtype(np.float64)
    )
    comparison_values = values.astype(comparison_dtype, copy=False)
    comparison_boundaries = bin_boundaries.astype(comparison_dtype)
    return np.searchsorted(
        comparison_boundaries,
        comparison_values,
        side="left",
    ).astype(np.int32)


def age_bin_resampling_probabilities(
    source_bin_fractions: Any,
    target_bin_fractions: Any,
) -> dict[str, Any]:
    """Maximize retained rows while changing a categorical age prior.

    Selection is without replacement: one limiting bucket is retained completely
    and all other buckets are independently thinned.  Every target bucket must
    have positive source and target mass so posterior importance correction remains
    finite everywhere.
    """
    source = np.asarray(source_bin_fractions, dtype=np.float64)
    target = np.asarray(target_bin_fractions, dtype=np.float64)
    if source.ndim != 1 or target.ndim != 1 or source.size != target.size or source.size < 2:
        raise ValueError(
            "source_bin_fractions and target_bin_fractions must be one-dimensional "
            "arrays of the same length with at least two bins."
        )
    if not np.all(np.isfinite(source)) or not np.all(np.isfinite(target)):
        raise ValueError("Age-bin fractions must be finite.")
    if np.any(source <= 0.0):
        raise ValueError("Every source age bin must have positive mass.")
    if np.any(target <= 0.0):
        raise ValueError("Every target age bin must have positive mass.")
    if not np.isclose(source.sum(), 1.0, rtol=0.0, atol=1e-8):
        raise ValueError("source_bin_fractions must sum to 1.")
    if not np.isclose(target.sum(), 1.0, rtol=0.0, atol=1e-8):
        raise ValueError("target_bin_fractions must sum to 1.")

    expected_retained_fraction = float(np.min(source / target))
    inclusion_probabilities = expected_retained_fraction * target / source
    inclusion_probabilities = np.minimum(inclusion_probabilities, 1.0)
    return {
        "source_bin_fractions": source.astype(float).tolist(),
        "target_bin_fractions": target.astype(float).tolist(),
        "bin_inclusion_probabilities": inclusion_probabilities.astype(float).tolist(),
        "expected_retained_fraction": expected_retained_fraction,
    }


def select_age_bin_resampled_indices(
    bin_assignments: Any,
    target_bin_fractions: Any,
    *,
    seed: int,
) -> np.ndarray:
    """Build a deterministic, maximum-size, without-replacement age-bin view."""
    assignments = np.asarray(bin_assignments)
    target = np.asarray(target_bin_fractions, dtype=np.float64)
    if assignments.ndim != 1 or assignments.size == 0:
        raise ValueError("bin_assignments must be a non-empty one-dimensional array.")
    if target.ndim != 1 or target.size < 2:
        raise ValueError("target_bin_fractions must contain at least two bins.")
    if np.any(assignments < 0) or np.any(assignments >= target.size):
        raise ValueError("bin_assignments contain an out-of-range bin ID.")
    counts = np.bincount(assignments.astype(np.int64), minlength=target.size)
    source = counts.astype(np.float64) / float(assignments.size)
    metadata = age_bin_resampling_probabilities(source, target)
    retained_rows = max(
        1,
        int(math.floor(assignments.size * metadata["expected_retained_fraction"])),
    )
    exact_counts = retained_rows * target
    selected_counts = np.floor(exact_counts).astype(np.int64)
    remaining = int(retained_rows - selected_counts.sum())
    if remaining:
        order = np.argsort(-(exact_counts - selected_counts), kind="stable")
        for bin_id in order:
            if remaining == 0:
                break
            if selected_counts[bin_id] < counts[bin_id]:
                selected_counts[bin_id] += 1
                remaining -= 1
    if remaining:
        for bin_id in np.argsort(-(counts - selected_counts), kind="stable"):
            add = min(remaining, int(counts[bin_id] - selected_counts[bin_id]))
            selected_counts[bin_id] += add
            remaining -= add
            if remaining == 0:
                break
    if remaining:
        raise ValueError("Could not allocate the requested age-bin validation view.")

    rng = np.random.default_rng(seed)
    selected = []
    for bin_id, selected_count in enumerate(selected_counts):
        indices = np.flatnonzero(assignments == bin_id)
        selected.append(rng.choice(indices, size=int(selected_count), replace=False))
    return rng.permutation(np.concatenate(selected)).astype(np.int64, copy=False)


def select_binary_resampled_indices(
    young_mask: np.ndarray,
    target_young_fraction: float,
    *,
    seed: int,
) -> np.ndarray:
    """Select a without-replacement view with the requested binary prevalence."""
    young_mask = np.asarray(young_mask, dtype=np.bool_)
    if young_mask.ndim != 1 or young_mask.size == 0:
        raise ValueError("young_mask must be a non-empty one-dimensional array.")
    target = float(target_young_fraction)
    if not 0.0 <= target <= 1.0:
        raise ValueError("target_young_fraction must be in [0, 1].")

    young_indices = np.flatnonzero(young_mask)
    old_indices = np.flatnonzero(~young_mask)
    if target > 0.0 and young_indices.size == 0:
        raise ValueError("Cannot select a positive young fraction without young rows.")
    if target < 1.0 and old_indices.size == 0:
        raise ValueError("Cannot select an old fraction without old rows.")

    rng = np.random.default_rng(seed)
    if target == 0.0:
        selected = old_indices
    elif target == 1.0:
        selected = young_indices
    elif target >= float(young_mask.mean()):
        old_count = min(
            old_indices.size,
            int(round(young_indices.size * (1.0 - target) / target)),
        )
        selected_old = rng.choice(old_indices, size=old_count, replace=False)
        selected = np.concatenate([young_indices, selected_old])
    else:
        young_count = min(
            young_indices.size,
            int(round(old_indices.size * target / (1.0 - target))),
        )
        selected_young = rng.choice(young_indices, size=young_count, replace=False)
        selected = np.concatenate([selected_young, old_indices])
    return rng.permutation(selected).astype(np.int64, copy=False)


def iter_normalized_astro_training_batches(
    parquet_path: str | Path,
    *,
    value_means: Any,
    value_stds: Any,
    uncertainty_stats: dict[str, Any],
    global_feature_stats: dict[str, Any],
    global_batch_size: int,
    theta_columns: list[str] | tuple[str, ...] | None = None,
    observable_columns: list[str] | tuple[str, ...] | None = None,
    batch_rows: int = 65_536,
    seed: int = 0,
    shuffle_row_groups: bool = True,
    shuffle_rows: bool = True,
    include_derived_observables: bool = True,
    dust_column: str | None = "Av_2d_infinity",
    include_detection_global_features: bool = True,
    include_sky_features: bool = False,
    include_source_features: bool = False,
    exclude_global_row_indices: Any = None,
    pad_last_batch: bool = True,
    stratify_logage_batches: bool = False,
    stratified_young_fraction: float | None = None,
    resample_young_fraction: float | None = None,
    source_young_fraction: float | None = None,
    resample_logage_bin_boundaries: Any = None,
    resample_logage_source_fractions: Any = None,
    resample_logage_target_fractions: Any = None,
    min_young_per_batch: int = 0,
    max_stratification_buffer_batches: int = 256,
    young_logage_max: float = DEFAULT_YOUNG_LOGAGE_MAX,
):
    if global_batch_size <= 0:
        raise ValueError("global_batch_size must be positive.")
    if min_young_per_batch < 0:
        raise ValueError("min_young_per_batch must be non-negative.")
    if max_stratification_buffer_batches <= 0:
        raise ValueError("max_stratification_buffer_batches must be positive.")
    value_means = np.asarray(value_means, dtype=np.float32)
    value_stds = np.asarray(value_stds, dtype=np.float32)
    value_stds = np.where(value_stds < 1e-8, 1.0, value_stds)

    setup = _astro_stream_setup(
        parquet_path,
        theta_columns=theta_columns,
        observable_columns=observable_columns,
        include_derived_observables=include_derived_observables,
        dust_column=dust_column,
        include_detection_global_features=include_detection_global_features,
        include_sky_features=include_sky_features,
        include_source_features=include_source_features,
    )
    theta_columns_resolved = list(setup["theta_columns"])
    num_theta = len(theta_columns_resolved)
    logage_idx = theta_columns_resolved.index("logAge") if "logAge" in theta_columns_resolved else None
    if stratify_logage_batches and logage_idx is None:
        raise ValueError("stratify_logage_batches requires 'logAge' in theta_columns.")
    bin_boundaries = validate_logage_bin_boundaries(resample_logage_bin_boundaries)
    if resample_young_fraction is not None and bin_boundaries is not None:
        raise ValueError(
            "resample_young_fraction and resample_logage_bin_boundaries are mutually exclusive."
        )
    if (resample_young_fraction is not None or bin_boundaries is not None) and logage_idx is None:
        raise ValueError("Age resampling requires 'logAge' in theta_columns.")
    resampling = None
    if resample_young_fraction is not None:
        if source_young_fraction is None:
            raise ValueError(
                "source_young_fraction is required when resample_young_fraction is enabled."
            )
        resampling = young_resampling_probabilities(
            source_young_fraction,
            resample_young_fraction,
        )
    age_bin_resampling = None
    age_bin_target_fractions = None
    if bin_boundaries is not None:
        if resample_logage_source_fractions is None or resample_logage_target_fractions is None:
            raise ValueError(
                "Both source and target logAge-bin fractions are required for age-bin resampling."
            )
        age_bin_resampling = age_bin_resampling_probabilities(
            resample_logage_source_fractions,
            resample_logage_target_fractions,
        )
        age_bin_target_fractions = np.asarray(
            age_bin_resampling["target_bin_fractions"],
            dtype=np.float64,
        )
        if age_bin_target_fractions.size != bin_boundaries.size + 1:
            raise ValueError(
                "Age-bin fraction count must equal len(logage_bin_boundaries) + 1."
            )
    if stratified_young_fraction is None:
        stratified_young_fraction = 0.0
    if not 0.0 <= float(stratified_young_fraction) <= 1.0:
        raise ValueError("stratified_young_fraction must be in [0, 1].")

    young_quota_per_batch = global_batch_size * float(stratified_young_fraction)
    young_quota_credit = 0.0
    pending_young_per_batch: int | None = None
    pending_credit_after_batch = 0.0
    max_stratification_buffer_rows = global_batch_size * int(max_stratification_buffer_batches)

    def empty_buffer() -> dict[str, Any]:
        return {"x": [], "node_features": [], "global_features": [], "rows": 0}

    regular_buffer = empty_buffer()
    young_buffer = empty_buffer()
    old_buffer = empty_buffer()
    age_bin_buffers = (
        []
        if age_bin_target_fractions is None
        else [empty_buffer() for _ in range(age_bin_target_fractions.size)]
    )
    age_bin_batch_index = 0
    pending_age_bin_counts: np.ndarray | None = None
    rng = np.random.default_rng(seed)

    def normalize_arrays(
        arrays: dict[str, Any],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        observed_values = arrays["observed_values"].astype(np.float32, copy=False)
        x = ((observed_values - value_means) / value_stds).astype(np.float32, copy=False)[..., None]
        node_features, _ = _build_node_features(
            num_rows=x.shape[0],
            num_theta=int(num_theta),
            observable_flags=arrays["observable_flags"],
            errors=arrays["errors"],
            uncertainty_stats=uncertainty_stats,
        )
        global_features, _ = _normalize_global_features(
            arrays["global_features"],
            list(arrays["global_feature_names"]),
            dust_column=dust_column,
            enabled=True,
            stats=global_feature_stats,
        )
        if logage_idx is None:
            young_mask = np.zeros((x.shape[0],), dtype=bool)
            age_bin_ids = None
        else:
            logage_values = arrays["state_values"][:, logage_idx]
            young_mask = logage_values <= young_logage_max
            age_bin_ids = (
                None
                if bin_boundaries is None
                else assign_logage_bins(logage_values, bin_boundaries)
            )
        return (
            x,
            node_features.astype(np.float32, copy=False),
            global_features.astype(np.float32, copy=False),
            young_mask,
            age_bin_ids,
        )

    def append_to_buffer(buffer: dict[str, Any], x, node_features, global_features) -> None:
        if x.shape[0] == 0:
            return
        buffer["x"].append(x)
        buffer["node_features"].append(node_features)
        buffer["global_features"].append(global_features)
        buffer["rows"] += int(x.shape[0])

    def append_arrays(arrays: dict[str, Any]) -> None:
        x, node_features, global_features, young_mask, age_bin_ids = normalize_arrays(arrays)
        if resampling is not None:
            inclusion_probability = np.where(
                young_mask,
                resampling["young_inclusion_probability"],
                resampling["old_inclusion_probability"],
            )
            keep = rng.random(young_mask.size) < inclusion_probability
            x = x[keep]
            node_features = node_features[keep]
            global_features = global_features[keep]
            young_mask = young_mask[keep]
        if age_bin_resampling is not None:
            if age_bin_ids is None:
                raise ValueError("Internal error: missing logAge-bin assignments.")
            inclusion_probabilities = np.asarray(
                age_bin_resampling["bin_inclusion_probabilities"],
                dtype=np.float64,
            )
            keep = rng.random(age_bin_ids.size) < inclusion_probabilities[age_bin_ids]
            x = x[keep]
            node_features = node_features[keep]
            global_features = global_features[keep]
            young_mask = young_mask[keep]
            age_bin_ids = age_bin_ids[keep]
        if not stratify_logage_batches:
            append_to_buffer(regular_buffer, x, node_features, global_features)
            return
        if age_bin_resampling is not None:
            if age_bin_ids is None:
                raise ValueError("Internal error: missing retained logAge-bin assignments.")
            for bin_id, buffer in enumerate(age_bin_buffers):
                mask = age_bin_ids == bin_id
                append_to_buffer(buffer, x[mask], node_features[mask], global_features[mask])
            return
        append_to_buffer(young_buffer, x[young_mask], node_features[young_mask], global_features[young_mask])
        old_mask = ~young_mask
        append_to_buffer(old_buffer, x[old_mask], node_features[old_mask], global_features[old_mask])

    def take_from_buffer(buffer: dict[str, Any], count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if count <= 0:
            raise ValueError("take_from_buffer requires count > 0.")
        if buffer["rows"] < count:
            raise ValueError("Buffer does not contain enough rows.")
        x = np.concatenate(buffer["x"], axis=0)
        node_features = np.concatenate(buffer["node_features"], axis=0)
        global_features = np.concatenate(buffer["global_features"], axis=0)
        taken = (x[:count], node_features[:count], global_features[:count])
        if x.shape[0] > count:
            buffer["x"] = [x[count:]]
            buffer["node_features"] = [node_features[count:]]
            buffer["global_features"] = [global_features[count:]]
        else:
            buffer["x"] = []
            buffer["node_features"] = []
            buffer["global_features"] = []
        buffer["rows"] = int(x.shape[0] - count)
        return taken

    def pop_regular_batch() -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        if regular_buffer["rows"] < global_batch_size:
            return None
        return take_from_buffer(regular_buffer, global_batch_size)

    def pop_stratified_batch() -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        nonlocal young_quota_credit, pending_young_per_batch, pending_credit_after_batch
        if pending_young_per_batch is None:
            credit = young_quota_credit + young_quota_per_batch
            pending_young_per_batch = min(int(math.floor(credit)), global_batch_size)
            pending_credit_after_batch = credit - pending_young_per_batch
            if (
                min_young_per_batch > 0
                and float(stratified_young_fraction) > 0.0
                and pending_young_per_batch == 0
            ):
                pending_young_per_batch = min(int(min_young_per_batch), global_batch_size)
                pending_credit_after_batch = max(0.0, credit - pending_young_per_batch)

        young_per_batch = min(int(pending_young_per_batch), global_batch_size)
        old_per_batch = global_batch_size - young_per_batch
        if young_per_batch == 0:
            if old_buffer["rows"] < global_batch_size:
                return None
            young_quota_credit = pending_credit_after_batch
            pending_young_per_batch = None
            return take_from_buffer(old_buffer, global_batch_size)
        if young_buffer["rows"] < young_per_batch or old_buffer["rows"] < old_per_batch:
            total_buffered = int(young_buffer["rows"]) + int(old_buffer["rows"])
            if total_buffered < max_stratification_buffer_rows or total_buffered < global_batch_size:
                return None
            young_count = min(int(young_buffer["rows"]), young_per_batch)
            old_count = global_batch_size - young_count
            if int(old_buffer["rows"]) < old_count:
                old_count = min(int(old_buffer["rows"]), old_count)
                young_count = global_batch_size - old_count
            if int(young_buffer["rows"]) < young_count or int(old_buffer["rows"]) < old_count:
                return None
            parts = []
            if young_count:
                parts.append(take_from_buffer(young_buffer, young_count))
            if old_count:
                parts.append(take_from_buffer(old_buffer, old_count))
            young_shortfall = max(0, young_per_batch - young_count)
            young_quota_credit = pending_credit_after_batch + young_shortfall
            pending_young_per_batch = None
            batch = tuple(np.concatenate([part[idx] for part in parts], axis=0) for idx in range(3))
            permutation = rng.permutation(batch[0].shape[0])
            return tuple(part[permutation] for part in batch)
        young = take_from_buffer(young_buffer, young_per_batch)
        old = take_from_buffer(old_buffer, old_per_batch) if old_per_batch else None
        young_quota_credit = pending_credit_after_batch
        pending_young_per_batch = None
        if old is None:
            batch = young
        else:
            batch = tuple(np.concatenate([young[idx], old[idx]], axis=0) for idx in range(3))
        permutation = rng.permutation(batch[0].shape[0])
        return tuple(part[permutation] for part in batch)

    def age_bin_counts_for_batch(batch_index: int) -> np.ndarray:
        if age_bin_target_fractions is None:
            raise ValueError("Internal error: missing age-bin target fractions.")
        cumulative = np.cumsum(age_bin_target_fractions)
        cumulative[-1] = 1.0
        rows_before = int(batch_index) * global_batch_size
        rows_after = rows_before + global_batch_size
        cumulative_before = np.floor(rows_before * cumulative + 1e-10).astype(np.int64)
        cumulative_after = np.floor(rows_after * cumulative + 1e-10).astype(np.int64)
        counts_before = np.diff(np.concatenate(([0], cumulative_before)))
        counts_after = np.diff(np.concatenate(([0], cumulative_after)))
        return counts_after - counts_before

    def pop_age_bin_stratified_batch() -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        nonlocal age_bin_batch_index, pending_age_bin_counts
        if pending_age_bin_counts is None:
            pending_age_bin_counts = age_bin_counts_for_batch(age_bin_batch_index)
        requested = pending_age_bin_counts
        available = np.asarray([buffer["rows"] for buffer in age_bin_buffers], dtype=np.int64)
        if np.all(available >= requested):
            selected_counts = requested.copy()
        else:
            total_buffered = int(available.sum())
            if total_buffered < max_stratification_buffer_rows or total_buffered < global_batch_size:
                return None
            selected_counts = np.minimum(available, requested)
            remaining = int(global_batch_size - selected_counts.sum())
            while remaining:
                spare = available - selected_counts
                bin_id = int(np.argmax(spare))
                if spare[bin_id] <= 0:
                    return None
                add = min(remaining, int(spare[bin_id]))
                selected_counts[bin_id] += add
                remaining -= add

        parts = [
            take_from_buffer(buffer, int(count))
            for buffer, count in zip(age_bin_buffers, selected_counts)
            if count > 0
        ]
        batch = tuple(np.concatenate([part[idx] for part in parts], axis=0) for idx in range(3))
        permutation = rng.permutation(batch[0].shape[0])
        pending_age_bin_counts = None
        age_bin_batch_index += 1
        return tuple(part[permutation] for part in batch)

    def pad_batch(x: np.ndarray, node_features: np.ndarray, global_features: np.ndarray):
        if x.shape[0] == global_batch_size:
            return x, node_features, global_features
        pad_count = global_batch_size - x.shape[0]
        pad_indices = np.arange(pad_count) % x.shape[0]
        return (
            np.concatenate([x, x[pad_indices]], axis=0),
            np.concatenate([node_features, node_features[pad_indices]], axis=0),
            np.concatenate([global_features, global_features[pad_indices]], axis=0),
        )

    def flush_buffer(buffer: dict[str, Any]):
        if not buffer["rows"]:
            return None
        x = np.concatenate(buffer["x"], axis=0)
        node_features = np.concatenate(buffer["node_features"], axis=0)
        global_features = np.concatenate(buffer["global_features"], axis=0)
        return x, node_features, global_features

    def leftover_batches():
        if not pad_last_batch:
            return
        if not stratify_logage_batches:
            values = flush_buffer(regular_buffer)
            if values is not None:
                yield pad_batch(*values)
            return
        if age_bin_resampling is not None:
            parts = [
                part
                for part in (flush_buffer(buffer) for buffer in age_bin_buffers)
                if part is not None
            ]
        else:
            parts = [
                part
                for part in (flush_buffer(young_buffer), flush_buffer(old_buffer))
                if part is not None
            ]
        if not parts:
            return
        x = np.concatenate([part[0] for part in parts], axis=0)
        node_features = np.concatenate([part[1] for part in parts], axis=0)
        global_features = np.concatenate([part[2] for part in parts], axis=0)
        cursor = 0
        while cursor < x.shape[0]:
            stop = min(cursor + global_batch_size, x.shape[0])
            batch = (x[cursor:stop], node_features[cursor:stop], global_features[cursor:stop])
            if batch[0].shape[0] < global_batch_size:
                batch = pad_batch(*batch)
            yield batch
            cursor = stop

    for arrays in iter_astro_record_arrays(
        parquet_path,
        theta_columns=theta_columns,
        observable_columns=observable_columns,
        batch_rows=batch_rows,
        seed=seed,
        shuffle_row_groups=shuffle_row_groups,
        shuffle_rows=shuffle_rows,
        include_derived_observables=include_derived_observables,
        dust_column=dust_column,
        include_detection_global_features=include_detection_global_features,
        include_sky_features=include_sky_features,
        include_source_features=include_source_features,
        exclude_global_row_indices=exclude_global_row_indices,
    ):
        append_arrays(arrays)
        while True:
            if not stratify_logage_batches:
                batch = pop_regular_batch()
            elif age_bin_resampling is not None:
                batch = pop_age_bin_stratified_batch()
            else:
                batch = pop_stratified_batch()
            if batch is None:
                break
            yield batch

    for batch in leftover_batches():
        yield batch
