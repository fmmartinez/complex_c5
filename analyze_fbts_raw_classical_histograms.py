#!/usr/bin/env python3
"""Aggregate completed FBTS ensemble runs and build raw classical histograms.

This tool reads one or more ensemble batch directories and collects:
- R_AB from column 10 of fbts_energy.log
- E_spol_classical from column 3 of fbts_observables.log
- d_com_classical from column 4 of fbts_observables.log

Only runs under each batch's completed/ directory are included.
Histograms are raw (unweighted) counts.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np


@dataclass
class AggregationStats:
    batches_used: int
    runs_used: int
    energy_rows: int
    observables_rows: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate raw classical observables from completed FBTS ensemble runs "
            "and produce histograms."
        )
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("fbts_ensemble_runs"),
        help="Root directory containing ensemble batch directories (default: fbts_ensemble_runs).",
    )
    parser.add_argument(
        "--batches",
        nargs="+",
        required=True,
        help=(
            "One or more batch directories to include. Entries can be names relative to --root "
            "or absolute paths."
        ),
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=120,
        help="Number of histogram bins for each observable (default: 120).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Output directory for histogram data/plots. "
            "Default: <root>/analysis_raw_classical_<timestamp>."
        ),
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip PNG plot generation and write only histogram data files.",
    )
    parser.add_argument(
        "--kde-grid-points",
        type=int,
        default=400,
        help="Number of points in KDE output grids (default: 400).",
    )
    parser.add_argument(
        "--kde-bandwidth",
        type=float,
        default=None,
        help="Gaussian KDE bandwidth (in observable units). Default: Silverman rule.",
    )
    parser.add_argument(
        "--bins-2d",
        type=int,
        default=80,
        help="Number of bins per axis for 2D histograms (default: 80).",
    )
    parser.add_argument(
        "--kde-grid-points-2d",
        type=int,
        default=120,
        help="Number of grid points per axis for 2D KDE outputs (default: 120).",
    )
    parser.add_argument(
        "--dcom-plot-min",
        type=float,
        default=-15.0,
        help=(
            "Lower d_com cutoff (Angstrom) applied to d_com-related hist/KDE plots "
            "(1D d_com, d_com vs R_AB, d_com vs E_spol). Default: -15.0."
        ),
    )
    parser.add_argument(
        "--dcom-plot-max",
        type=float,
        default=15.0,
        help=(
            "Upper d_com cutoff (Angstrom) applied to d_com-related hist/KDE plots "
            "(1D d_com, d_com vs R_AB, d_com vs E_spol). Default: 15.0."
        ),
    )
    parser.add_argument(
        "--rab-plot-min",
        type=float,
        default=-5.0,
        help=(
            "Lower R_AB cutoff (Angstrom) applied to R_AB-related hist/KDE plots "
            "(1D R_AB, E_spol vs R_AB, d_com vs R_AB). Default: -5.0."
        ),
    )
    parser.add_argument(
        "--rab-plot-max",
        type=float,
        default=5.0,
        help=(
            "Upper R_AB cutoff (Angstrom) applied to R_AB-related hist/KDE plots "
            "(1D R_AB, E_spol vs R_AB, d_com vs R_AB). Default: 5.0."
        ),
    )
    return parser.parse_args()


def resolve_batch_paths(root: Path, batch_args: Iterable[str]) -> List[Path]:
    paths: List[Path] = []
    for token in batch_args:
        p = Path(token)
        if not p.is_absolute():
            p = root / p
        p = p.resolve()
        if not p.exists() or not p.is_dir():
            raise FileNotFoundError(f"Batch directory not found: {p}")
        paths.append(p)
    return paths


def iter_completed_run_dirs(batch_dirs: Iterable[Path]) -> Iterable[Path]:
    for batch in batch_dirs:
        completed = batch / "completed"
        if not completed.exists() or not completed.is_dir():
            continue
        for child in sorted(completed.iterdir()):
            if child.is_dir():
                yield child


def read_whitespace_columns(path: Path) -> np.ndarray:
    try:
        data = np.loadtxt(path, skiprows=1)
    except Exception as exc:
        raise ValueError(f"Failed to read data from {path}: {exc}") from exc
    if data.size == 0:
        return np.empty((0, 0), dtype=float)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    return data


def aggregate_values(
    run_dirs: Iterable[Path],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, int]:
    rab_vals: List[np.ndarray] = []
    spol_vals: List[np.ndarray] = []
    dcom_vals: List[np.ndarray] = []
    rab_vals_w: List[np.ndarray] = []
    spol_vals_w: List[np.ndarray] = []
    dcom_vals_w: List[np.ndarray] = []

    runs_used = 0
    energy_rows = 0
    obs_rows = 0

    for run_dir in run_dirs:
        energy_path = run_dir / "fbts_energy.log"
        obs_path = run_dir / "fbts_observables.log"
        if not energy_path.exists() or not obs_path.exists():
            continue

        energy = read_whitespace_columns(energy_path)
        obs = read_whitespace_columns(obs_path)
        if energy.shape[0] == 0 or obs.shape[0] == 0:
            continue
        if energy.shape[1] < 10:
            raise ValueError(f"{energy_path} has fewer than 10 columns.")
        if obs.shape[1] < 7:
            raise ValueError(f"{obs_path} has fewer than 7 columns.")
        if energy.shape[0] != obs.shape[0]:
            raise ValueError(
                f"Row mismatch between {energy_path} and {obs_path}: "
                f"{energy.shape[0]} vs {obs.shape[0]}"
            )

        # Column numbering requested by user is 1-based:
        # - R_AB in column 10 (index 9)
        # - E_spol_classical in column 3 (index 2)
        # - d_com_classical in column 4 (index 3)
        w_re = obs[:, 6]
        rab = energy[:, 9]
        spol = obs[:, 2]
        dcom = obs[:, 3]
        rab_vals.append(rab)
        spol_vals.append(spol)
        dcom_vals.append(dcom)
        rab_vals_w.append(rab * w_re)
        spol_vals_w.append(spol * w_re)
        dcom_vals_w.append(dcom * w_re)
        runs_used += 1
        energy_rows += energy.shape[0]
        obs_rows += obs.shape[0]

    if runs_used == 0:
        return (
            np.array([], dtype=float),
            np.array([], dtype=float),
            np.array([], dtype=float),
            np.array([], dtype=float),
            np.array([], dtype=float),
            np.array([], dtype=float),
            0,
            0,
            0,
        )

    return (
        np.concatenate(rab_vals),
        np.concatenate(spol_vals),
        np.concatenate(dcom_vals),
        np.concatenate(rab_vals_w),
        np.concatenate(spol_vals_w),
        np.concatenate(dcom_vals_w),
        runs_used,
        energy_rows,
        obs_rows,
    )


def write_histogram_data(values: np.ndarray, bins: int, out_path: Path, value_label: str) -> None:
    counts, edges = np.histogram(values, bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    with out_path.open("w", encoding="utf-8") as f:
        f.write(f"bin_left bin_right bin_center count {value_label}\n")
        for i in range(len(counts)):
            f.write(
                f"{edges[i]:.12f} {edges[i+1]:.12f} {centers[i]:.12f} {int(counts[i])} {centers[i]:.12f}\n"
            )


def silverman_bandwidth(values: np.ndarray) -> float:
    n = values.size
    if n < 2:
        return 1e-6
    std = float(np.std(values, ddof=1))
    iqr = float(np.percentile(values, 75.0) - np.percentile(values, 25.0))
    sigma = min(std, iqr / 1.349) if iqr > 0.0 else std
    if sigma <= 0.0:
        return 1e-6
    bw = 0.9 * sigma * (n ** (-1.0 / 5.0))
    return max(bw, 1e-6)


def gaussian_kde_1d(values: np.ndarray, x_grid: np.ndarray, bandwidth: float) -> np.ndarray:
    # f(x) = (1 / (n*h*sqrt(2*pi))) * sum_j exp(-0.5 * ((x-x_j)/h)^2)
    diffs = (x_grid[:, None] - values[None, :]) / bandwidth
    kernel = np.exp(-0.5 * diffs * diffs)
    norm = values.size * bandwidth * np.sqrt(2.0 * np.pi)
    return np.sum(kernel, axis=1) / norm


def write_kde_data(values: np.ndarray, out_path: Path, grid_points: int, bandwidth: float | None) -> Tuple[np.ndarray, np.ndarray, float]:
    vmin = float(np.min(values))
    vmax = float(np.max(values))
    if np.isclose(vmin, vmax):
        pad = 1e-3
        vmin -= pad
        vmax += pad
    span = vmax - vmin
    x_grid = np.linspace(vmin - 0.05 * span, vmax + 0.05 * span, grid_points)
    bw = silverman_bandwidth(values) if bandwidth is None else max(float(bandwidth), 1e-6)
    density = gaussian_kde_1d(values, x_grid, bw)
    with out_path.open("w", encoding="utf-8") as f:
        f.write("x density\n")
        for x, y in zip(x_grid, density):
            f.write(f"{x:.12f} {y:.12f}\n")
    return x_grid, density, bw


def write_histogram2d_data(
    x: np.ndarray,
    y: np.ndarray,
    bins: int,
    out_path: Path,
    x_label: str,
    y_label: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    counts, x_edges, y_edges = np.histogram2d(x, y, bins=bins)
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
    with out_path.open("w", encoding="utf-8") as f:
        f.write(f"x_center y_center count {x_label} {y_label}\n")
        for i, xv in enumerate(x_centers):
            for j, yv in enumerate(y_centers):
                f.write(f"{xv:.12f} {yv:.12f} {int(counts[i, j])} {xv:.12f} {yv:.12f}\n")
    return counts, x_edges, y_edges


def gaussian_kde_2d_diag(
    x: np.ndarray,
    y: np.ndarray,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    bw_x: float,
    bw_y: float,
) -> np.ndarray:
    xx, yy = np.meshgrid(x_grid, y_grid, indexing="xy")
    grid_x = xx.ravel()
    grid_y = yy.ravel()
    density = np.zeros_like(grid_x)
    n = x.size
    # Keep chunk memory bounded for large ensembles.
    chunk_size = max(10, int(4_000_000 / max(1, grid_x.size)))
    norm = n * (2.0 * np.pi) * bw_x * bw_y
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        dx = (grid_x[None, :] - x[start:end, None]) / bw_x
        dy = (grid_y[None, :] - y[start:end, None]) / bw_y
        density += np.sum(np.exp(-0.5 * (dx * dx + dy * dy)), axis=0)
    return (density / norm).reshape(yy.shape)


def write_kde2d_data(
    x: np.ndarray,
    y: np.ndarray,
    out_path: Path,
    grid_points: int,
    bandwidth: float | None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    x_min = float(np.min(x))
    x_max = float(np.max(x))
    y_min = float(np.min(y))
    y_max = float(np.max(y))
    if np.isclose(x_min, x_max):
        x_min -= 1e-3
        x_max += 1e-3
    if np.isclose(y_min, y_max):
        y_min -= 1e-3
        y_max += 1e-3
    x_span = x_max - x_min
    y_span = y_max - y_min
    x_grid = np.linspace(x_min - 0.05 * x_span, x_max + 0.05 * x_span, grid_points)
    y_grid = np.linspace(y_min - 0.05 * y_span, y_max + 0.05 * y_span, grid_points)
    if bandwidth is None:
        bw_x = silverman_bandwidth(x)
        bw_y = silverman_bandwidth(y)
    else:
        bw_x = max(float(bandwidth), 1e-6)
        bw_y = max(float(bandwidth), 1e-6)
    density = gaussian_kde_2d_diag(x, y, x_grid, y_grid, bw_x, bw_y)
    with out_path.open("w", encoding="utf-8") as f:
        f.write("x y density\n")
        for j, yv in enumerate(y_grid):
            for i, xv in enumerate(x_grid):
                f.write(f"{xv:.12f} {yv:.12f} {density[j, i]:.12f}\n")
    return x_grid, y_grid, density, bw_x, bw_y


def maybe_plot_histograms(
    output_dir: Path,
    rab: np.ndarray,
    spol: np.ndarray,
    dcom: np.ndarray,
    bins: int,
    rab_kde: Tuple[np.ndarray, np.ndarray],
    spol_kde: Tuple[np.ndarray, np.ndarray],
    dcom_kde: Tuple[np.ndarray, np.ndarray],
) -> None:
    import matplotlib.pyplot as plt

    plt.figure(figsize=(7, 5))
    plt.hist(rab, bins=bins, density=True, alpha=0.55, label="Histogram")
    plt.plot(rab_kde[0], rab_kde[1], linewidth=2.0, label="KDE")
    plt.xlabel("R_AB (Angstrom)")
    plt.ylabel("Density")
    plt.title("Raw Classical Histogram: R_AB")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "hist_rab.png", dpi=180)
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.hist(spol, bins=bins, density=True, alpha=0.55, label="Histogram")
    plt.plot(spol_kde[0], spol_kde[1], linewidth=2.0, label="KDE")
    plt.xlabel("E_spol_classical (e/Angstrom)")
    plt.ylabel("Density")
    plt.title("Raw Classical Histogram: E_spol_classical")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "hist_espol_classical.png", dpi=180)
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.hist(dcom, bins=bins, density=True, alpha=0.55, label="Histogram")
    plt.plot(dcom_kde[0], dcom_kde[1], linewidth=2.0, label="KDE")
    plt.xlabel("d_com_classical (Angstrom)")
    plt.ylabel("Density")
    plt.title("Raw Classical Histogram: d_com_classical")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "hist_dcom_classical.png", dpi=180)
    plt.close()


def maybe_plot_2d_hist_and_kde(
    output_dir: Path,
    x: np.ndarray,
    y: np.ndarray,
    bins_2d: int,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    kde_density: np.ndarray,
    x_label: str,
    y_label: str,
    title: str,
    out_name: str,
) -> None:
    import matplotlib.pyplot as plt

    plt.figure(figsize=(7.5, 6))
    h = plt.hist2d(x, y, bins=bins_2d, cmap="viridis")
    plt.colorbar(h[3], label="Count")
    xx, yy = np.meshgrid(x_grid, y_grid, indexing="xy")
    plt.contour(xx, yy, kde_density, levels=8, colors="white", linewidths=1.0)
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_dir / out_name, dpi=180)
    plt.close()


def write_summary(
    out_path: Path,
    stats: AggregationStats,
    batch_dirs: List[Path],
    bins: int,
    n_rab: int,
    n_spol: int,
    n_dcom: int,
    bw_rab: float,
    bw_spol: float,
    bw_dcom: float,
    bw2d_erab_x: float,
    bw2d_erab_y: float,
    bw2d_drab_x: float,
    bw2d_drab_y: float,
    bw2d_desp_x: float,
    bw2d_desp_y: float,
    n2d_dcom_vs_rab: int,
    n2d_dcom_vs_espol: int,
    n1d_rab: int,
    n2d_espol_vs_rab: int,
    n1d_dcom: int,
    rab_plot_min: float,
    rab_plot_max: float,
    dcom_plot_min: float,
    dcom_plot_max: float,
    dataset_label: str,
) -> None:
    lines = [
        f"dataset {dataset_label}",
        f"batches_used {stats.batches_used}",
        f"runs_used {stats.runs_used}",
        f"energy_rows {stats.energy_rows}",
        f"observables_rows {stats.observables_rows}",
        f"bins {bins}",
        f"n_rab_values {n_rab}",
        f"n_espol_values {n_spol}",
        f"n_dcom_values {n_dcom}",
        f"kde_bandwidth_rab {bw_rab}",
        f"kde_bandwidth_espol {bw_spol}",
        f"kde_bandwidth_dcom {bw_dcom}",
        f"kde2d_bandwidth_espol_vs_rab_x {bw2d_erab_x}",
        f"kde2d_bandwidth_espol_vs_rab_y {bw2d_erab_y}",
        f"kde2d_bandwidth_dcom_vs_rab_x {bw2d_drab_x}",
        f"kde2d_bandwidth_dcom_vs_rab_y {bw2d_drab_y}",
        f"kde2d_bandwidth_dcom_vs_espol_x {bw2d_desp_x}",
        f"kde2d_bandwidth_dcom_vs_espol_y {bw2d_desp_y}",
        f"n1d_points_rab {n1d_rab}",
        f"n2d_points_espol_vs_rab {n2d_espol_vs_rab}",
        f"n1d_points_dcom {n1d_dcom}",
        f"n2d_points_dcom_vs_rab {n2d_dcom_vs_rab}",
        f"n2d_points_dcom_vs_espol {n2d_dcom_vs_espol}",
        f"rab_plot_min {rab_plot_min}",
        f"rab_plot_max {rab_plot_max}",
        f"dcom_plot_min {dcom_plot_min}",
        f"dcom_plot_max {dcom_plot_max}",
        "batch_paths",
    ]
    lines.extend(str(p) for p in batch_dirs)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.bins <= 0:
        raise ValueError("--bins must be > 0.")
    if args.bins_2d <= 0:
        raise ValueError("--bins-2d must be > 0.")
    if args.kde_grid_points <= 1:
        raise ValueError("--kde-grid-points must be > 1.")
    if args.kde_grid_points_2d <= 1:
        raise ValueError("--kde-grid-points-2d must be > 1.")
    if args.kde_bandwidth is not None and args.kde_bandwidth <= 0.0:
        raise ValueError("--kde-bandwidth must be > 0 when provided.")
    if args.rab_plot_min >= args.rab_plot_max:
        raise ValueError("--rab-plot-min must be < --rab-plot-max.")
    if args.dcom_plot_min >= args.dcom_plot_max:
        raise ValueError("--dcom-plot-min must be < --dcom-plot-max.")

    root = args.root.resolve()
    batch_dirs = resolve_batch_paths(root, args.batches)

    if args.output_dir is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = root / f"analysis_raw_classical_{ts}"
    else:
        output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    run_dirs = list(iter_completed_run_dirs(batch_dirs))
    rab, spol, dcom, rab_w, spol_w, dcom_w, runs_used, energy_rows, obs_rows = aggregate_values(run_dirs)
    if runs_used == 0:
        raise RuntimeError("No usable completed runs found in the selected batch directories.")
    stats = AggregationStats(
        batches_used=len(batch_dirs),
        runs_used=runs_used,
        energy_rows=energy_rows,
        observables_rows=obs_rows,
    )

    datasets = [
        ("raw", rab, spol, dcom),
        ("weighted", rab_w, spol_w, dcom_w),
    ]

    for suffix, rab_s, spol_s, dcom_s in datasets:
        rab_mask_1d = (rab_s >= args.rab_plot_min) & (rab_s <= args.rab_plot_max)
        rab_cut_1d = rab_s[rab_mask_1d]
        if rab_cut_1d.size == 0:
            raise RuntimeError(
                f"No {suffix} R_AB values inside plotting window "
                f"[{args.rab_plot_min}, {args.rab_plot_max}] Angstrom."
            )
        write_histogram_data(rab_cut_1d, args.bins, output_dir / f"hist_rab_{suffix}.dat", f"R_AB_{suffix}")
        write_histogram_data(
            spol_s, args.bins, output_dir / f"hist_espol_classical_{suffix}.dat", f"E_spol_classical_{suffix}"
        )

        dcom_mask = (dcom_s >= args.dcom_plot_min) & (dcom_s <= args.dcom_plot_max)
        dcom_cut = dcom_s[dcom_mask]
        if dcom_cut.size == 0:
            raise RuntimeError(
                f"No {suffix} d_com values inside plotting window "
                f"[{args.dcom_plot_min}, {args.dcom_plot_max}] Angstrom."
            )
        write_histogram_data(
            dcom_cut, args.bins, output_dir / f"hist_dcom_classical_{suffix}.dat", f"d_com_classical_{suffix}"
        )

        rab_x, rab_y, bw_rab = write_kde_data(
            rab_cut_1d, output_dir / f"kde_rab_{suffix}.dat", args.kde_grid_points, args.kde_bandwidth
        )
        spol_x, spol_y, bw_spol = write_kde_data(
            spol_s, output_dir / f"kde_espol_classical_{suffix}.dat", args.kde_grid_points, args.kde_bandwidth
        )
        dcom_x, dcom_y, bw_dcom = write_kde_data(
            dcom_cut, output_dir / f"kde_dcom_classical_{suffix}.dat", args.kde_grid_points, args.kde_bandwidth
        )

        rab_mask_2d = (rab_s >= args.rab_plot_min) & (rab_s <= args.rab_plot_max)
        rab_2d = rab_s[rab_mask_2d]
        spol_for_rab_2d = spol_s[rab_mask_2d]
        if rab_2d.size == 0 or spol_for_rab_2d.size == 0:
            raise RuntimeError(
                f"No {suffix} data left for E_spol vs R_AB after R_AB plotting window "
                f"[{args.rab_plot_min}, {args.rab_plot_max}] Angstrom."
            )

        rab_cut = rab_s[dcom_mask]
        spol_cut = spol_s[dcom_mask]
        if rab_cut.size == 0 or dcom_cut.size == 0 or spol_cut.size == 0:
            raise RuntimeError(
                f"No {suffix} data left after applying d_com plotting window "
                f"[{args.dcom_plot_min}, {args.dcom_plot_max}] Angstrom."
            )
        rab_dcom_mask = (rab_cut >= args.rab_plot_min) & (rab_cut <= args.rab_plot_max)
        rab_cut_rabwin = rab_cut[rab_dcom_mask]
        dcom_cut_rabwin = dcom_cut[rab_dcom_mask]
        if rab_cut_rabwin.size == 0 or dcom_cut_rabwin.size == 0:
            raise RuntimeError(
                f"No {suffix} data left for d_com vs R_AB after combined d_com and R_AB windows."
            )

        write_histogram2d_data(
            rab_2d,
            spol_for_rab_2d,
            args.bins_2d,
            output_dir / f"hist2d_espol_vs_rab_{suffix}.dat",
            f"R_AB_{suffix}",
            f"E_spol_classical_{suffix}",
        )
        write_histogram2d_data(
            rab_cut_rabwin,
            dcom_cut_rabwin,
            args.bins_2d,
            output_dir / f"hist2d_dcom_vs_rab_{suffix}.dat",
            f"R_AB_{suffix}",
            f"d_com_classical_{suffix}",
        )
        write_histogram2d_data(
            spol_cut,
            dcom_cut,
            args.bins_2d,
            output_dir / f"hist2d_dcom_vs_espol_{suffix}.dat",
            f"E_spol_classical_{suffix}",
            f"d_com_classical_{suffix}",
        )
        erab_xg, erab_yg, erab_den, bw2d_erab_x, bw2d_erab_y = write_kde2d_data(
            rab_2d,
            spol_for_rab_2d,
            output_dir / f"kde2d_espol_vs_rab_{suffix}.dat",
            args.kde_grid_points_2d,
            args.kde_bandwidth,
        )
        drab_xg, drab_yg, drab_den, bw2d_drab_x, bw2d_drab_y = write_kde2d_data(
            rab_cut_rabwin,
            dcom_cut_rabwin,
            output_dir / f"kde2d_dcom_vs_rab_{suffix}.dat",
            args.kde_grid_points_2d,
            args.kde_bandwidth,
        )
        desp_xg, desp_yg, desp_den, bw2d_desp_x, bw2d_desp_y = write_kde2d_data(
            spol_cut,
            dcom_cut,
            output_dir / f"kde2d_dcom_vs_espol_{suffix}.dat",
            args.kde_grid_points_2d,
            args.kde_bandwidth,
        )

        if not args.no_plots:
            maybe_plot_histograms(
                output_dir,
                rab_cut_1d,
                spol_s,
                dcom_cut,
                args.bins,
                rab_kde=(rab_x, rab_y),
                spol_kde=(spol_x, spol_y),
                dcom_kde=(dcom_x, dcom_y),
            )
            (output_dir / "hist_rab.png").rename(output_dir / f"hist_rab_{suffix}.png")
            (output_dir / "hist_espol_classical.png").rename(output_dir / f"hist_espol_classical_{suffix}.png")
            (output_dir / "hist_dcom_classical.png").rename(output_dir / f"hist_dcom_classical_{suffix}.png")

            maybe_plot_2d_hist_and_kde(
                output_dir=output_dir,
                x=rab_2d,
                y=spol_for_rab_2d,
                bins_2d=args.bins_2d,
                x_grid=erab_xg,
                y_grid=erab_yg,
                kde_density=erab_den,
                x_label=f"R_AB_{suffix}",
                y_label=f"E_spol_classical_{suffix}",
                title=f"2D Histogram + KDE Contours ({suffix}): E_spol vs R_AB",
                out_name=f"hist2d_espol_vs_rab_{suffix}.png",
            )
            maybe_plot_2d_hist_and_kde(
                output_dir=output_dir,
                x=rab_cut_rabwin,
                y=dcom_cut_rabwin,
                bins_2d=args.bins_2d,
                x_grid=drab_xg,
                y_grid=drab_yg,
                kde_density=drab_den,
                x_label=f"R_AB_{suffix}",
                y_label=f"d_com_classical_{suffix}",
                title=f"2D Histogram + KDE Contours ({suffix}): d_com vs R_AB",
                out_name=f"hist2d_dcom_vs_rab_{suffix}.png",
            )
            maybe_plot_2d_hist_and_kde(
                output_dir=output_dir,
                x=spol_cut,
                y=dcom_cut,
                bins_2d=args.bins_2d,
                x_grid=desp_xg,
                y_grid=desp_yg,
                kde_density=desp_den,
                x_label=f"E_spol_classical_{suffix}",
                y_label=f"d_com_classical_{suffix}",
                title=f"2D Histogram + KDE Contours ({suffix}): d_com vs E_spol",
                out_name=f"hist2d_dcom_vs_espol_{suffix}.png",
            )

        write_summary(
            out_path=output_dir / f"summary_{suffix}.txt",
            stats=stats,
            batch_dirs=batch_dirs,
            bins=args.bins,
            n_rab=rab_s.size,
            n_spol=spol_s.size,
            n_dcom=dcom_s.size,
            bw_rab=bw_rab,
            bw_spol=bw_spol,
            bw_dcom=bw_dcom,
            bw2d_erab_x=bw2d_erab_x,
            bw2d_erab_y=bw2d_erab_y,
            bw2d_drab_x=bw2d_drab_x,
            bw2d_drab_y=bw2d_drab_y,
            bw2d_desp_x=bw2d_desp_x,
            bw2d_desp_y=bw2d_desp_y,
            n2d_dcom_vs_rab=rab_cut_rabwin.size,
            n2d_dcom_vs_espol=spol_cut.size,
            n1d_rab=rab_cut_1d.size,
            n2d_espol_vs_rab=rab_2d.size,
            n1d_dcom=dcom_cut.size,
            rab_plot_min=args.rab_plot_min,
            rab_plot_max=args.rab_plot_max,
            dcom_plot_min=args.dcom_plot_min,
            dcom_plot_max=args.dcom_plot_max,
            dataset_label=suffix,
        )

    print("Raw + weighted classical aggregation completed.")
    print(f"Output directory: {output_dir}")
    print(f"Batches used: {len(batch_dirs)}")
    print(f"Completed runs used: {runs_used}")
    print(f"R_AB values (raw): {rab.size}")
    print(f"E_spol_classical values (raw): {spol.size}")
    print(f"d_com_classical values (raw): {dcom.size}")
    print(f"R_AB values (weighted): {rab_w.size}")
    print(f"E_spol_classical values (weighted): {spol_w.size}")
    print(f"d_com_classical values (weighted): {dcom_w.size}")
    print(
        "R_AB plotting window applied to R_AB-related outputs (both datasets): "
        f"{args.rab_plot_min:.6g} <= R_AB <= {args.rab_plot_max:.6g} Angstrom"
    )
    print(
        "d_com plotting window applied to d_com-related outputs (both datasets): "
        f"{args.dcom_plot_min:.6g} <= d_com <= {args.dcom_plot_max:.6g} Angstrom"
    )


if __name__ == "__main__":
    main()
