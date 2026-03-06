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
        "--dcom-max-2d",
        type=float,
        default=15.0,
        help=(
            "Upper d_com cutoff (Angstrom) applied only to 2D maps with d_com "
            "(d_com vs R_AB and d_com vs E_spol). Default: 15.0."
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


def aggregate_values(run_dirs: Iterable[Path]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int]:
    rab_vals: List[np.ndarray] = []
    spol_vals: List[np.ndarray] = []
    dcom_vals: List[np.ndarray] = []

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
        if obs.shape[1] < 4:
            raise ValueError(f"{obs_path} has fewer than 4 columns.")

        # Column numbering requested by user is 1-based:
        # - R_AB in column 10 (index 9)
        # - E_spol_classical in column 3 (index 2)
        # - d_com_classical in column 4 (index 3)
        rab_vals.append(energy[:, 9])
        spol_vals.append(obs[:, 2])
        dcom_vals.append(obs[:, 3])
        runs_used += 1
        energy_rows += energy.shape[0]
        obs_rows += obs.shape[0]

    if runs_used == 0:
        return (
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
    output_dir: Path,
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
    dcom_max_2d: float,
) -> None:
    lines = [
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
        f"n2d_points_dcom_vs_rab {n2d_dcom_vs_rab}",
        f"n2d_points_dcom_vs_espol {n2d_dcom_vs_espol}",
        f"dcom_max_2d {dcom_max_2d}",
        "batch_paths",
    ]
    lines.extend(str(p) for p in batch_dirs)
    (output_dir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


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
    if args.dcom_max_2d <= 0.0:
        raise ValueError("--dcom-max-2d must be > 0.")

    root = args.root.resolve()
    batch_dirs = resolve_batch_paths(root, args.batches)

    if args.output_dir is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = root / f"analysis_raw_classical_{ts}"
    else:
        output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    run_dirs = list(iter_completed_run_dirs(batch_dirs))
    rab, spol, dcom, runs_used, energy_rows, obs_rows = aggregate_values(run_dirs)
    if runs_used == 0:
        raise RuntimeError("No usable completed runs found in the selected batch directories.")

    write_histogram_data(rab, args.bins, output_dir / "hist_rab.dat", "R_AB")
    write_histogram_data(spol, args.bins, output_dir / "hist_espol_classical.dat", "E_spol_classical")
    write_histogram_data(dcom, args.bins, output_dir / "hist_dcom_classical.dat", "d_com_classical")
    rab_x, rab_y, bw_rab = write_kde_data(rab, output_dir / "kde_rab.dat", args.kde_grid_points, args.kde_bandwidth)
    spol_x, spol_y, bw_spol = write_kde_data(
        spol, output_dir / "kde_espol_classical.dat", args.kde_grid_points, args.kde_bandwidth
    )
    dcom_x, dcom_y, bw_dcom = write_kde_data(
        dcom, output_dir / "kde_dcom_classical.dat", args.kde_grid_points, args.kde_bandwidth
    )
    # Apply d_com upper cutoff only to 2D maps involving d_com.
    dcom_mask = dcom <= args.dcom_max_2d
    rab_cut = rab[dcom_mask]
    dcom_cut = dcom[dcom_mask]
    spol_cut = spol[dcom_mask]
    if rab_cut.size == 0 or dcom_cut.size == 0 or spol_cut.size == 0:
        raise RuntimeError(
            "No data left after applying --dcom-max-2d cutoff; increase the cutoff value."
        )

    _, _, _ = write_histogram2d_data(
        rab, spol, args.bins_2d, output_dir / "hist2d_espol_vs_rab.dat", "R_AB", "E_spol_classical"
    )
    _, _, _ = write_histogram2d_data(
        rab_cut, dcom_cut, args.bins_2d, output_dir / "hist2d_dcom_vs_rab.dat", "R_AB", "d_com_classical"
    )
    _, _, _ = write_histogram2d_data(
        spol_cut, dcom_cut, args.bins_2d, output_dir / "hist2d_dcom_vs_espol.dat", "E_spol_classical", "d_com_classical"
    )
    erab_xg, erab_yg, erab_den, bw2d_erab_x, bw2d_erab_y = write_kde2d_data(
        rab, spol, output_dir / "kde2d_espol_vs_rab.dat", args.kde_grid_points_2d, args.kde_bandwidth
    )
    drab_xg, drab_yg, drab_den, bw2d_drab_x, bw2d_drab_y = write_kde2d_data(
        rab_cut, dcom_cut, output_dir / "kde2d_dcom_vs_rab.dat", args.kde_grid_points_2d, args.kde_bandwidth
    )
    desp_xg, desp_yg, desp_den, bw2d_desp_x, bw2d_desp_y = write_kde2d_data(
        spol_cut, dcom_cut, output_dir / "kde2d_dcom_vs_espol.dat", args.kde_grid_points_2d, args.kde_bandwidth
    )

    if not args.no_plots:
        maybe_plot_histograms(
            output_dir,
            rab,
            spol,
            dcom,
            args.bins,
            rab_kde=(rab_x, rab_y),
            spol_kde=(spol_x, spol_y),
            dcom_kde=(dcom_x, dcom_y),
        )
        maybe_plot_2d_hist_and_kde(
            output_dir=output_dir,
            x=rab,
            y=spol,
            bins_2d=args.bins_2d,
            x_grid=erab_xg,
            y_grid=erab_yg,
            kde_density=erab_den,
            x_label="R_AB (Angstrom)",
            y_label="E_spol_classical (e/Angstrom)",
            title="2D Raw Histogram + KDE Contours: E_spol vs R_AB",
            out_name="hist2d_espol_vs_rab.png",
        )
        maybe_plot_2d_hist_and_kde(
            output_dir=output_dir,
            x=rab_cut,
            y=dcom_cut,
            bins_2d=args.bins_2d,
            x_grid=drab_xg,
            y_grid=drab_yg,
            kde_density=drab_den,
            x_label="R_AB (Angstrom)",
            y_label="d_com_classical (Angstrom)",
            title="2D Raw Histogram + KDE Contours: d_com vs R_AB",
            out_name="hist2d_dcom_vs_rab.png",
        )
        maybe_plot_2d_hist_and_kde(
            output_dir=output_dir,
            x=spol_cut,
            y=dcom_cut,
            bins_2d=args.bins_2d,
            x_grid=desp_xg,
            y_grid=desp_yg,
            kde_density=desp_den,
            x_label="E_spol_classical (e/Angstrom)",
            y_label="d_com_classical (Angstrom)",
            title="2D Raw Histogram + KDE Contours: d_com vs E_spol",
            out_name="hist2d_dcom_vs_espol.png",
        )

    stats = AggregationStats(
        batches_used=len(batch_dirs),
        runs_used=runs_used,
        energy_rows=energy_rows,
        observables_rows=obs_rows,
    )
    write_summary(
        output_dir=output_dir,
        stats=stats,
        batch_dirs=batch_dirs,
        bins=args.bins,
        n_rab=rab.size,
        n_spol=spol.size,
        n_dcom=dcom.size,
        bw_rab=bw_rab,
        bw_spol=bw_spol,
        bw_dcom=bw_dcom,
        bw2d_erab_x=bw2d_erab_x,
        bw2d_erab_y=bw2d_erab_y,
        bw2d_drab_x=bw2d_drab_x,
        bw2d_drab_y=bw2d_drab_y,
        bw2d_desp_x=bw2d_desp_x,
        bw2d_desp_y=bw2d_desp_y,
        n2d_dcom_vs_rab=rab_cut.size,
        n2d_dcom_vs_espol=spol_cut.size,
        dcom_max_2d=args.dcom_max_2d,
    )

    print("Raw classical aggregation completed.")
    print(f"Output directory: {output_dir}")
    print(f"Batches used: {len(batch_dirs)}")
    print(f"Completed runs used: {runs_used}")
    print(f"R_AB values: {rab.size}")
    print(f"E_spol_classical values: {spol.size}")
    print(f"d_com_classical values: {dcom.size}")
    print(f"KDE bandwidths: R_AB={bw_rab:.6g}, E_spol={bw_spol:.6g}, d_com={bw_dcom:.6g}")
    print(
        "2D KDE bandwidths: "
        f"(R_AB,E_spol)=({bw2d_erab_x:.6g},{bw2d_erab_y:.6g}) "
        f"(R_AB,d_com)=({bw2d_drab_x:.6g},{bw2d_drab_y:.6g}) "
        f"(E_spol,d_com)=({bw2d_desp_x:.6g},{bw2d_desp_y:.6g})"
    )
    print(f"2D d_com cutoff applied to d_com maps: d_com <= {args.dcom_max_2d:.6g} Angstrom")


if __name__ == "__main__":
    main()
