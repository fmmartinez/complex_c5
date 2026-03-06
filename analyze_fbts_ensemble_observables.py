#!/usr/bin/env python3
"""Compute FBTS ensemble-averaged time evolution for classical observables.

For each completed trajectory and each time point t:
- O(t) in {R_AB, E_spol_classical, d_com_classical}
- I_re(t) = weighted_fbts_identity_estimator_re (observables col 7)
- I_im(t) = weighted_fbts_identity_estimator_im (observables col 8)

The script computes two ensemble forms:
1) avg_by_N: (1/N) * sum_i O_i(t) * I_re_i(t)
2) avg_by_I: sum_i O_i(t) * I_re_i(t) / sum_i I_re_i(t)

It also reports the mean weighted estimator as complex:
I_mean(t) = (1/N) * sum_i [I_re_i(t) + i I_im_i(t)].
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np


@dataclass
class RunSeries:
    time_tokens: List[str]
    time_fs: np.ndarray
    rab: np.ndarray
    espol: np.ndarray
    dcom: np.ndarray
    i_re: np.ndarray
    i_im: np.ndarray
    pop_headers: List[str]
    pops: np.ndarray
    run_dir: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate completed FBTS runs and compute ensemble-averaged "
            "time evolution for R_AB, E_spol_classical, and d_com_classical."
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
        "--output",
        type=Path,
        default=Path("fbts_ensemble_observable.log"),
        help="Output log path (default: fbts_ensemble_observable.log).",
    )
    return parser.parse_args()


def resolve_batch_paths(root: Path, batch_args: Iterable[str]) -> List[Path]:
    out: List[Path] = []
    for token in batch_args:
        p = Path(token)
        if not p.is_absolute():
            p = root / p
        p = p.resolve()
        if not p.exists() or not p.is_dir():
            raise FileNotFoundError(f"Batch directory not found: {p}")
        out.append(p)
    return out


def iter_completed_run_dirs(batch_dirs: Iterable[Path]) -> Iterable[Path]:
    for batch in batch_dirs:
        completed = batch / "completed"
        if not completed.exists() or not completed.is_dir():
            continue
        for run_dir in sorted(completed.iterdir()):
            if run_dir.is_dir():
                yield run_dir


def load_log_lines(path: Path) -> Tuple[List[str], List[List[str]]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError(f"Empty log file: {path}")
    header = lines[0].split()
    rows = [line.split() for line in lines[1:] if line.strip()]
    return header, rows


def header_index_map(header: List[str]) -> Dict[str, int]:
    return {name: i for i, name in enumerate(header)}


def parse_run_series(run_dir: Path) -> RunSeries:
    energy_path = run_dir / "fbts_energy.log"
    obs_path = run_dir / "fbts_observables.log"
    pop_path = run_dir / "fbts_populations.log"
    if not energy_path.exists() or not obs_path.exists() or not pop_path.exists():
        raise FileNotFoundError(f"Missing required log(s) in {run_dir}")

    h_e, rows_e = load_log_lines(energy_path)
    h_o, rows_o = load_log_lines(obs_path)
    h_p, rows_p = load_log_lines(pop_path)
    if len(rows_e) == 0 or len(rows_o) == 0:
        raise ValueError(f"No data rows in {run_dir}")
    if len(rows_p) == 0:
        raise ValueError(f"No population data rows in {run_dir}")

    ie = header_index_map(h_e)
    io = header_index_map(h_o)
    ip = header_index_map(h_p)
    for k in ("time_fs", "R_AB"):
        if k not in ie:
            raise ValueError(f"{energy_path} missing column '{k}'")
    for k in (
        "time_fs",
        "E_spol_classical",
        "d_com_classical",
        "weighted_fbts_identity_estimator_re",
        "weighted_fbts_identity_estimator_im",
    ):
        if k not in io:
            raise ValueError(f"{obs_path} missing column '{k}'")
    if "time_fs" not in ip:
        raise ValueError(f"{pop_path} missing column 'time_fs'")

    # Strict alignment by exact time token string.
    e_time = [row[ie["time_fs"]] for row in rows_e]
    o_time = [row[io["time_fs"]] for row in rows_o]
    p_time = [row[ip["time_fs"]] for row in rows_p]
    if e_time != o_time or e_time != p_time:
        raise ValueError(
            f"Strict time alignment failed inside run {run_dir}: "
            f"time_fs differs among energy/observables/populations logs."
        )

    time_tokens = e_time
    time_fs = np.asarray([float(t) for t in time_tokens], dtype=float)
    rab = np.asarray([float(row[ie["R_AB"]]) for row in rows_e], dtype=float)
    espol = np.asarray([float(row[io["E_spol_classical"]]) for row in rows_o], dtype=float)
    dcom = np.asarray([float(row[io["d_com_classical"]]) for row in rows_o], dtype=float)
    i_re = np.asarray([float(row[io["weighted_fbts_identity_estimator_re"]]) for row in rows_o], dtype=float)
    i_im = np.asarray([float(row[io["weighted_fbts_identity_estimator_im"]]) for row in rows_o], dtype=float)
    pop_headers = [h for h in h_p if h not in {"step", "time_fs"}]
    if len(pop_headers) == 0:
        raise ValueError(f"{pop_path} has no population columns beyond step/time_fs.")
    pop_col_idx = [ip[h] for h in pop_headers]
    pops = np.asarray([[float(row[j]) for j in pop_col_idx] for row in rows_p], dtype=float)

    return RunSeries(
        time_tokens=time_tokens,
        time_fs=time_fs,
        rab=rab,
        espol=espol,
        dcom=dcom,
        i_re=i_re,
        i_im=i_im,
        pop_headers=pop_headers,
        pops=pops,
        run_dir=run_dir,
    )


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    batch_dirs = resolve_batch_paths(root, args.batches)

    runs = [parse_run_series(p) for p in iter_completed_run_dirs(batch_dirs)]
    if not runs:
        raise RuntimeError("No usable completed runs found in selected batches.")

    # Strict alignment across trajectories by exact time token sequence.
    ref_tokens = runs[0].time_tokens
    ref_pop_headers = runs[0].pop_headers
    for run in runs[1:]:
        if run.time_tokens != ref_tokens:
            raise ValueError(
                f"Strict time alignment across runs failed. Offending run: {run.run_dir}"
            )
        if run.pop_headers != ref_pop_headers:
            raise ValueError(
                f"Population-column mismatch across runs. Offending run: {run.run_dir}"
            )

    n_runs = len(runs)
    time_fs = runs[0].time_fs

    rab_stack = np.stack([r.rab for r in runs], axis=0)
    espol_stack = np.stack([r.espol for r in runs], axis=0)
    dcom_stack = np.stack([r.dcom for r in runs], axis=0)
    i_re_stack = np.stack([r.i_re for r in runs], axis=0)
    i_im_stack = np.stack([r.i_im for r in runs], axis=0)
    pop_stack = np.stack([r.pops for r in runs], axis=0)  # shape: (N_runs, T, N_pop_cols)

    sum_i_re = np.sum(i_re_stack, axis=0)
    mean_i_re = sum_i_re / n_runs
    mean_i_im = np.sum(i_im_stack, axis=0) / n_runs
    pop_avg_by_n = np.mean(pop_stack, axis=0)  # shape: (T, N_pop_cols)

    sum_rab_oi = np.sum(rab_stack * i_re_stack, axis=0)
    sum_espol_oi = np.sum(espol_stack * i_re_stack, axis=0)
    sum_dcom_oi = np.sum(dcom_stack * i_re_stack, axis=0)

    # Form 1: 1/N * sum_i O_i(t) * I_i(t)
    rab_avg_by_n = sum_rab_oi / n_runs
    espol_avg_by_n = sum_espol_oi / n_runs
    dcom_avg_by_n = sum_dcom_oi / n_runs

    # Form 2: sum_i O_i(t)*I_i(t) / sum_i I_i(t), with safe denominator handling.
    eps = 1e-14
    denom_safe = np.where(np.abs(sum_i_re) > eps, sum_i_re, np.nan)
    rab_avg_by_i = sum_rab_oi / denom_safe
    espol_avg_by_i = sum_espol_oi / denom_safe
    dcom_avg_by_i = sum_dcom_oi / denom_safe

    out_path = args.output.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        pop_header_str = " ".join([f"{h}_avg_by_N" for h in ref_pop_headers])
        f.write(
            "time_fs "
            "R_AB_avg_by_N E_spol_avg_by_N d_com_avg_by_N "
            "R_AB_avg_by_I E_spol_avg_by_I d_com_avg_by_I "
            "I_mean_re I_mean_im N_runs "
            f"{pop_header_str}\n"
        )
        for i in range(time_fs.size):
            pop_vals = " ".join(f"{v:.12f}" for v in pop_avg_by_n[i, :])
            f.write(
                f"{time_fs[i]:.6f} "
                f"{rab_avg_by_n[i]:.12f} {espol_avg_by_n[i]:.12f} {dcom_avg_by_n[i]:.12f} "
                f"{rab_avg_by_i[i]:.12f} {espol_avg_by_i[i]:.12f} {dcom_avg_by_i[i]:.12f} "
                f"{mean_i_re[i]:.12f} {mean_i_im[i]:.12f} {n_runs} {pop_vals}\n"
            )

    print("FBTS ensemble observable aggregation completed.")
    print(f"Output: {out_path}")
    print(f"Batches used: {len(batch_dirs)}")
    print(f"Completed runs used: {n_runs}")
    print(f"Time points: {time_fs.size}")


if __name__ == "__main__":
    main()
