#!/usr/bin/env python3
"""Run scaffold for mixed quantum-classical FBTS dynamics.

Current scope:
- Read classical initial state from restart snapshot JSON (excluding proton site).
- Read diabatic model data from diabatic matrices JSON.
- Keep runtime controls (steps, dt, etc.) on CLI.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

COULOMB_KCAL_MOL_ANG_E2 = 332.063713299
HBAR_J_S = 1.054571817e-34
AVOGADRO = 6.02214076e23
KCAL_PER_J = 1.0 / 4184.0
HBAR_KCAL_MOL_PS = HBAR_J_S * AVOGADRO * KCAL_PER_J * 1.0e12

CHARGE = {"C1": +0.25, "C2": -0.25, "A": -0.5, "B": 0.0, "H": +0.5}

POLARIZATION = {
    "Q_A_cov": -0.5,
    "Q_H_cov": +0.5,
    "Q_B_cov": 0.0,
    "Q_A_ion": -1.0,
    "Q_H_ion": +0.5,
    "Q_B_ion": +0.5,
    "r0": 1.43,
    "l": 0.125,
}

SIGMA_SOLVENT = {"C1": 3.774, "C2": 3.481}
EPSILON_SOLVENT = {"C1": 0.238, "C2": 0.415}

LJ_PARAMS: Dict[Tuple[str, str], Tuple[float, float]] = {
    ("A", "C1"): (3.5, 0.3974),
    ("A", "C2"): (3.5, 0.3974),
    ("B", "C1"): (3.5, 0.3974),
    ("B", "C2"): (3.5, 0.3974),
}


@dataclass
class Site:
    molecule_id: int
    site_type: str
    label: str
    mass_amu: float
    position_angstrom: List[float]
    velocity_ang_fs: List[float]


@dataclass
class DiabaticPoint:
    r_ab: float
    n_states: int
    h_diabatic: List[List[float]]
    diabatic_states_grid: List[List[float]]


@dataclass
class DiabaticModel:
    n_states: int
    r_values: List[float]
    r_ah_grid: List[float]
    r_ah_weights: List[float]
    points: List[DiabaticPoint]


@dataclass
class DiabaticSplineData:
    r_values: np.ndarray
    h_values: np.ndarray
    h_y2: np.ndarray
    lambda_values: np.ndarray
    lambda_y2: np.ndarray
    r_ah_grid: np.ndarray
    r_ah_weights: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Initialize FBTS mixed quantum-classical simulation from JSON inputs.")
    parser.add_argument(
        "--restart-input",
        type=Path,
        default=Path("restart_snapshot.json"),
        help="Classical restart snapshot JSON path (default: restart_snapshot.json).",
    )
    parser.add_argument(
        "--diabatic-json",
        type=Path,
        default=Path("diabatic_matrices.json"),
        help="Diabatic model JSON path (default: diabatic_matrices.json).",
    )

    # Runtime controls remain CLI-controlled (not taken from restart metadata).
    parser.add_argument("--steps", type=int, default=1000, help="Number of FBTS integration steps (default: 1000).")
    parser.add_argument("--dt-fs", type=float, default=0.5, help="FBTS time step in fs (default: 0.5).")
    parser.add_argument(
        "--write-frequency",
        type=int,
        default=100,
        help="Write/log stride in integration steps (default: 100).",
    )
    parser.add_argument(
        "--h-eff-log",
        type=Path,
        default=Path("fbts_effective_hamiltonian.log"),
        help="Effective Hamiltonian log output path (default: fbts_effective_hamiltonian.log).",
    )
    parser.add_argument(
        "--coherent-vars-log",
        type=Path,
        default=Path("fbts_coherent_state_vars.log"),
        help="Coherent-state variable log output path (default: fbts_coherent_state_vars.log).",
    )
    parser.add_argument(
        "--coherent-seed",
        type=int,
        default=None,
        help="RNG seed for coherent-state variable sampling (default: random entropy).",
    )
    parser.add_argument(
        "--traceless-diabatic",
        action="store_true",
        help="Use traceless transformed diabatic matrix as Hamiltonian base before adding coupling.",
    )
    return parser.parse_args()


def _require_key(data: Dict[str, Any], key: str, context: str) -> Any:
    if key not in data:
        raise ValueError(f"Missing required key '{key}' in {context}.")
    return data[key]


def load_restart_snapshot(path: Path) -> Tuple[List[Site], int]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    n_solvent_molecules = int(_require_key(payload, "n_solvent_molecules", f"restart file {path}"))
    raw_sites = _require_key(payload, "sites", f"restart file {path}")
    if not isinstance(raw_sites, list) or len(raw_sites) == 0:
        raise ValueError(f"'sites' must be a non-empty list in restart file {path}.")

    sites: List[Site] = []
    for i, record in enumerate(raw_sites):
        context = f"restart file {path}, sites[{i}]"
        site_type = str(_require_key(record, "site_type", context))
        if site_type == "H":
            # Proton is treated quantum mechanically in FBTS, so skip classical loading.
            continue
        sites.append(
            Site(
                molecule_id=int(_require_key(record, "molecule_id", context)),
                site_type=site_type,
                label=str(_require_key(record, "label", context)),
                mass_amu=float(_require_key(record, "mass_amu", context)),
                position_angstrom=[float(v) for v in _require_key(record, "position_angstrom", context)],
                velocity_ang_fs=[float(v) for v in _require_key(record, "velocity_ang_fs", context)],
            )
        )

    for i, site in enumerate(sites):
        if len(site.position_angstrom) != 3:
            raise ValueError(f"sites[{i}].position_angstrom must have length 3.")
        if len(site.velocity_ang_fs) != 3:
            raise ValueError(f"sites[{i}].velocity_ang_fs must have length 3.")

    return sites, n_solvent_molecules


def load_diabatic_model(path: Path) -> DiabaticModel:
    payload = json.loads(path.read_text(encoding="utf-8"))
    n_states = int(_require_key(payload, "n_eigen", f"diabatic file {path}"))
    raw_r_values = _require_key(payload, "processed_R", f"diabatic file {path}")
    raw_results = _require_key(payload, "results", f"diabatic file {path}")
    input_file = Path(str(_require_key(payload, "input_file", f"diabatic file {path}")))
    if not input_file.is_absolute():
        input_file = path.parent / input_file
    adiabatic_payload = json.loads(input_file.read_text(encoding="utf-8"))
    adiabatic_grid = _require_key(adiabatic_payload, "grid", f"adiabatic file {input_file}")
    r_ah_grid = [float(v) for v in _require_key(adiabatic_grid, "values", f"adiabatic file {input_file}")]

    if not isinstance(raw_r_values, list) or len(raw_r_values) == 0:
        raise ValueError(f"'processed_R' must be a non-empty list in diabatic file {path}.")
    if not isinstance(raw_results, list) or len(raw_results) == 0:
        raise ValueError(f"'results' must be a non-empty list in diabatic file {path}.")

    points: List[DiabaticPoint] = []
    for i, record in enumerate(raw_results):
        context = f"diabatic file {path}, results[{i}]"
        rec_n = int(_require_key(record, "n_eigen", context))
        if rec_n != n_states:
            raise ValueError(f"Inconsistent n_eigen in {context}: expected {n_states}, got {rec_n}.")

        r_ab = float(_require_key(record, "R", context))
        h_dia = _require_key(record, "hamiltonian_reduced_diabatic", context)
        psi_dia = _require_key(record, "r_diagonalized_eigenstates_grid", context)

        if len(h_dia) != n_states or any(len(row) != n_states for row in h_dia):
            raise ValueError(f"{context}.hamiltonian_reduced_diabatic must be {n_states}x{n_states}.")
        if len(psi_dia) != n_states:
            raise ValueError(f"{context}.r_diagonalized_eigenstates_grid must have {n_states} states.")

        points.append(
            DiabaticPoint(
                r_ab=r_ab,
                n_states=n_states,
                h_diabatic=[[float(v) for v in row] for row in h_dia],
                diabatic_states_grid=[[float(v) for v in row] for row in psi_dia],
            )
        )

    r_values = [float(v) for v in raw_r_values]
    if len(points) != len(r_values):
        raise ValueError(
            f"Mismatch in diabatic file {path}: len(processed_R)={len(r_values)} but len(results)={len(points)}."
        )

    # Ensure result ordering is aligned with R grid.
    for i, point in enumerate(points):
        if abs(point.r_ab - r_values[i]) > 1e-10:
            raise ValueError(
                f"R ordering mismatch in diabatic file {path} at index {i}: "
                f"processed_R={r_values[i]} vs results[{i}].R={point.r_ab}."
            )

    n_grid = len(r_ah_grid)
    if n_grid < 2:
        raise ValueError(f"Need at least 2 r_AH grid points in adiabatic file {input_file}.")
    dr = r_ah_grid[1] - r_ah_grid[0]
    for i in range(1, n_grid):
        if abs((r_ah_grid[i] - r_ah_grid[i - 1]) - dr) > 1e-10:
            raise ValueError("Non-uniform r_AH grid spacing is not supported.")
    weights = [dr] * n_grid
    weights[0] *= 0.5
    weights[-1] *= 0.5

    return DiabaticModel(n_states=n_states, r_values=r_values, r_ah_grid=r_ah_grid, r_ah_weights=weights, points=points)


def infer_diabatic_grid_size(model: DiabaticModel) -> int:
    n_grid = len(model.points[0].diabatic_states_grid[0])
    for i, point in enumerate(model.points):
        for j, state_vals in enumerate(point.diabatic_states_grid):
            if len(state_vals) != n_grid:
                raise ValueError(
                    f"Inconsistent diabatic grid size at point {i}, state {j}: "
                    f"expected {n_grid}, got {len(state_vals)}."
                )
    return n_grid


def norm3(v: List[float]) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def get_lj_params(site_type_i: str, site_type_j: str) -> Tuple[float, float] | None:
    a, b = sorted((site_type_i, site_type_j))
    if a in {"C1", "C2"} and b in {"C1", "C2"}:
        sigma_ij = 0.5 * (SIGMA_SOLVENT[a] + SIGMA_SOLVENT[b])
        epsilon_ij = math.sqrt(EPSILON_SOLVENT[a] * EPSILON_SOLVENT[b])
        return sigma_ij, epsilon_ij
    return LJ_PARAMS.get((a, b))


def kinetic_energy_classical_kcal_mol(sites: List[Site]) -> float:
    ke = 0.0
    for site in sites:
        vx, vy, vz = site.velocity_ang_fs
        ke += 0.5 * site.mass_amu * (vx * vx + vy * vy + vz * vz)
    return ke * 2390.05736055072


def classical_potential_kcal_mol(sites: List[Site], n_solvent_molecules: int) -> float:
    potential = 0.0
    n_sites = len(sites)
    for i in range(n_sites):
        si = sites[i]
        xi, yi, zi = si.position_angstrom
        for j in range(i + 1, n_sites):
            sj = sites[j]
            is_solvent_pair = si.molecule_id < n_solvent_molecules and sj.molecule_id < n_solvent_molecules
            if is_solvent_pair and si.molecule_id == sj.molecule_id:
                continue

            dx = xi - sj.position_angstrom[0]
            dy = yi - sj.position_angstrom[1]
            dz = zi - sj.position_angstrom[2]
            r2 = dx * dx + dy * dy + dz * dz
            r = math.sqrt(max(r2, 1e-16))
            inv_r = 1.0 / r

            lj_params = get_lj_params(si.site_type, sj.site_type)
            if lj_params is not None:
                sigma_ij, epsilon_ij = lj_params
                sr = sigma_ij * inv_r
                sr2 = sr * sr
                sr6 = sr2 * sr2 * sr2
                sr12 = sr6 * sr6
                potential += 4.0 * epsilon_ij * (sr12 - sr6)

            # Classical electrostatics only for solvent-solvent in FBTS split.
            if si.site_type in {"C1", "C2"} and sj.site_type in {"C1", "C2"}:
                qi = CHARGE[si.site_type]
                qj = CHARGE[sj.site_type]
                potential += COULOMB_KCAL_MOL_ANG_E2 * qi * qj * inv_r

    return potential


def polarization_switch(r_ah: float) -> float:
    dr = r_ah - POLARIZATION["r0"]
    l = POLARIZATION["l"]
    denom = math.sqrt(dr * dr + l * l)
    return 0.5 * (1.0 + dr / denom)


def polarized_charges_from_r_ah(r_ah: float) -> Tuple[float, float, float]:
    f = polarization_switch(r_ah)
    q_a = (1.0 - f) * POLARIZATION["Q_A_cov"] + f * POLARIZATION["Q_A_ion"]
    q_h = (1.0 - f) * POLARIZATION["Q_H_cov"] + f * POLARIZATION["Q_H_ion"]
    q_b = (1.0 - f) * POLARIZATION["Q_B_cov"] + f * POLARIZATION["Q_B_ion"]
    return q_a, q_h, q_b


def _find_indices_ab(sites: List[Site]) -> Tuple[int, int]:
    idx_a = idx_b = -1
    for i, site in enumerate(sites):
        if site.site_type == "A":
            idx_a = i
        elif site.site_type == "B":
            idx_b = i
    if idx_a < 0 or idx_b < 0:
        raise ValueError("Could not find both A and B sites in classical state.")
    return idx_a, idx_b


def _natural_cubic_second_derivatives(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    n = x.shape[0]
    y2 = np.zeros(n, dtype=float)
    if n <= 2:
        return y2
    u = np.zeros(n - 1, dtype=float)
    for i in range(1, n - 1):
        sig = (x[i] - x[i - 1]) / (x[i + 1] - x[i - 1])
        p = sig * y2[i - 1] + 2.0
        y2[i] = (sig - 1.0) / p
        dd = (y[i + 1] - y[i]) / (x[i + 1] - x[i]) - (y[i] - y[i - 1]) / (x[i] - x[i - 1])
        u[i] = (6.0 * dd / (x[i + 1] - x[i - 1]) - sig * u[i - 1]) / p
    for k in range(n - 2, -1, -1):
        y2[k] = y2[k] * y2[k + 1] + u[k]
    return y2


def _spline_second_axis0(values: np.ndarray, x: np.ndarray) -> np.ndarray:
    y2 = np.zeros_like(values)
    tail_shape = values.shape[1:]
    for idx in np.ndindex(tail_shape):
        y2[(slice(None),) + idx] = _natural_cubic_second_derivatives(x, values[(slice(None),) + idx])
    return y2


def _spline_eval_clamped(x: np.ndarray, y: np.ndarray, y2: np.ndarray, xq: float) -> Tuple[np.ndarray, bool]:
    clamped = False
    if xq <= x[0]:
        x_eval = x[0]
        clamped = xq < x[0]
    elif xq >= x[-1]:
        x_eval = x[-1]
        clamped = xq > x[-1]
    else:
        x_eval = xq

    if x_eval == x[0]:
        return np.array(y[0], copy=True), clamped
    if x_eval == x[-1]:
        return np.array(y[-1], copy=True), clamped

    khi = int(np.searchsorted(x, x_eval))
    klo = khi - 1
    h = x[khi] - x[klo]
    a = (x[khi] - x_eval) / h
    b = (x_eval - x[klo]) / h
    value = (
        a * y[klo]
        + b * y[khi]
        + ((a * a * a - a) * y2[klo] + (b * b * b - b) * y2[khi]) * (h * h / 6.0)
    )
    return value, clamped


def build_diabatic_spline_data(model: DiabaticModel) -> DiabaticSplineData:
    r_values = np.asarray(model.r_values, dtype=float)
    n_r = len(model.points)
    n_states = model.n_states
    n_grid = len(model.r_ah_grid)

    h_values = np.zeros((n_r, n_states, n_states), dtype=float)
    lambda_values = np.zeros((n_r, n_states, n_grid), dtype=float)
    for ir, point in enumerate(model.points):
        h_values[ir] = np.asarray(point.h_diabatic, dtype=float)
        lambda_values[ir] = np.asarray(point.diabatic_states_grid, dtype=float)

    h_y2 = _spline_second_axis0(h_values, r_values)
    lambda_y2 = _spline_second_axis0(lambda_values, r_values)

    return DiabaticSplineData(
        r_values=r_values,
        h_values=h_values,
        h_y2=h_y2,
        lambda_values=lambda_values,
        lambda_y2=lambda_y2,
        r_ah_grid=np.asarray(model.r_ah_grid, dtype=float),
        r_ah_weights=np.asarray(model.r_ah_weights, dtype=float),
    )


def interpolate_diabatic_at_r_ab(spline: DiabaticSplineData, r_ab: float) -> Tuple[np.ndarray, np.ndarray, bool]:
    h_interp, clamped_h = _spline_eval_clamped(spline.r_values, spline.h_values, spline.h_y2, r_ab)
    lam_interp, clamped_l = _spline_eval_clamped(spline.r_values, spline.lambda_values, spline.lambda_y2, r_ab)
    h_interp = 0.5 * (h_interp + h_interp.T)
    return h_interp, lam_interp, (clamped_h or clamped_l)


def build_v_coupling_grid_kcal_mol(
    sites: List[Site], n_solvent_molecules: int, r_ah_grid: np.ndarray
) -> Tuple[np.ndarray, float]:
    idx_a, idx_b = _find_indices_ab(sites)
    ra = sites[idx_a].position_angstrom
    rb = sites[idx_b].position_angstrom
    ab = [rb[0] - ra[0], rb[1] - ra[1], rb[2] - ra[2]]
    r_ab = norm3(ab)
    if r_ab < 1e-12:
        raise ValueError("R_AB is too small for proton-axis construction.")
    u_ab = [ab[0] / r_ab, ab[1] / r_ab, ab[2] / r_ab]

    solvent_sites = [s for s in sites if s.molecule_id < n_solvent_molecules and s.site_type in {"C1", "C2"}]
    qs = np.asarray([CHARGE[s.site_type] for s in solvent_sites], dtype=float)
    rs = np.asarray([s.position_angstrom for s in solvent_sites], dtype=float)

    ra_np = np.asarray(ra, dtype=float)
    rb_np = np.asarray(rb, dtype=float)
    u_np = np.asarray(u_ab, dtype=float)

    v_grid = np.zeros(r_ah_grid.shape[0], dtype=float)
    for ig, r_ah in enumerate(r_ah_grid):
        q_a, q_h, q_b = polarized_charges_from_r_ah(float(r_ah))
        rh_np = ra_np + r_ah * u_np

        dr_hs = rs - rh_np
        dr_as = rs - ra_np
        dr_bs = rs - rb_np
        r_hs = np.linalg.norm(dr_hs, axis=1)
        r_as = np.linalg.norm(dr_as, axis=1)
        r_bs = np.linalg.norm(dr_bs, axis=1)

        inv_rhs = 1.0 / np.maximum(r_hs, 1e-12)
        inv_ras = 1.0 / np.maximum(r_as, 1e-12)
        inv_rbs = 1.0 / np.maximum(r_bs, 1e-12)

        v_grid[ig] = COULOMB_KCAL_MOL_ANG_E2 * np.sum(qs * (q_h * inv_rhs + q_a * inv_ras + q_b * inv_rbs))

    return v_grid, r_ab


def coupling_matrix_kcal_mol(lambda_grid: np.ndarray, v_coupling_grid: np.ndarray, weights: np.ndarray) -> np.ndarray:
    n_states = lambda_grid.shape[0]
    v_mat = np.zeros((n_states, n_states), dtype=float)
    weighted_v = weights * v_coupling_grid
    for i in range(n_states):
        for j in range(n_states):
            v_mat[i, j] = float(np.sum(lambda_grid[i] * weighted_v * lambda_grid[j]))
    return 0.5 * (v_mat + v_mat.T)


def coherent_contraction(h_eff: np.ndarray, p: np.ndarray, q: np.ndarray) -> float:
    total = 0.0
    n = h_eff.shape[0]
    for i in range(n):
        for j in range(n):
            total += h_eff[i, j] * (p[i] * p[j] + q[j] * q[i])
    return float(total)


def matrix_element_labels(prefix: str, n_states: int) -> List[str]:
    labels: List[str] = []
    for i in range(n_states):
        for j in range(n_states):
            labels.append(f"{prefix}_{i+1}_{j+1}")
    return labels


def flatten_matrix_row_major(mat: np.ndarray) -> List[float]:
    return [float(v) for v in mat.reshape(-1)]


def coherent_var_labels(n_states: int) -> List[str]:
    labels: List[str] = []
    for i in range(n_states):
        labels.append(f"p_fwd_{i+1}")
    for i in range(n_states):
        labels.append(f"q_fwd_{i+1}")
    for i in range(n_states):
        labels.append(f"p_bwd_{i+1}")
    for i in range(n_states):
        labels.append(f"q_bwd_{i+1}")
    return labels


def make_traceless(mat: np.ndarray) -> np.ndarray:
    n = mat.shape[0]
    tr = float(np.trace(mat))
    return mat - (tr / n) * np.eye(n, dtype=float)


def main() -> None:
    args = parse_args()

    sites, n_solvent_molecules = load_restart_snapshot(args.restart_input)
    model = load_diabatic_model(args.diabatic_json)
    n_grid = infer_diabatic_grid_size(model)
    spline_data = build_diabatic_spline_data(model)

    k_classical = kinetic_energy_classical_kcal_mol(sites)
    v_classical = classical_potential_kcal_mol(sites, n_solvent_molecules)

    coherent_sigma = math.sqrt(HBAR_KCAL_MOL_PS / 2.0)
    rng = np.random.default_rng(args.coherent_seed)
    p_fwd = rng.normal(loc=0.0, scale=coherent_sigma, size=model.n_states)
    q_fwd = rng.normal(loc=0.0, scale=coherent_sigma, size=model.n_states)
    p_bwd = rng.normal(loc=0.0, scale=coherent_sigma, size=model.n_states)
    q_bwd = rng.normal(loc=0.0, scale=coherent_sigma, size=model.n_states)

    prefactor = 1.0 / (2.0 * HBAR_KCAL_MOL_PS)
    header_cols = (
        ["step", "time_fs"]
        + matrix_element_labels("h_eff", model.n_states)
        + matrix_element_labels("h_base", model.n_states)
        + matrix_element_labels("h_dia", model.n_states)
        + matrix_element_labels("v_coupling", model.n_states)
        + ["tr_h_eff", "tr_h_base", "tr_h_dia", "tr_v_coupling"]
    )
    args.h_eff_log.write_text(" ".join(header_cols) + "\n", encoding="utf-8")
    args.coherent_vars_log.write_text(
        " ".join(["step", "time_fs"] + coherent_var_labels(model.n_states)) + "\n",
        encoding="utf-8",
    )

    r_ab = 0.0
    was_clamped = False
    h_dia = np.zeros((model.n_states, model.n_states), dtype=float)
    h_base = np.zeros((model.n_states, model.n_states), dtype=float)
    v_coupling_mat = np.zeros((model.n_states, model.n_states), dtype=float)
    h_eff = np.zeros((model.n_states, model.n_states), dtype=float)

    for step in range(args.steps + 1):
        if step % args.write_frequency != 0:
            continue

        v_coupling_grid, r_ab = build_v_coupling_grid_kcal_mol(sites, n_solvent_molecules, spline_data.r_ah_grid)
        h_dia, lambda_grid, clamped_here = interpolate_diabatic_at_r_ab(spline_data, r_ab)
        h_base = make_traceless(h_dia) if args.traceless_diabatic else h_dia
        v_coupling_mat = coupling_matrix_kcal_mol(lambda_grid, v_coupling_grid, spline_data.r_ah_weights)
        h_eff = h_base + v_coupling_mat
        was_clamped = was_clamped or clamped_here

        tr_h_eff = float(np.trace(h_eff))
        tr_h_base = float(np.trace(h_base))
        tr_h_dia = float(np.trace(h_dia))
        tr_v_coupling = float(np.trace(v_coupling_mat))

        row = [str(step), f"{step * args.dt_fs:.6f}"]
        row += [f"{v:.10f}" for v in flatten_matrix_row_major(h_eff)]
        row += [f"{v:.10f}" for v in flatten_matrix_row_major(h_base)]
        row += [f"{v:.10f}" for v in flatten_matrix_row_major(h_dia)]
        row += [f"{v:.10f}" for v in flatten_matrix_row_major(v_coupling_mat)]
        row += [f"{tr_h_eff:.10f}", f"{tr_h_base:.10f}", f"{tr_h_dia:.10f}", f"{tr_v_coupling:.10f}"]
        with args.h_eff_log.open("a", encoding="utf-8") as f:
            f.write(" ".join(row) + "\n")

        coh_row = [str(step), f"{step * args.dt_fs:.6f}"]
        coh_row += [f"{float(v):.10f}" for v in p_fwd]
        coh_row += [f"{float(v):.10f}" for v in q_fwd]
        coh_row += [f"{float(v):.10f}" for v in p_bwd]
        coh_row += [f"{float(v):.10f}" for v in q_bwd]
        with args.coherent_vars_log.open("a", encoding="utf-8") as f:
            f.write(" ".join(coh_row) + "\n")

        if clamped_here:
            break

    trace_h_eff = float(np.trace(h_eff))
    trace_h_base = float(np.trace(h_base))
    trace_h_dia = float(np.trace(h_dia))
    trace_v_coupling = float(np.trace(v_coupling_mat))
    coh_fwd = coherent_contraction(h_eff, p_fwd, q_fwd)
    coh_bwd = coherent_contraction(h_eff, p_bwd, q_bwd)
    h_fwd = k_classical + v_classical - trace_h_eff + prefactor * coh_fwd
    h_bwd = k_classical + v_classical - trace_h_eff + prefactor * coh_bwd
    h_total = 0.5 * (h_fwd + h_bwd)

    print("FBTS input initialization successful.")
    print(f"Restart file: {args.restart_input}")
    print(f"Number of classical sites loaded (proton excluded): {len(sites)}")
    print(f"Number of solvent molecules: {n_solvent_molecules}")
    print(f"Diabatic file: {args.diabatic_json}")
    print(f"Number of diabatic states: {model.n_states}")
    print(f"Number of R_AB points: {len(model.r_values)}")
    print(f"Diabatic grid size (r_AH points): {n_grid}")
    print(f"Current R_AB from classical geometry: {r_ab:.6f} Angstrom")
    print(f"hbar (kcal/mol*ps): {HBAR_KCAL_MOL_PS:.12f}")
    print(f"K_classical: {k_classical:.10f} kcal/mol")
    print(f"V_classical: {v_classical:.10f} kcal/mol")
    print(f"Diabatic mode: {'traceless' if args.traceless_diabatic else 'raw'}")
    print(f"Tr(h_dia): {trace_h_dia:.10f} kcal/mol")
    print(f"Tr(h_base): {trace_h_base:.10f} kcal/mol")
    print(f"Tr(V_coupling): {trace_v_coupling:.10f} kcal/mol")
    print(f"Tr(h_eff): {trace_h_eff:.10f} kcal/mol")
    print(f"FBTS prefactor 1/(2*hbar): {prefactor:.10f} (ps/(kcal/mol))")
    print(f"Coherent variable sampling: independent Gaussian N(0, hbar/2), sigma={coherent_sigma:.10f}")
    print(f"Coherent sampling seed: {args.coherent_seed if args.coherent_seed is not None else 'random'}")
    print(f"H_fwd: {h_fwd:.10f} kcal/mol")
    print(f"H_bwd: {h_bwd:.10f} kcal/mol")
    print(f"H_total: {h_total:.10f} kcal/mol")
    print(f"Effective Hamiltonian log: {args.h_eff_log}")
    print(f"Coherent-state variables log: {args.coherent_vars_log}")
    if was_clamped:
        print(
            "R_AB is outside diabatic tabulation range. Values were clamped to edge for evaluation; "
            "terminating cleanly because model validity is out of range."
        )
        return
    print(
        f"Runtime controls (CLI): steps={args.steps}, dt_fs={args.dt_fs}, "
        f"write_frequency={args.write_frequency}"
    )
    print("Next step: wire FBTS propagation and forces using these energy terms.")


if __name__ == "__main__":
    main()
