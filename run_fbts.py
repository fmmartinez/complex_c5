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
try:
    from numba import njit
    NUMBA_AVAILABLE = True
except Exception:  # pragma: no cover - fallback for environments without numba
    NUMBA_AVAILABLE = False

    def njit(*args, **kwargs):  # type: ignore
        def _deco(func):
            return func
        return _deco

COULOMB_KCAL_MOL_ANG_E2 = 332.063713299
HBAR_J_S = 1.054571817e-34
AVOGADRO = 6.02214076e23
KCAL_PER_J = 1.0 / 4184.0
HBAR_KCAL_MOL_PS = HBAR_J_S * AVOGADRO * KCAL_PER_J * 1.0e12
AMU_ANG2_FS2_TO_KCAL_MOL = 2390.05736055072
KCAL_MOL_ANG_TO_AMU_ANG_FS2 = 1.0 / AMU_ANG2_FS2_TO_KCAL_MOL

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
POL_R0 = 1.43
POL_L = 0.125
POL_QA_COV = -0.5
POL_QH_COV = +0.5
POL_QB_COV = 0.0
POL_QA_ION = -1.0
POL_QH_ION = +0.5
POL_QB_ION = +0.5

SIGMA_SOLVENT = {"C1": 3.774, "C2": 3.481}
EPSILON_SOLVENT = {"C1": 0.238, "C2": 0.415}

LJ_PARAMS: Dict[Tuple[str, str], Tuple[float, float]] = {
    ("A", "C1"): (3.5, 0.3974),
    ("A", "C2"): (3.5, 0.3974),
    ("B", "C1"): (3.5, 0.3974),
    ("B", "C2"): (3.5, 0.3974),
}
AHB_REP_A = 11.2
AHB_REP_B = 7.1e13

SITE_CODE = {"C1": 0, "C2": 1, "A": 2, "B": 3}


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


@dataclass
class FixedDiabaticSlice:
    r_ab_selected: float
    h_dia: np.ndarray
    lambda_grid: np.ndarray


@dataclass
class EnergyEval:
    k_classical: float
    v_classical: float
    trace_term: float
    coherent_term: float
    h_fwd: float
    h_bwd: float
    h_total: float
    r_ab: float
    was_clamped: bool
    h_dia: np.ndarray
    h_base: np.ndarray
    v_coupling: np.ndarray
    h_eff: np.ndarray


@dataclass
class ForceComponents:
    total: np.ndarray
    classical: np.ndarray
    trace: np.ndarray
    coherent: np.ndarray
    used_mode: str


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
        "--bond-distance",
        type=float,
        default=1.7,
        help="C1-C2 solvent rigid-bond distance in Angstrom (default: 1.7).",
    )
    parser.add_argument(
        "--write-frequency",
        type=int,
        default=100,
        help="Trajectory XYZ write stride in integration steps (default: 100).",
    )
    parser.add_argument(
        "--log-stride",
        type=int,
        default=None,
        help="Text log write stride in integration steps (default: same as --write-frequency).",
    )
    parser.add_argument(
        "--run-mode",
        type=str,
        choices=["debug", "production"],
        default="debug",
        help=(
            "Run mode: 'debug' writes full diagnostics; "
            "'production' writes trajectory + energy + h_eff + coherent-vars logs (default: debug)."
        ),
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
        "--initial-diabatic-state",
        type=int,
        default=1,
        help="Initial occupied diabatic state index (1-based, default: 1).",
    )
    parser.add_argument(
        "--traceless-diabatic",
        action="store_true",
        help="Use traceless transformed diabatic matrix as Hamiltonian base before adding coupling.",
    )
    parser.add_argument(
        "--fixed-rab",
        action="store_true",
        help="Constrain A-B distance and use one fixed diabatic slice for the full run.",
    )
    parser.add_argument(
        "--fixed-rab-value",
        type=float,
        default=2.70,
        help="Target constrained A-B distance in Angstrom when --fixed-rab is enabled (default: 2.70).",
    )
    parser.add_argument(
        "--fixed-rab-match-tol",
        type=float,
        default=0.005,
        help=(
            "Tolerance in Angstrom to select nearest tabulated diabatic slice around --fixed-rab-value "
            "(default: 0.005)."
        ),
    )
    parser.add_argument(
        "--force-mode",
        type=str,
        choices=["fd", "hybrid", "analytic"],
        default="fd",
        help=(
            "Force evaluation mode: 'fd' uses finite-difference for all energy parts; "
            "'hybrid' uses analytic classical forces plus FD for quantum parts; "
            "'analytic' uses analytic classical + analytic quantum forces (default: fd)."
        ),
    )
    parser.add_argument(
        "--fd-step-ang",
        type=float,
        default=1e-4,
        help="Finite-difference displacement in Angstrom for force calculation (default: 1e-4).",
    )
    parser.add_argument(
        "--forces-log",
        type=Path,
        default=Path("fbts_forces.log"),
        help="Force-component log output path (default: fbts_forces.log).",
    )
    parser.add_argument(
        "--projected-force-log",
        type=Path,
        default=Path("fbts_rab_force_projection.log"),
        help="Projected R_AB force decomposition log path (default: fbts_rab_force_projection.log).",
    )
    parser.add_argument(
        "--trajectory",
        type=Path,
        default=Path("fbts_nve.xyz"),
        help="Classical-site trajectory XYZ output path (default: fbts_nve.xyz).",
    )
    parser.add_argument(
        "--energy-log",
        type=Path,
        default=Path("fbts_energy.log"),
        help="FBTS energy log output path (default: fbts_energy.log).",
    )
    parser.add_argument(
        "--observables-log",
        type=Path,
        default=Path("fbts_observables.log"),
        help="FBTS observables log output path (default: fbts_observables.log).",
    )
    parser.add_argument(
        "--populations-log",
        type=Path,
        default=Path("fbts_populations.log"),
        help="FBTS diabatic population estimator log output path (default: fbts_populations.log).",
    )
    parser.add_argument(
        "--remove-com-momentum",
        action="store_true",
        help="Remove net linear center-of-mass momentum after each full integration step.",
    )
    parser.add_argument(
        "--scan-rab",
        action="store_true",
        help="Run a frozen-geometry H_total(R_AB) diagnostic scan and write outputs.",
    )
    parser.add_argument(
        "--scan-rab-min",
        type=float,
        default=2.4,
        help="Minimum R_AB for frozen-geometry scan in Angstrom (default: 2.4).",
    )
    parser.add_argument(
        "--scan-rab-max",
        type=float,
        default=3.0,
        help="Maximum R_AB for frozen-geometry scan in Angstrom (default: 3.0).",
    )
    parser.add_argument(
        "--scan-rab-step",
        type=float,
        default=0.01,
        help="R_AB scan spacing in Angstrom (default: 0.01).",
    )
    parser.add_argument(
        "--scan-rab-output",
        type=Path,
        default=Path("fbts_h_total_vs_rab.log"),
        help="Frozen-geometry H_total(R_AB) scan output (default: fbts_h_total_vs_rab.log).",
    )
    parser.add_argument(
        "--scan-rab-plot",
        type=Path,
        default=Path("fbts_h_total_vs_rab.png"),
        help="Frozen-geometry H_total(R_AB) plot path (default: fbts_h_total_vs_rab.png).",
    )
    parser.add_argument(
        "--disable-numba",
        action="store_true",
        help="Disable Numba JIT acceleration even if numba is installed.",
    )
    parser.add_argument(
        "--force-check",
        action="store_true",
        help="Run analytic-vs-FD force consistency check at current geometry and exit.",
    )
    parser.add_argument(
        "--force-check-rms-tol",
        type=float,
        default=1e-4,
        help="RMS absolute tolerance for analytic-vs-FD force check (kcal/mol/Angstrom, default: 1e-4).",
    )
    parser.add_argument(
        "--force-check-max-tol",
        type=float,
        default=5e-4,
        help="Max absolute tolerance for analytic-vs-FD force check (kcal/mol/Angstrom, default: 5e-4).",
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

            # Missing A-B repulsive term from V_AHB term1 moved into classical potential.
            if (si.site_type == "A" and sj.site_type == "B") or (si.site_type == "B" and sj.site_type == "A"):
                potential += AHB_REP_B * math.exp(-AHB_REP_A * r)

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


def _spline_eval_clamped_with_derivative(
    x: np.ndarray, y: np.ndarray, y2: np.ndarray, xq: float
) -> Tuple[np.ndarray, np.ndarray, bool]:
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
        return np.array(y[0], copy=True), np.zeros_like(y[0]), clamped
    if x_eval == x[-1]:
        return np.array(y[-1], copy=True), np.zeros_like(y[-1]), clamped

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
    deriv = (
        (y[khi] - y[klo]) / h
        + ((-3.0 * a * a + 1.0) * y2[klo] + (3.0 * b * b - 1.0) * y2[khi]) * (h / 6.0)
    )
    return value, deriv, clamped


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


def select_fixed_diabatic_slice(model: DiabaticModel, target_r_ab: float, match_tol: float) -> FixedDiabaticSlice:
    r_vals = np.asarray(model.r_values, dtype=float)
    idx = int(np.argmin(np.abs(r_vals - target_r_ab)))
    r_sel = float(r_vals[idx])
    if abs(r_sel - target_r_ab) > match_tol:
        raise ValueError(
            f"No tabulated diabatic R_AB within ±{match_tol:.6f} Angstrom of target {target_r_ab:.6f}. "
            f"Closest is {r_sel:.6f}."
        )
    point = model.points[idx]
    h = np.asarray(point.h_diabatic, dtype=float)
    lam = np.asarray(point.diabatic_states_grid, dtype=float)
    h = 0.5 * (h + h.T)
    return FixedDiabaticSlice(r_ab_selected=r_sel, h_dia=h, lambda_grid=lam)


def interpolate_diabatic_at_r_ab(spline: DiabaticSplineData, r_ab: float) -> Tuple[np.ndarray, np.ndarray, bool]:
    h_interp, clamped_h = _spline_eval_clamped(spline.r_values, spline.h_values, spline.h_y2, r_ab)
    lam_interp, clamped_l = _spline_eval_clamped(spline.r_values, spline.lambda_values, spline.lambda_y2, r_ab)
    h_interp = 0.5 * (h_interp + h_interp.T)
    return h_interp, lam_interp, (clamped_h or clamped_l)


def interpolate_diabatic_with_derivatives_at_r_ab(
    spline: DiabaticSplineData, r_ab: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    h_interp, dh_dr, clamped_h = _spline_eval_clamped_with_derivative(
        spline.r_values, spline.h_values, spline.h_y2, r_ab
    )
    lam_interp, dlam_dr, clamped_l = _spline_eval_clamped_with_derivative(
        spline.r_values, spline.lambda_values, spline.lambda_y2, r_ab
    )
    h_interp = 0.5 * (h_interp + h_interp.T)
    dh_dr = 0.5 * (dh_dr + dh_dr.T)
    return h_interp, dh_dr, lam_interp, dlam_dr, (clamped_h or clamped_l)


def build_v_coupling_grid_kcal_mol(
    sites: List[Site], n_solvent_molecules: int, r_ah_grid: np.ndarray, use_numba: bool = False
) -> Tuple[np.ndarray, float]:
    if use_numba and NUMBA_AVAILABLE:
        pos, mol, stype = site_arrays(sites)
        idx_a, idx_b = _find_indices_ab(sites)
        v_grid, _, r_ab, _ = _coupling_grid_and_gradients_numba(pos, mol, stype, n_solvent_molecules, idx_a, idx_b, r_ah_grid)
        return v_grid, r_ab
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


def build_v_coupling_grid_and_gradients(
    sites: List[Site], n_solvent_molecules: int, r_ah_grid: np.ndarray, use_numba: bool = False
) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    if use_numba and NUMBA_AVAILABLE:
        pos, mol, stype = site_arrays(sites)
        idx_a, idx_b = _find_indices_ab(sites)
        return _coupling_grid_and_gradients_numba(pos, mol, stype, n_solvent_molecules, idx_a, idx_b, r_ah_grid)
    idx_a, idx_b = _find_indices_ab(sites)
    ra = np.asarray(sites[idx_a].position_angstrom, dtype=float)
    rb = np.asarray(sites[idx_b].position_angstrom, dtype=float)
    r_vec = rb - ra
    r_ab = float(np.linalg.norm(r_vec))
    if r_ab < 1e-12:
        raise ValueError("R_AB is too small for proton-axis construction.")
    u = r_vec / r_ab
    eye = np.eye(3, dtype=float)
    proj_perp = eye - np.outer(u, u)

    n_sites = len(sites)
    n_grid = r_ah_grid.shape[0]
    grad_v = np.zeros((n_sites, 3, n_grid), dtype=float)
    v_grid = np.zeros(n_grid, dtype=float)

    solvent_indices = [i for i, s in enumerate(sites) if s.molecule_id < n_solvent_molecules and s.site_type in {"C1", "C2"}]

    for ig, r_ah in enumerate(r_ah_grid):
        q_a, q_h, q_b = polarized_charges_from_r_ah(float(r_ah))
        rh = ra + r_ah * u
        j_ra = eye - (r_ah / r_ab) * proj_perp
        j_rb = (r_ah / r_ab) * proj_perp

        grad_ra = np.zeros(3, dtype=float)
        grad_rb = np.zeros(3, dtype=float)

        for idx_s in solvent_indices:
            site_s = sites[idx_s]
            q_s = CHARGE[site_s.site_type]
            rs = np.asarray(site_s.position_angstrom, dtype=float)

            d_h = rs - rh
            d_a = rs - ra
            d_b = rs - rb

            r_h = max(float(np.linalg.norm(d_h)), 1e-12)
            r_a = max(float(np.linalg.norm(d_a)), 1e-12)
            r_b = max(float(np.linalg.norm(d_b)), 1e-12)

            inv_rh = 1.0 / r_h
            inv_ra = 1.0 / r_a
            inv_rb = 1.0 / r_b

            v_grid[ig] += COULOMB_KCAL_MOL_ANG_E2 * q_s * (q_h * inv_rh + q_a * inv_ra + q_b * inv_rb)

            g_h = d_h / (r_h * r_h * r_h)
            g_a = d_a / (r_a * r_a * r_a)
            g_b = d_b / (r_b * r_b * r_b)

            pref = COULOMB_KCAL_MOL_ANG_E2 * q_s
            grad_ra += pref * (q_h * (j_ra.T @ g_h) + q_a * g_a)
            grad_rb += pref * (q_h * (j_rb.T @ g_h) + q_b * g_b)
            grad_v[idx_s, :, ig] += pref * (q_h * (-g_h) + q_a * (-g_a) + q_b * (-g_b))

        grad_v[idx_a, :, ig] += grad_ra
        grad_v[idx_b, :, ig] += grad_rb

    return v_grid, grad_v, r_ab, u


def coupling_matrix_kcal_mol(lambda_grid: np.ndarray, v_coupling_grid: np.ndarray, weights: np.ndarray) -> np.ndarray:
    n_states = lambda_grid.shape[0]
    v_mat = np.zeros((n_states, n_states), dtype=float)
    weighted_v = weights * v_coupling_grid
    for i in range(n_states):
        for j in range(n_states):
            v_mat[i, j] = float(np.sum(lambda_grid[i] * weighted_v * lambda_grid[j]))
    return 0.5 * (v_mat + v_mat.T)


def analytic_quantum_forces_kcal_mol_ang(
    sites: List[Site],
    n_solvent_molecules: int,
    spline_data: DiabaticSplineData,
    p_fwd: np.ndarray,
    q_fwd: np.ndarray,
    p_bwd: np.ndarray,
    q_bwd: np.ndarray,
    use_traceless: bool,
    use_numba: bool,
    fixed_slice: FixedDiabaticSlice | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_sites = len(sites)
    n_states = p_fwd.shape[0]
    v_grid, grad_v, r_ab, u = build_v_coupling_grid_and_gradients(
        sites, n_solvent_molecules, spline_data.r_ah_grid, use_numba=use_numba
    )
    if fixed_slice is None:
        h_dia, dh_dr, lambda_grid, dlambda_dr, _ = interpolate_diabatic_with_derivatives_at_r_ab(spline_data, r_ab)
        d_hbase_dr = dh_dr
    else:
        h_dia = fixed_slice.h_dia
        lambda_grid = fixed_slice.lambda_grid
        dh_dr = np.zeros_like(h_dia)
        dlambda_dr = np.zeros_like(lambda_grid)
        d_hbase_dr = np.zeros_like(h_dia)
    h_base = make_traceless(h_dia) if use_traceless else h_dia
    v_mat = coupling_matrix_kcal_mol(lambda_grid, v_grid, spline_data.r_ah_weights)
    h_eff = h_base + v_mat

    if use_traceless:
        d_hbase_dr = d_hbase_dr - (float(np.trace(d_hbase_dr)) / n_states) * np.eye(n_states, dtype=float)

    wv = spline_data.r_ah_weights * v_grid
    d_vmat_dr = (dlambda_dr * wv[None, :]) @ lambda_grid.T + (lambda_grid * wv[None, :]) @ dlambda_dr.T
    d_vmat_dr = 0.5 * (d_vmat_dr + d_vmat_dr.T)

    a_fwd = np.outer(p_fwd, p_fwd) + np.outer(q_fwd, q_fwd)
    a_bwd = np.outer(p_bwd, p_bwd) + np.outer(q_bwd, q_bwd)
    a_avg = 0.5 * (a_fwd + a_bwd)
    # Dimensionless coherent variables: coherent energy prefactor is 1/2.
    pref = 0.5

    forces_trace = np.zeros((n_sites, 3), dtype=float)
    forces_coherent = np.zeros((n_sites, 3), dtype=float)

    idx_a, idx_b = _find_indices_ab(sites)
    dR = np.zeros((n_sites, 3), dtype=float)
    dR[idx_a, :] = -u
    dR[idx_b, :] = u

    for i in range(n_sites):
        for k in range(3):
            grad_vg = grad_v[i, k, :]
            d_vmat_coord = (lambda_grid * (spline_data.r_ah_weights * grad_vg)[None, :]) @ lambda_grid.T
            d_vmat_coord = 0.5 * (d_vmat_coord + d_vmat_coord.T)
            d_vmat_total = d_vmat_coord + dR[i, k] * d_vmat_dr

            d_h_eff = dR[i, k] * d_hbase_dr + d_vmat_total
            forces_trace[i, k] = float(np.trace(d_h_eff))
            forces_coherent[i, k] = -pref * float(np.sum(d_h_eff * a_avg))

    return forces_trace, forces_coherent, h_eff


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


def clone_sites(sites: List[Site]) -> List[Site]:
    return [
        Site(
            molecule_id=s.molecule_id,
            site_type=s.site_type,
            label=s.label,
            mass_amu=s.mass_amu,
            position_angstrom=[s.position_angstrom[0], s.position_angstrom[1], s.position_angstrom[2]],
            velocity_ang_fs=[s.velocity_ang_fs[0], s.velocity_ang_fs[1], s.velocity_ang_fs[2]],
        )
        for s in sites
    ]


def remove_net_linear_momentum(sites: List[Site]) -> None:
    total_mass = 0.0
    px = py = pz = 0.0
    for site in sites:
        vx, vy, vz = site.velocity_ang_fs
        total_mass += site.mass_amu
        px += site.mass_amu * vx
        py += site.mass_amu * vy
        pz += site.mass_amu * vz
    if total_mass <= 0.0:
        return
    vcm = [px / total_mass, py / total_mass, pz / total_mass]
    for site in sites:
        site.velocity_ang_fs[0] -= vcm[0]
        site.velocity_ang_fs[1] -= vcm[1]
        site.velocity_ang_fs[2] -= vcm[2]


def solvent_pair_indices(sites: List[Site], n_solvent_molecules: int) -> List[Tuple[int, int]]:
    pairs: List[Tuple[int, int]] = []
    by_mol: Dict[int, Dict[str, int]] = {}
    for i, s in enumerate(sites):
        if s.molecule_id >= n_solvent_molecules:
            continue
        if s.site_type not in {"C1", "C2"}:
            continue
        by_mol.setdefault(s.molecule_id, {})[s.site_type] = i
    for mol in range(n_solvent_molecules):
        entry = by_mol.get(mol, {})
        if "C1" in entry and "C2" in entry:
            pairs.append((entry["C1"], entry["C2"]))
    return pairs


def enforce_solvent_bond_constraints(sites: List[Site], pairs: List[Tuple[int, int]], bond_distance: float) -> None:
    for i, j in pairs:
        si = sites[i]
        sj = sites[j]
        rij = [
            sj.position_angstrom[0] - si.position_angstrom[0],
            sj.position_angstrom[1] - si.position_angstrom[1],
            sj.position_angstrom[2] - si.position_angstrom[2],
        ]
        r = norm3(rij)
        if r < 1e-12:
            continue
        unit = [rij[0] / r, rij[1] / r, rij[2] / r]
        delta = r - bond_distance
        mi = si.mass_amu
        mj = sj.mass_amu
        mt = mi + mj
        corr_i = (mj / mt) * delta
        corr_j = -(mi / mt) * delta
        for k in range(3):
            si.position_angstrom[k] += corr_i * unit[k]
            sj.position_angstrom[k] += corr_j * unit[k]


def enforce_solvent_velocity_constraints(sites: List[Site], pairs: List[Tuple[int, int]]) -> None:
    for i, j in pairs:
        si = sites[i]
        sj = sites[j]
        rij = [
            sj.position_angstrom[0] - si.position_angstrom[0],
            sj.position_angstrom[1] - si.position_angstrom[1],
            sj.position_angstrom[2] - si.position_angstrom[2],
        ]
        r = norm3(rij)
        if r < 1e-12:
            continue
        unit = [rij[0] / r, rij[1] / r, rij[2] / r]
        vrel = [
            sj.velocity_ang_fs[0] - si.velocity_ang_fs[0],
            sj.velocity_ang_fs[1] - si.velocity_ang_fs[1],
            sj.velocity_ang_fs[2] - si.velocity_ang_fs[2],
        ]
        radial_rel = vrel[0] * unit[0] + vrel[1] * unit[1] + vrel[2] * unit[2]
        mi = si.mass_amu
        mj = sj.mass_amu
        mt = mi + mj
        for k in range(3):
            si.velocity_ang_fs[k] += (mj / mt) * radial_rel * unit[k]
            sj.velocity_ang_fs[k] -= (mi / mt) * radial_rel * unit[k]


def enforce_ab_distance_constraint(sites: List[Site], target_r_ab: float) -> None:
    idx_a, idx_b = _find_indices_ab(sites)
    sa = sites[idx_a]
    sb = sites[idx_b]
    rab = [
        sb.position_angstrom[0] - sa.position_angstrom[0],
        sb.position_angstrom[1] - sa.position_angstrom[1],
        sb.position_angstrom[2] - sa.position_angstrom[2],
    ]
    r = norm3(rab)
    if r < 1e-12:
        return
    unit = [rab[0] / r, rab[1] / r, rab[2] / r]
    delta = r - target_r_ab
    ma = sa.mass_amu
    mb = sb.mass_amu
    mt = ma + mb
    corr_a = (mb / mt) * delta
    corr_b = -(ma / mt) * delta
    for k in range(3):
        sa.position_angstrom[k] += corr_a * unit[k]
        sb.position_angstrom[k] += corr_b * unit[k]


def enforce_ab_velocity_constraint(sites: List[Site]) -> None:
    idx_a, idx_b = _find_indices_ab(sites)
    sa = sites[idx_a]
    sb = sites[idx_b]
    rab = [
        sb.position_angstrom[0] - sa.position_angstrom[0],
        sb.position_angstrom[1] - sa.position_angstrom[1],
        sb.position_angstrom[2] - sa.position_angstrom[2],
    ]
    r = norm3(rab)
    if r < 1e-12:
        return
    unit = [rab[0] / r, rab[1] / r, rab[2] / r]
    vrel = [
        sb.velocity_ang_fs[0] - sa.velocity_ang_fs[0],
        sb.velocity_ang_fs[1] - sa.velocity_ang_fs[1],
        sb.velocity_ang_fs[2] - sa.velocity_ang_fs[2],
    ]
    radial_rel = vrel[0] * unit[0] + vrel[1] * unit[1] + vrel[2] * unit[2]
    ma = sa.mass_amu
    mb = sb.mass_amu
    mt = ma + mb
    for k in range(3):
        sa.velocity_ang_fs[k] += (mb / mt) * radial_rel * unit[k]
        sb.velocity_ang_fs[k] -= (ma / mt) * radial_rel * unit[k]


def append_xyz_frame(path: Path, sites: List[Site], comment: str) -> None:
    lines = [str(len(sites)), comment]
    for s in sites:
        x, y, z = s.position_angstrom
        lines.append(f"{s.label:2s} {x: .8f} {y: .8f} {z: .8f}")
    with path.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def site_arrays(sites: List[Site]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(sites)
    pos = np.zeros((n, 3), dtype=np.float64)
    mol = np.zeros(n, dtype=np.int64)
    stype = np.zeros(n, dtype=np.int64)
    for i, s in enumerate(sites):
        pos[i, 0] = s.position_angstrom[0]
        pos[i, 1] = s.position_angstrom[1]
        pos[i, 2] = s.position_angstrom[2]
        mol[i] = s.molecule_id
        stype[i] = SITE_CODE[s.site_type]
    return pos, mol, stype


@njit(cache=True)
def _classical_forces_numba(pos: np.ndarray, mol: np.ndarray, stype: np.ndarray, n_solvent_molecules: int) -> np.ndarray:
    n_sites = pos.shape[0]
    forces = np.zeros((n_sites, 3), dtype=np.float64)
    for i in range(n_sites):
        xi = pos[i, 0]
        yi = pos[i, 1]
        zi = pos[i, 2]
        ti = stype[i]
        for j in range(i + 1, n_sites):
            tj = stype[j]
            is_solvent_pair = (mol[i] < n_solvent_molecules) and (mol[j] < n_solvent_molecules)
            if is_solvent_pair and mol[i] == mol[j]:
                continue

            dx = xi - pos[j, 0]
            dy = yi - pos[j, 1]
            dz = zi - pos[j, 2]
            r2 = dx * dx + dy * dy + dz * dz
            if r2 < 1e-16:
                r2 = 1e-16
            r = math.sqrt(r2)
            inv_r = 1.0 / r
            dUdr = 0.0

            # LJ term
            has_lj = False
            sigma = 0.0
            epsilon = 0.0
            if ti < 2 and tj < 2:
                has_lj = True
                if ti == 0:
                    sigma_i = 3.774
                    eps_i = 0.238
                else:
                    sigma_i = 3.481
                    eps_i = 0.415
                if tj == 0:
                    sigma_j = 3.774
                    eps_j = 0.238
                else:
                    sigma_j = 3.481
                    eps_j = 0.415
                sigma = 0.5 * (sigma_i + sigma_j)
                epsilon = math.sqrt(eps_i * eps_j)
            elif (ti == 2 and tj == 0) or (ti == 0 and tj == 2) or (ti == 2 and tj == 1) or (ti == 1 and tj == 2) or (ti == 3 and tj == 0) or (ti == 0 and tj == 3) or (ti == 3 and tj == 1) or (ti == 1 and tj == 3):
                has_lj = True
                sigma = 3.5
                epsilon = 0.3974

            if has_lj:
                sr = sigma * inv_r
                sr2 = sr * sr
                sr6 = sr2 * sr2 * sr2
                sr12 = sr6 * sr6
                dUdr += 4.0 * epsilon * (-12.0 * sr12 * inv_r + 6.0 * sr6 * inv_r)

            # Coulomb only for solvent-solvent
            if ti < 2 and tj < 2:
                qi = 0.25 if ti == 0 else -0.25
                qj = 0.25 if tj == 0 else -0.25
                dUdr += -COULOMB_KCAL_MOL_ANG_E2 * qi * qj * inv_r * inv_r

            # Missing A-B repulsive term from V_AHB term1 moved into classical potential.
            if (ti == 2 and tj == 3) or (ti == 3 and tj == 2):
                dUdr += -AHB_REP_A * AHB_REP_B * math.exp(-AHB_REP_A * r)

            if dUdr == 0.0:
                continue
            scale = -dUdr * inv_r
            fx = scale * dx
            fy = scale * dy
            fz = scale * dz
            forces[i, 0] += fx
            forces[i, 1] += fy
            forces[i, 2] += fz
            forces[j, 0] -= fx
            forces[j, 1] -= fy
            forces[j, 2] -= fz
    return forces


@njit(cache=True)
def _coupling_grid_and_gradients_numba(
    pos: np.ndarray,
    mol: np.ndarray,
    stype: np.ndarray,
    n_solvent_molecules: int,
    idx_a: int,
    idx_b: int,
    r_ah_grid: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    n_sites = pos.shape[0]
    n_grid = r_ah_grid.shape[0]
    grad_v = np.zeros((n_sites, 3, n_grid), dtype=np.float64)
    v_grid = np.zeros(n_grid, dtype=np.float64)

    ra = pos[idx_a]
    rb = pos[idx_b]
    r_vec = np.array([rb[0] - ra[0], rb[1] - ra[1], rb[2] - ra[2]], dtype=np.float64)
    r_ab = math.sqrt(r_vec[0] * r_vec[0] + r_vec[1] * r_vec[1] + r_vec[2] * r_vec[2])
    if r_ab < 1e-12:
        r_ab = 1e-12
    u = r_vec / r_ab

    for ig in range(n_grid):
        r_ah = r_ah_grid[ig]
        dr = r_ah - POL_R0
        l = POL_L
        denom = math.sqrt(dr * dr + l * l)
        f = 0.5 * (1.0 + dr / denom)
        q_a = (1.0 - f) * POL_QA_COV + f * POL_QA_ION
        q_h = (1.0 - f) * POL_QH_COV + f * POL_QH_ION
        q_b = (1.0 - f) * POL_QB_COV + f * POL_QB_ION

        rh = ra + r_ah * u
        alpha = r_ah / r_ab
        grad_ra = np.zeros(3, dtype=np.float64)
        grad_rb = np.zeros(3, dtype=np.float64)

        for s in range(n_sites):
            if mol[s] >= n_solvent_molecules:
                continue
            if stype[s] > 1:
                continue
            q_s = 0.25 if stype[s] == 0 else -0.25
            rs = pos[s]
            d_h = rs - rh
            d_a = rs - ra
            d_b = rs - rb
            r_h = math.sqrt(d_h[0] * d_h[0] + d_h[1] * d_h[1] + d_h[2] * d_h[2])
            r_a = math.sqrt(d_a[0] * d_a[0] + d_a[1] * d_a[1] + d_a[2] * d_a[2])
            r_b = math.sqrt(d_b[0] * d_b[0] + d_b[1] * d_b[1] + d_b[2] * d_b[2])
            if r_h < 1e-12:
                r_h = 1e-12
            if r_a < 1e-12:
                r_a = 1e-12
            if r_b < 1e-12:
                r_b = 1e-12
            inv_rh = 1.0 / r_h
            inv_ra = 1.0 / r_a
            inv_rb = 1.0 / r_b
            v_grid[ig] += COULOMB_KCAL_MOL_ANG_E2 * q_s * (q_h * inv_rh + q_a * inv_ra + q_b * inv_rb)

            g_h = d_h / (r_h * r_h * r_h)
            g_a = d_a / (r_a * r_a * r_a)
            g_b = d_b / (r_b * r_b * r_b)
            udot_gh = u[0] * g_h[0] + u[1] * g_h[1] + u[2] * g_h[2]
            proj_gh0 = g_h[0] - u[0] * udot_gh
            proj_gh1 = g_h[1] - u[1] * udot_gh
            proj_gh2 = g_h[2] - u[2] * udot_gh
            jra0 = g_h[0] - alpha * proj_gh0
            jra1 = g_h[1] - alpha * proj_gh1
            jra2 = g_h[2] - alpha * proj_gh2
            jrb0 = alpha * proj_gh0
            jrb1 = alpha * proj_gh1
            jrb2 = alpha * proj_gh2
            pref = COULOMB_KCAL_MOL_ANG_E2 * q_s
            grad_ra[0] += pref * (q_h * jra0 + q_a * g_a[0])
            grad_ra[1] += pref * (q_h * jra1 + q_a * g_a[1])
            grad_ra[2] += pref * (q_h * jra2 + q_a * g_a[2])
            grad_rb[0] += pref * (q_h * jrb0 + q_b * g_b[0])
            grad_rb[1] += pref * (q_h * jrb1 + q_b * g_b[1])
            grad_rb[2] += pref * (q_h * jrb2 + q_b * g_b[2])
            grad_v[s, :, ig] += pref * (q_h * (-g_h) + q_a * (-g_a) + q_b * (-g_b))

        grad_v[idx_a, :, ig] += grad_ra
        grad_v[idx_b, :, ig] += grad_rb

    return v_grid, grad_v, r_ab, u

def classical_forces_kcal_mol_ang(sites: List[Site], n_solvent_molecules: int, use_numba: bool = False) -> np.ndarray:
    if use_numba and NUMBA_AVAILABLE:
        pos, mol, stype = site_arrays(sites)
        return _classical_forces_numba(pos, mol, stype, n_solvent_molecules)
    n_sites = len(sites)
    forces = np.zeros((n_sites, 3), dtype=float)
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

            dUdr = 0.0
            lj_params = get_lj_params(si.site_type, sj.site_type)
            if lj_params is not None:
                sigma_ij, epsilon_ij = lj_params
                sr = sigma_ij * inv_r
                sr2 = sr * sr
                sr6 = sr2 * sr2 * sr2
                sr12 = sr6 * sr6
                dUdr += 4.0 * epsilon_ij * (-12.0 * sr12 * inv_r + 6.0 * sr6 * inv_r)

            if si.site_type in {"C1", "C2"} and sj.site_type in {"C1", "C2"}:
                qi = CHARGE[si.site_type]
                qj = CHARGE[sj.site_type]
                dUdr += -COULOMB_KCAL_MOL_ANG_E2 * qi * qj * inv_r * inv_r

            # Missing A-B repulsive term from V_AHB term1 moved into classical potential.
            if (si.site_type == "A" and sj.site_type == "B") or (si.site_type == "B" and sj.site_type == "A"):
                dUdr += -AHB_REP_A * AHB_REP_B * math.exp(-AHB_REP_A * r)

            if dUdr == 0.0:
                continue
            scale = -dUdr * inv_r
            fx = scale * dx
            fy = scale * dy
            fz = scale * dz
            forces[i, 0] += fx
            forces[i, 1] += fy
            forces[i, 2] += fz
            forces[j, 0] -= fx
            forces[j, 1] -= fy
            forces[j, 2] -= fz
    return forces


def evaluate_hamiltonian(
    sites: List[Site],
    n_solvent_molecules: int,
    spline_data: DiabaticSplineData,
    p_fwd: np.ndarray,
    q_fwd: np.ndarray,
    p_bwd: np.ndarray,
    q_bwd: np.ndarray,
    use_traceless: bool,
    use_numba: bool,
    fixed_slice: FixedDiabaticSlice | None = None,
) -> EnergyEval:
    v_coupling_grid, r_ab = build_v_coupling_grid_kcal_mol(
        sites, n_solvent_molecules, spline_data.r_ah_grid, use_numba=use_numba
    )
    if fixed_slice is None:
        h_dia, lambda_grid, was_clamped = interpolate_diabatic_at_r_ab(spline_data, r_ab)
    else:
        h_dia = fixed_slice.h_dia
        lambda_grid = fixed_slice.lambda_grid
        was_clamped = False
    h_base = make_traceless(h_dia) if use_traceless else h_dia
    v_coupling = coupling_matrix_kcal_mol(lambda_grid, v_coupling_grid, spline_data.r_ah_weights)
    h_eff = h_base + v_coupling

    k_classical = kinetic_energy_classical_kcal_mol(sites)
    v_classical = classical_potential_kcal_mol(sites, n_solvent_molecules)
    trace_term = -float(np.trace(h_eff))
    # Dimensionless coherent variables: coherent energy prefactor is 1/2.
    prefactor = 0.5
    coh_fwd = coherent_contraction(h_eff, p_fwd, q_fwd)
    coh_bwd = coherent_contraction(h_eff, p_bwd, q_bwd)
    coherent_term = prefactor * 0.5 * (coh_fwd + coh_bwd)

    h_fwd = k_classical + v_classical + trace_term + prefactor * coh_fwd
    h_bwd = k_classical + v_classical + trace_term + prefactor * coh_bwd
    h_total = 0.5 * (h_fwd + h_bwd)

    return EnergyEval(
        k_classical=k_classical,
        v_classical=v_classical,
        trace_term=trace_term,
        coherent_term=coherent_term,
        h_fwd=h_fwd,
        h_bwd=h_bwd,
        h_total=h_total,
        r_ab=r_ab,
        was_clamped=was_clamped,
        h_dia=h_dia,
        h_base=h_base,
        v_coupling=v_coupling,
        h_eff=h_eff,
    )


def fd_forces_from_component(sites: List[Site], component_getter, delta_ang: float) -> np.ndarray:
    n_sites = len(sites)
    forces = np.zeros((n_sites, 3), dtype=float)
    for i in range(n_sites):
        for k in range(3):
            plus_sites = clone_sites(sites)
            minus_sites = clone_sites(sites)
            plus_sites[i].position_angstrom[k] += delta_ang
            minus_sites[i].position_angstrom[k] -= delta_ang
            e_plus = component_getter(plus_sites)
            e_minus = component_getter(minus_sites)
            forces[i, k] = -(e_plus - e_minus) / (2.0 * delta_ang)
    return forces


def compute_force_components(
    sites: List[Site],
    n_solvent_molecules: int,
    spline_data: DiabaticSplineData,
    p_fwd: np.ndarray,
    q_fwd: np.ndarray,
    p_bwd: np.ndarray,
    q_bwd: np.ndarray,
    use_traceless: bool,
    delta_ang: float,
    force_mode: str,
    use_numba: bool,
    fixed_slice: FixedDiabaticSlice | None = None,
) -> ForceComponents:
    def eval_obj(local_sites: List[Site]) -> EnergyEval:
        return evaluate_hamiltonian(
            local_sites,
            n_solvent_molecules,
            spline_data,
            p_fwd,
            q_fwd,
            p_bwd,
            q_bwd,
            use_traceless,
            use_numba,
            fixed_slice,
        )

    if force_mode == "fd":
        f_classical = fd_forces_from_component(sites, lambda s: eval_obj(s).v_classical, delta_ang)
        f_trace = fd_forces_from_component(sites, lambda s: eval_obj(s).trace_term, delta_ang)
        f_coherent = fd_forces_from_component(sites, lambda s: eval_obj(s).coherent_term, delta_ang)
    elif force_mode == "hybrid":
        f_classical = classical_forces_kcal_mol_ang(sites, n_solvent_molecules, use_numba=use_numba)
        f_trace = fd_forces_from_component(sites, lambda s: eval_obj(s).trace_term, delta_ang)
        f_coherent = fd_forces_from_component(sites, lambda s: eval_obj(s).coherent_term, delta_ang)
    elif force_mode == "analytic":
        f_classical = classical_forces_kcal_mol_ang(sites, n_solvent_molecules, use_numba=use_numba)
        f_trace, f_coherent, _ = analytic_quantum_forces_kcal_mol_ang(
            sites,
            n_solvent_molecules,
            spline_data,
            p_fwd,
            q_fwd,
            p_bwd,
            q_bwd,
            use_traceless,
            use_numba,
            fixed_slice,
        )
    else:
        raise ValueError(f"Unknown force mode: {force_mode}")

    f_total = f_classical + f_trace + f_coherent
    return ForceComponents(total=f_total, classical=f_classical, trace=f_trace, coherent=f_coherent, used_mode=force_mode)


def rms_and_max_abs_diff(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    d = np.abs(a - b)
    rms = float(np.sqrt(np.mean(d * d)))
    max_abs = float(np.max(d))
    return rms, max_abs


def projected_rab_force_components(sites: List[Site], force_res: ForceComponents) -> Tuple[float, float, float, float, float]:
    idx_a, idx_b = _find_indices_ab(sites)
    ra = np.asarray(sites[idx_a].position_angstrom, dtype=float)
    rb = np.asarray(sites[idx_b].position_angstrom, dtype=float)
    rab_vec = rb - ra
    rab = float(np.linalg.norm(rab_vec))
    if rab < 1e-12:
        return 0.0, 0.0, 0.0, 0.0, rab
    u = rab_vec / rab
    f_total = float(np.dot(force_res.total[idx_b] - force_res.total[idx_a], u))
    f_class = float(np.dot(force_res.classical[idx_b] - force_res.classical[idx_a], u))
    f_trace = float(np.dot(force_res.trace[idx_b] - force_res.trace[idx_a], u))
    f_coh = float(np.dot(force_res.coherent[idx_b] - force_res.coherent[idx_a], u))
    return f_total, f_class, f_trace, f_coh, rab


def compute_classical_observables(sites: List[Site], n_solvent_molecules: int) -> Tuple[float, float]:
    idx_a, idx_b = _find_indices_ab(sites)
    ra = np.asarray(sites[idx_a].position_angstrom, dtype=float)
    rb = np.asarray(sites[idx_b].position_angstrom, dtype=float)
    rab_vec = rb - ra
    rab = float(np.linalg.norm(rab_vec))
    if rab < 1e-12:
        raise ValueError("A-B distance is too small to define solvent polarization probe points.")
    u_ab = rab_vec / rab

    s1 = ra + 1.0 * u_ab
    s2 = ra + 1.6 * u_ab

    e_spol = 0.0
    solvent_mass = 0.0
    solvent_mass_pos = np.zeros(3, dtype=float)
    for site in sites:
        if site.molecule_id >= n_solvent_molecules or site.site_type not in {"C1", "C2"}:
            continue
        ri = np.asarray(site.position_angstrom, dtype=float)
        qi = CHARGE[site.site_type]

        d1 = float(np.linalg.norm(ri - s1))
        d2 = float(np.linalg.norm(ri - s2))
        if d1 < 1e-12 or d2 < 1e-12:
            raise ValueError("Solvent site overlaps with polarization probe point; observable is singular.")
        e_spol += qi * ((1.0 / d1) - (1.0 / d2))

        solvent_mass += site.mass_amu
        solvent_mass_pos += site.mass_amu * ri

    if solvent_mass <= 0.0:
        raise ValueError("No solvent C1/C2 sites found to compute solvent COM.")
    com_solvent = solvent_mass_pos / solvent_mass

    m_a = sites[idx_a].mass_amu
    m_b = sites[idx_b].mass_amu
    com_ab = (m_a * ra + m_b * rb) / (m_a + m_b)
    d_com = float(np.linalg.norm(com_solvent - com_ab))
    return e_spol, d_com


def fbts_identity_estimator(p_fwd: np.ndarray, q_fwd: np.ndarray, p_bwd: np.ndarray, q_bwd: np.ndarray) -> complex:
    z_fwd = q_fwd.astype(np.complex128) - 1j * p_fwd.astype(np.complex128)
    z_bwd = q_bwd.astype(np.complex128) + 1j * p_bwd.astype(np.complex128)
    return complex(np.sum(z_fwd * z_bwd))


def fbts_observable_prefactor_weight(
    p_fwd0: np.ndarray, q_fwd0: np.ndarray, p_bwd0: np.ndarray, q_bwd0: np.ndarray, state_index_0based: int
) -> complex:
    k = state_index_0based
    return complex((q_fwd0[k] + 1j * p_fwd0[k]) * (q_bwd0[k] - 1j * p_bwd0[k]) / 4.0)


def fbts_population_estimators_all(
    p_fwd: np.ndarray,
    q_fwd: np.ndarray,
    p_bwd: np.ndarray,
    q_bwd: np.ndarray,
    prefactor: complex,
) -> np.ndarray:
    return prefactor * (q_fwd - 1j * p_fwd) * (q_bwd + 1j * p_bwd)


def build_rab_scan_values(rmin: float, rmax: float, rstep: float) -> List[float]:
    values: List[float] = []
    cur = rmin
    while cur <= rmax + 1e-12:
        values.append(float(cur))
        cur += rstep
    return values


def run_frozen_rab_scan(
    sites: List[Site],
    n_solvent_molecules: int,
    spline_data: DiabaticSplineData,
    p_fwd: np.ndarray,
    q_fwd: np.ndarray,
    p_bwd: np.ndarray,
    q_bwd: np.ndarray,
    use_traceless: bool,
    use_numba: bool,
    fixed_slice: FixedDiabaticSlice | None,
    rmin: float,
    rmax: float,
    rstep: float,
    out_path: Path,
    plot_path: Path,
) -> None:
    if rstep <= 0.0:
        raise ValueError("--scan-rab-step must be positive.")
    if rmax < rmin:
        raise ValueError("--scan-rab-max must be >= --scan-rab-min.")

    base_sites = clone_sites(sites)
    idx_a, idx_b = _find_indices_ab(base_sites)
    ra = np.asarray(base_sites[idx_a].position_angstrom, dtype=float)
    rb = np.asarray(base_sites[idx_b].position_angstrom, dtype=float)
    axis = rb - ra
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm < 1e-12:
        raise ValueError("Cannot run R_AB scan: initial A-B distance is too small.")
    u0 = axis / axis_norm

    values = build_rab_scan_values(rmin, rmax, rstep)
    out_path.write_text("R_AB H_total H_fwd H_bwd K_classical V_classical trace_term coherent_term was_clamped\n", encoding="utf-8")

    for rab_target in values:
        s = clone_sites(base_sites)
        s[idx_b].position_angstrom[0] = float(ra[0] + rab_target * u0[0])
        s[idx_b].position_angstrom[1] = float(ra[1] + rab_target * u0[1])
        s[idx_b].position_angstrom[2] = float(ra[2] + rab_target * u0[2])

        ev = evaluate_hamiltonian(
            s, n_solvent_molecules, spline_data, p_fwd, q_fwd, p_bwd, q_bwd, use_traceless, use_numba, fixed_slice
        )
        with out_path.open("a", encoding="utf-8") as f:
            f.write(
                f"{rab_target:.8f} {ev.h_total:.12f} {ev.h_fwd:.12f} {ev.h_bwd:.12f} "
                f"{ev.k_classical:.12f} {ev.v_classical:.12f} {ev.trace_term:.12f} {ev.coherent_term:.12f} "
                f"{1 if ev.was_clamped else 0}\n"
            )

    try:
        import matplotlib.pyplot as plt
        data = np.loadtxt(out_path, skiprows=1)
        if data.ndim == 1 and data.shape[0] >= 2:
            data = data.reshape(1, -1)
        plt.figure(figsize=(7, 5))
        plt.plot(data[:, 0], data[:, 1], linewidth=1.5, label="H_total")
        plt.xlabel(r"$R_{AB}$ ($\AA$)")
        plt.ylabel("Energy (kcal/mol)")
        plt.title("Frozen-Geometry FBTS Energy Scan")
        plt.tight_layout()
        plt.savefig(plot_path, dpi=180)
        plt.close()
    except Exception:
        pass


def main() -> None:
    args = parse_args()
    use_numba = NUMBA_AVAILABLE and (not args.disable_numba)
    if args.steps < 0:
        raise ValueError("--steps must be >= 0.")
    if args.write_frequency <= 0:
        raise ValueError("--write-frequency must be > 0.")
    if args.log_stride is not None and args.log_stride <= 0:
        raise ValueError("--log-stride must be > 0 when provided.")
    if args.fixed_rab_match_tol <= 0.0:
        raise ValueError("--fixed-rab-match-tol must be > 0.")
    if args.fixed_rab and args.fixed_rab_value <= 0.0:
        raise ValueError("--fixed-rab-value must be > 0 when --fixed-rab is enabled.")
    log_stride = args.log_stride if args.log_stride is not None else args.write_frequency
    write_matrix_logs = True
    write_force_logs = args.run_mode == "debug"

    sites, n_solvent_molecules = load_restart_snapshot(args.restart_input)
    model = load_diabatic_model(args.diabatic_json)
    n_grid = infer_diabatic_grid_size(model)
    spline_data = build_diabatic_spline_data(model)
    fixed_slice: FixedDiabaticSlice | None = None
    if args.fixed_rab:
        fixed_slice = select_fixed_diabatic_slice(model, args.fixed_rab_value, args.fixed_rab_match_tol)
        enforce_ab_distance_constraint(sites, args.fixed_rab_value)
        enforce_ab_velocity_constraint(sites)

    # Dimensionless coherent variables sampled from N(0, 1).
    coherent_sigma = 1.0
    if args.coherent_seed is None:
        coherent_seed_used = int(np.random.SeedSequence().generate_state(1, dtype=np.uint64)[0])
    else:
        coherent_seed_used = int(args.coherent_seed)
    rng = np.random.default_rng(coherent_seed_used)
    p_fwd = rng.normal(loc=0.0, scale=coherent_sigma, size=model.n_states)
    q_fwd = rng.normal(loc=0.0, scale=coherent_sigma, size=model.n_states)
    p_bwd = rng.normal(loc=0.0, scale=coherent_sigma, size=model.n_states)
    q_bwd = rng.normal(loc=0.0, scale=coherent_sigma, size=model.n_states)
    p_fwd0 = p_fwd.copy()
    q_fwd0 = q_fwd.copy()
    p_bwd0 = p_bwd.copy()
    q_bwd0 = q_bwd.copy()

    init_state_1based = args.initial_diabatic_state
    if init_state_1based < 1 or init_state_1based > model.n_states:
        raise ValueError(
            f"--initial-diabatic-state must be in [1, {model.n_states}], got {init_state_1based}."
        )
    init_state_0based = init_state_1based - 1
    obs_weight = fbts_observable_prefactor_weight(p_fwd0, q_fwd0, p_bwd0, q_bwd0, init_state_0based)

    prefactor = 0.5

    if args.scan_rab:
        run_frozen_rab_scan(
            sites=sites,
            n_solvent_molecules=n_solvent_molecules,
            spline_data=spline_data,
            p_fwd=p_fwd,
            q_fwd=q_fwd,
            p_bwd=p_bwd,
            q_bwd=q_bwd,
            use_traceless=args.traceless_diabatic,
            use_numba=use_numba,
            fixed_slice=fixed_slice,
            rmin=args.scan_rab_min,
            rmax=args.scan_rab_max,
            rstep=args.scan_rab_step,
            out_path=args.scan_rab_output,
            plot_path=args.scan_rab_plot,
        )

    eval_res = evaluate_hamiltonian(
        sites,
        n_solvent_molecules,
        spline_data,
        p_fwd,
        q_fwd,
        p_bwd,
        q_bwd,
        args.traceless_diabatic,
        use_numba,
        fixed_slice,
    )
    force_res = compute_force_components(
        sites=sites,
        n_solvent_molecules=n_solvent_molecules,
        spline_data=spline_data,
        p_fwd=p_fwd,
        q_fwd=q_fwd,
        p_bwd=p_bwd,
        q_bwd=q_bwd,
        use_traceless=args.traceless_diabatic,
        delta_ang=args.fd_step_ang,
        force_mode=args.force_mode,
        use_numba=use_numba,
        fixed_slice=fixed_slice,
    )

    if args.force_check:
        fd_ref = compute_force_components(
            sites=sites,
            n_solvent_molecules=n_solvent_molecules,
            spline_data=spline_data,
            p_fwd=p_fwd,
            q_fwd=q_fwd,
            p_bwd=p_bwd,
            q_bwd=q_bwd,
            use_traceless=args.traceless_diabatic,
            delta_ang=args.fd_step_ang,
            force_mode="fd",
            use_numba=use_numba,
            fixed_slice=fixed_slice,
        )
        an_ref = compute_force_components(
            sites=sites,
            n_solvent_molecules=n_solvent_molecules,
            spline_data=spline_data,
            p_fwd=p_fwd,
            q_fwd=q_fwd,
            p_bwd=p_bwd,
            q_bwd=q_bwd,
            use_traceless=args.traceless_diabatic,
            delta_ang=args.fd_step_ang,
            force_mode="analytic",
            use_numba=use_numba,
            fixed_slice=fixed_slice,
        )

        rms_total, max_total = rms_and_max_abs_diff(an_ref.total, fd_ref.total)
        rms_class, max_class = rms_and_max_abs_diff(an_ref.classical, fd_ref.classical)
        rms_trace, max_trace = rms_and_max_abs_diff(an_ref.trace, fd_ref.trace)
        rms_coh, max_coh = rms_and_max_abs_diff(an_ref.coherent, fd_ref.coherent)

        print("FBTS force check (analytic vs fd)")
        print(f"RMS abs diff total: {rms_total:.6e} kcal/mol/Angstrom")
        print(f"MAX abs diff total: {max_total:.6e} kcal/mol/Angstrom")
        print(f"RMS abs diff classical: {rms_class:.6e} kcal/mol/Angstrom")
        print(f"MAX abs diff classical: {max_class:.6e} kcal/mol/Angstrom")
        print(f"RMS abs diff trace: {rms_trace:.6e} kcal/mol/Angstrom")
        print(f"MAX abs diff trace: {max_trace:.6e} kcal/mol/Angstrom")
        print(f"RMS abs diff coherent: {rms_coh:.6e} kcal/mol/Angstrom")
        print(f"MAX abs diff coherent: {max_coh:.6e} kcal/mol/Angstrom")
        print(
            f"Tolerances: rms<={args.force_check_rms_tol:.6e}, "
            f"max<={args.force_check_max_tol:.6e} kcal/mol/Angstrom"
        )

        ok = (rms_total <= args.force_check_rms_tol) and (max_total <= args.force_check_max_tol)
        if not ok:
            raise SystemExit(2)
        return

    pair_idx = solvent_pair_indices(sites, n_solvent_molecules)
    if write_matrix_logs:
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
    if write_force_logs:
        args.forces_log.write_text(
            " ".join(
                [
                    "step",
                    "time_fs",
                    "site_index",
                    "site_type",
                    "fx_total",
                    "fy_total",
                    "fz_total",
                    "fx_classical",
                    "fy_classical",
                    "fz_classical",
                    "fx_trace",
                    "fy_trace",
                    "fz_trace",
                    "fx_coherent",
                    "fy_coherent",
                    "fz_coherent",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        args.projected_force_log.write_text(
            "step time_fs R_AB F_R_total F_R_classical F_R_trace F_R_coherent\n",
            encoding="utf-8",
        )
    args.trajectory.write_text("", encoding="utf-8")
    args.energy_log.write_text(
        "step time_fs K_classical V_classical trace_term coherent_term H_fwd H_bwd H_total R_AB\n",
        encoding="utf-8",
    )
    args.observables_log.write_text(
        "step time_fs E_spol_classical d_com_classical "
        "fbts_identity_estimator_re fbts_identity_estimator_im "
        "weighted_fbts_identity_estimator_re weighted_fbts_identity_estimator_im\n",
        encoding="utf-8",
    )
    pop_header = ["step", "time_fs"]
    for l in range(model.n_states):
        pop_header.append(f"pop_{l + 1}_re")
        pop_header.append(f"pop_{l + 1}_im")
    args.populations_log.write_text(" ".join(pop_header) + "\n", encoding="utf-8")

    dt_fs = args.dt_fs
    dt_ps = dt_fs * 1.0e-3
    # Dimensionless coherent propagation: no explicit hbar in p/q update factors.
    pq_fac = dt_ps

    for step in range(args.steps + 1):
        eval_res = evaluate_hamiltonian(
            sites,
            n_solvent_molecules,
            spline_data,
            p_fwd,
            q_fwd,
            p_bwd,
            q_bwd,
            args.traceless_diabatic,
            use_numba,
            fixed_slice,
        )
        force_res = compute_force_components(
            sites=sites,
            n_solvent_molecules=n_solvent_molecules,
            spline_data=spline_data,
            p_fwd=p_fwd,
            q_fwd=q_fwd,
            p_bwd=p_bwd,
            q_bwd=q_bwd,
            use_traceless=args.traceless_diabatic,
            delta_ang=args.fd_step_ang,
            force_mode=args.force_mode,
            use_numba=use_numba,
            fixed_slice=fixed_slice,
        )

        do_log_write = (step % log_stride) == 0
        do_traj_write = (step % args.write_frequency) == 0

        if do_log_write and write_matrix_logs:
            tr_h_eff = float(np.trace(eval_res.h_eff))
            tr_h_base = float(np.trace(eval_res.h_base))
            tr_h_dia = float(np.trace(eval_res.h_dia))
            tr_v_coupling = float(np.trace(eval_res.v_coupling))

            row = [str(step), f"{step * dt_fs:.6f}"]
            row += [f"{v:.10f}" for v in flatten_matrix_row_major(eval_res.h_eff)]
            row += [f"{v:.10f}" for v in flatten_matrix_row_major(eval_res.h_base)]
            row += [f"{v:.10f}" for v in flatten_matrix_row_major(eval_res.h_dia)]
            row += [f"{v:.10f}" for v in flatten_matrix_row_major(eval_res.v_coupling)]
            row += [f"{tr_h_eff:.10f}", f"{tr_h_base:.10f}", f"{tr_h_dia:.10f}", f"{tr_v_coupling:.10f}"]
            with args.h_eff_log.open("a", encoding="utf-8") as f:
                f.write(" ".join(row) + "\n")

            coh_row = [str(step), f"{step * dt_fs:.6f}"]
            coh_row += [f"{float(v):.10f}" for v in p_fwd]
            coh_row += [f"{float(v):.10f}" for v in q_fwd]
            coh_row += [f"{float(v):.10f}" for v in p_bwd]
            coh_row += [f"{float(v):.10f}" for v in q_bwd]
            with args.coherent_vars_log.open("a", encoding="utf-8") as f:
                f.write(" ".join(coh_row) + "\n")

            if write_force_logs:
                with args.forces_log.open("a", encoding="utf-8") as f:
                    for i, site in enumerate(sites):
                        row_f = [
                            str(step),
                            f"{step * dt_fs:.6f}",
                            str(i),
                            site.site_type,
                            f"{force_res.total[i, 0]:.10f}",
                            f"{force_res.total[i, 1]:.10f}",
                            f"{force_res.total[i, 2]:.10f}",
                            f"{force_res.classical[i, 0]:.10f}",
                            f"{force_res.classical[i, 1]:.10f}",
                            f"{force_res.classical[i, 2]:.10f}",
                            f"{force_res.trace[i, 0]:.10f}",
                            f"{force_res.trace[i, 1]:.10f}",
                            f"{force_res.trace[i, 2]:.10f}",
                            f"{force_res.coherent[i, 0]:.10f}",
                            f"{force_res.coherent[i, 1]:.10f}",
                            f"{force_res.coherent[i, 2]:.10f}",
                        ]
                        f.write(" ".join(row_f) + "\n")

                f_rt, f_rc, f_rr, f_rq, rab = projected_rab_force_components(sites, force_res)
                with args.projected_force_log.open("a", encoding="utf-8") as f:
                    f.write(
                        f"{step} {step * dt_fs:.6f} {rab:.10f} {f_rt:.10f} {f_rc:.10f} {f_rr:.10f} {f_rq:.10f}\n"
                    )
                print(
                    f"projF step={step} R_AB={rab:.6f} "
                    f"Ftot={f_rt:.6f} Fclass={f_rc:.6f} Ftrace={f_rr:.6f} Fcoh={f_rq:.6f}"
                )

        if do_log_write:
            with args.energy_log.open("a", encoding="utf-8") as f:
                f.write(
                    f"{step} {step * dt_fs:.6f} {eval_res.k_classical:.10f} {eval_res.v_classical:.10f} "
                    f"{eval_res.trace_term:.10f} {eval_res.coherent_term:.10f} "
                    f"{eval_res.h_fwd:.10f} {eval_res.h_bwd:.10f} {eval_res.h_total:.10f} {eval_res.r_ab:.10f}\n"
                )
            e_spol_classical, d_com_classical = compute_classical_observables(sites, n_solvent_molecules)
            ident = fbts_identity_estimator(p_fwd, q_fwd, p_bwd, q_bwd)
            weighted_ident = obs_weight * ident
            with args.observables_log.open("a", encoding="utf-8") as f:
                f.write(
                    f"{step} {step * dt_fs:.6f} {e_spol_classical:.10f} {d_com_classical:.10f} "
                    f"{ident.real:.10f} {ident.imag:.10f} "
                    f"{weighted_ident.real:.10f} {weighted_ident.imag:.10f}\n"
                )
            pop_all = fbts_population_estimators_all(p_fwd, q_fwd, p_bwd, q_bwd, obs_weight)
            with args.populations_log.open("a", encoding="utf-8") as f:
                row = [str(step), f"{step * dt_fs:.6f}"]
                for val in pop_all:
                    row.append(f"{float(np.real(val)):.10f}")
                    row.append(f"{float(np.imag(val)):.10f}")
                f.write(" ".join(row) + "\n")

        if do_traj_write:
            append_xyz_frame(
                args.trajectory,
                sites,
                (
                    f"step={step} time_fs={step * dt_fs:.3f} "
                    f"H_total={eval_res.h_total:.6f} H_fwd={eval_res.h_fwd:.6f} H_bwd={eval_res.h_bwd:.6f}"
                ),
            )

        if eval_res.was_clamped:
            break
        if step == args.steps:
            break

        # Half-kick for classical velocities with current forces.
        for i, site in enumerate(sites):
            inv_m = 1.0 / site.mass_amu
            site.velocity_ang_fs[0] += 0.5 * dt_fs * force_res.total[i, 0] * KCAL_MOL_ANG_TO_AMU_ANG_FS2 * inv_m
            site.velocity_ang_fs[1] += 0.5 * dt_fs * force_res.total[i, 1] * KCAL_MOL_ANG_TO_AMU_ANG_FS2 * inv_m
            site.velocity_ang_fs[2] += 0.5 * dt_fs * force_res.total[i, 2] * KCAL_MOL_ANG_TO_AMU_ANG_FS2 * inv_m

        # Half-kick for coherent p variables.
        p_fwd = p_fwd - 0.5 * pq_fac * (eval_res.h_eff @ q_fwd)
        p_bwd = p_bwd - 0.5 * pq_fac * (eval_res.h_eff @ q_bwd)

        # Drift nuclei.
        for site in sites:
            site.position_angstrom[0] += dt_fs * site.velocity_ang_fs[0]
            site.position_angstrom[1] += dt_fs * site.velocity_ang_fs[1]
            site.position_angstrom[2] += dt_fs * site.velocity_ang_fs[2]
        enforce_solvent_bond_constraints(sites, pair_idx, args.bond_distance)
        if args.fixed_rab:
            enforce_ab_distance_constraint(sites, args.fixed_rab_value)

        # Evaluate at t+dt geometry (with p at half-step), then drift q.
        eval_mid = evaluate_hamiltonian(
            sites,
            n_solvent_molecules,
            spline_data,
            p_fwd,
            q_fwd,
            p_bwd,
            q_bwd,
            args.traceless_diabatic,
            use_numba,
            fixed_slice,
        )
        q_fwd = q_fwd + pq_fac * (eval_mid.h_eff @ p_fwd)
        q_bwd = q_bwd + pq_fac * (eval_mid.h_eff @ p_bwd)

        # Final half-kick for p using q(t+dt).
        p_fwd = p_fwd - 0.5 * pq_fac * (eval_mid.h_eff @ q_fwd)
        p_bwd = p_bwd - 0.5 * pq_fac * (eval_mid.h_eff @ q_bwd)

        # New forces with updated geometry and coherent variables, then classical half-kick.
        force_new = compute_force_components(
            sites=sites,
            n_solvent_molecules=n_solvent_molecules,
            spline_data=spline_data,
            p_fwd=p_fwd,
            q_fwd=q_fwd,
            p_bwd=p_bwd,
            q_bwd=q_bwd,
            use_traceless=args.traceless_diabatic,
            delta_ang=args.fd_step_ang,
            force_mode=args.force_mode,
            use_numba=use_numba,
            fixed_slice=fixed_slice,
        )
        for i, site in enumerate(sites):
            inv_m = 1.0 / site.mass_amu
            site.velocity_ang_fs[0] += 0.5 * dt_fs * force_new.total[i, 0] * KCAL_MOL_ANG_TO_AMU_ANG_FS2 * inv_m
            site.velocity_ang_fs[1] += 0.5 * dt_fs * force_new.total[i, 1] * KCAL_MOL_ANG_TO_AMU_ANG_FS2 * inv_m
            site.velocity_ang_fs[2] += 0.5 * dt_fs * force_new.total[i, 2] * KCAL_MOL_ANG_TO_AMU_ANG_FS2 * inv_m
        enforce_solvent_velocity_constraints(sites, pair_idx)
        if args.fixed_rab:
            enforce_ab_velocity_constraint(sites)
        if args.remove_com_momentum:
            remove_net_linear_momentum(sites)

    trace_h_eff = float(np.trace(eval_res.h_eff))
    trace_h_base = float(np.trace(eval_res.h_base))
    trace_h_dia = float(np.trace(eval_res.h_dia))
    trace_v_coupling = float(np.trace(eval_res.v_coupling))

    print("FBTS input initialization successful.")
    print(f"Restart file: {args.restart_input}")
    print(f"Number of classical sites loaded (proton excluded): {len(sites)}")
    print(f"Number of solvent molecules: {n_solvent_molecules}")
    print(f"Diabatic file: {args.diabatic_json}")
    print(f"Number of diabatic states: {model.n_states}")
    print(f"Number of R_AB points: {len(model.r_values)}")
    print(f"Diabatic grid size (r_AH points): {n_grid}")
    print(f"Current R_AB from classical geometry: {eval_res.r_ab:.6f} Angstrom")
    print(f"hbar (kcal/mol*ps): {HBAR_KCAL_MOL_PS:.12f}")
    print(f"K_classical: {eval_res.k_classical:.10f} kcal/mol")
    print(f"V_classical: {eval_res.v_classical:.10f} kcal/mol")
    print(f"Diabatic mode: {'traceless' if args.traceless_diabatic else 'raw'}")
    print(f"Tr(h_dia): {trace_h_dia:.10f} kcal/mol")
    print(f"Tr(h_base): {trace_h_base:.10f} kcal/mol")
    print(f"Tr(V_coupling): {trace_v_coupling:.10f} kcal/mol")
    print(f"Tr(h_eff): {trace_h_eff:.10f} kcal/mol")
    print(f"FBTS coherent energy prefactor: {prefactor:.10f}")
    print(f"Coherent variable sampling: independent Gaussian N(0, 1), sigma={coherent_sigma:.10f}")
    print(f"Coherent sampling seed: {coherent_seed_used}")
    print(f"Initial diabatic state (1-based): {init_state_1based}")
    print(f"Observable prefactor weight: {obs_weight.real:.10f}{obs_weight.imag:+.10f}j")
    if args.fixed_rab:
        assert fixed_slice is not None
        print(
            f"Fixed R_AB mode: enabled (target={args.fixed_rab_value:.6f} Angstrom, "
            f"selected_tabulated={fixed_slice.r_ab_selected:.6f} Angstrom, "
            f"match_tol={args.fixed_rab_match_tol:.6f})"
        )
    else:
        print("Fixed R_AB mode: disabled")
    print(f"Numba acceleration: {'enabled' if use_numba else 'disabled'}")
    print(f"Run mode: {args.run_mode}")
    print(f"Force mode: {args.force_mode}")
    print(f"FD displacement: {args.fd_step_ang:.3e} Angstrom")
    print(f"H_fwd: {eval_res.h_fwd:.10f} kcal/mol")
    print(f"H_bwd: {eval_res.h_bwd:.10f} kcal/mol")
    print(f"H_total: {eval_res.h_total:.10f} kcal/mol")
    print(f"Trajectory: {args.trajectory}")
    print(f"Energy log: {args.energy_log}")
    print(f"Observables log: {args.observables_log}")
    print(f"Populations log: {args.populations_log}")
    if write_matrix_logs:
        print(f"Effective Hamiltonian log: {args.h_eff_log}")
        print(f"Coherent-state variables log: {args.coherent_vars_log}")
    if write_force_logs:
        print(f"Forces log: {args.forces_log}")
        print(f"Projected R_AB force log: {args.projected_force_log}")
    else:
        print("Heavy force diagnostics logs: disabled in production mode")
    if args.scan_rab:
        print(f"Frozen R_AB scan output: {args.scan_rab_output}")
        print(f"Frozen R_AB scan plot: {args.scan_rab_plot}")
    if eval_res.was_clamped:
        print(
            "R_AB is outside diabatic tabulation range. Values were clamped to edge for evaluation; "
            "terminating cleanly because model validity is out of range."
        )
        return
    print(
        f"Runtime controls (CLI): steps={args.steps}, dt_fs={args.dt_fs}, "
        f"write_frequency={args.write_frequency}, log_stride={log_stride}"
    )
    print("FBTS propagation completed.")


if __name__ == "__main__":
    main()
