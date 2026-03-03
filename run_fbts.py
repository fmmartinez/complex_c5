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
from pathlib import Path
from typing import Any, Dict, List, Tuple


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
    points: List[DiabaticPoint]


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

    return DiabaticModel(n_states=n_states, r_values=r_values, points=points)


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


def main() -> None:
    args = parse_args()

    sites, n_solvent_molecules = load_restart_snapshot(args.restart_input)
    model = load_diabatic_model(args.diabatic_json)
    n_grid = infer_diabatic_grid_size(model)

    print("FBTS input initialization successful.")
    print(f"Restart file: {args.restart_input}")
    print(f"Number of classical sites loaded (proton excluded): {len(sites)}")
    print(f"Number of solvent molecules: {n_solvent_molecules}")
    print(f"Diabatic file: {args.diabatic_json}")
    print(f"Number of diabatic states: {model.n_states}")
    print(f"Number of R_AB points: {len(model.r_values)}")
    print(f"Diabatic grid size (r_AH points): {n_grid}")
    print(
        f"Runtime controls (CLI): steps={args.steps}, dt_fs={args.dt_fs}, "
        f"write_frequency={args.write_frequency}"
    )
    print("Next step: wire FBTS propagation using these loaded structures.")


if __name__ == "__main__":
    main()
