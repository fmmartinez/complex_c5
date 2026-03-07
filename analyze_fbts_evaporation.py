#!/usr/bin/env python3
"""Detect solvent evaporation events in completed FBTS runs.

Method (graph-based, translation/rotation invariant):
- Build solvent molecule COMs and A-B complex COM at each frame.
- Build a connectivity graph:
  - solvent-solvent edge if COM distance <= edge_cutoff
  - solvent-anchor edge if solvent COM to AB COM <= edge_cutoff
- A solvent is considered evaporated when it stays disconnected from the
  anchor-connected component for `min_persist_frames` consecutive frames.

Only runs under each selected batch's completed/ directory are analyzed.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import re
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

import numpy as np


TIME_RE = re.compile(r"time_fs=([-+0-9.eE]+)")


@dataclass
class Topology:
    n_solvent_molecules: int
    n_sites: int
    solvent_mol_ids: List[int]
    solvent_site_indices_by_mol: List[np.ndarray]
    solvent_site_massfrac_by_mol: List[np.ndarray]
    ab_indices: np.ndarray
    ab_massfrac: np.ndarray


@dataclass
class RunEvaporationResult:
    batch_dir: str
    run_dir: str
    trajectory_path: str
    n_frames: int
    evaporated: bool
    first_evap_frame: Optional[int]
    first_evap_time_fs: Optional[float]
    evaporated_molecule_ids: List[int]
    max_solvent_com_distance_to_ab_ang: float
    edge_cutoff_ang: float
    min_persist_frames: int


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Detect evaporation events from completed FBTS trajectories.")
    p.add_argument(
        "--root",
        type=Path,
        default=Path("fbts_ensemble_runs"),
        help="Root directory containing ensemble batch directories (default: fbts_ensemble_runs).",
    )
    p.add_argument(
        "--batches",
        nargs="+",
        required=True,
        help="Batch directories to analyze (relative to --root or absolute).",
    )
    p.add_argument(
        "--restart-input",
        type=Path,
        default=Path("restart_snapshot.json"),
        help="Restart snapshot used to reconstruct molecule topology (default: restart_snapshot.json).",
    )
    p.add_argument(
        "--trajectory-name",
        type=str,
        default="fbts_nve.xyz",
        help="Trajectory filename inside each run directory (default: fbts_nve.xyz).",
    )
    p.add_argument(
        "--edge-cutoff-ang",
        type=float,
        default=6.0,
        help="COM connectivity cutoff in Angstrom (default: 6.0).",
    )
    p.add_argument(
        "--min-persist-frames",
        type=int,
        default=5,
        help="Consecutive disconnected frames required to mark evaporation (default: 5).",
    )
    p.add_argument(
        "--output-csv",
        type=Path,
        default=Path("fbts_evaporation_summary.csv"),
        help="Output CSV path (default: fbts_evaporation_summary.csv).",
    )
    p.add_argument(
        "--output-json",
        type=Path,
        default=Path("fbts_evaporation_summary.json"),
        help="Output JSON path (default: fbts_evaporation_summary.json).",
    )
    p.add_argument(
        "--output-non-evap-runs",
        type=Path,
        default=Path("fbts_non_evaporated_runs.txt"),
        help="Output text file listing non-evaporated run directories (default: fbts_non_evaporated_runs.txt).",
    )
    p.add_argument(
        "--move-evaporated",
        action="store_true",
        help=(
            "Move evaporated runs from completed/ to completed_evaporated/ inside each batch "
            "after analysis (default: off)."
        ),
    )
    return p.parse_args()


def resolve_batch_paths(root: Path, batch_args: Iterable[str]) -> List[Path]:
    out: List[Path] = []
    for token in batch_args:
        b = Path(token)
        if not b.is_absolute():
            b = root / b
        b = b.resolve()
        if not b.exists() or not b.is_dir():
            raise FileNotFoundError(f"Batch directory not found: {b}")
        out.append(b)
    return out


def iter_completed_run_dirs(batch_dirs: Iterable[Path]) -> Iterator[Tuple[Path, Path]]:
    for batch in batch_dirs:
        completed = batch / "completed"
        if not completed.exists() or not completed.is_dir():
            continue
        for run_dir in sorted(completed.iterdir()):
            if run_dir.is_dir():
                yield batch, run_dir


def build_topology(restart_path: Path) -> Topology:
    payload = json.loads(restart_path.read_text(encoding="utf-8"))
    n_solv = int(payload["n_solvent_molecules"])
    raw_sites = payload["sites"]
    sites = [s for s in raw_sites if str(s["site_type"]) != "H"]

    solvent_by_mol: Dict[int, List[int]] = {}
    for i, s in enumerate(sites):
        mol = int(s["molecule_id"])
        if mol < n_solv:
            solvent_by_mol.setdefault(mol, []).append(i)

    solvent_mol_ids = sorted(solvent_by_mol.keys())
    if len(solvent_mol_ids) != n_solv:
        raise ValueError(
            f"Restart topology mismatch: expected {n_solv} solvent molecules, found {len(solvent_mol_ids)}"
        )

    solvent_site_indices_by_mol: List[np.ndarray] = []
    solvent_site_massfrac_by_mol: List[np.ndarray] = []
    for mol in solvent_mol_ids:
        idx = np.asarray(solvent_by_mol[mol], dtype=int)
        masses = np.asarray([float(sites[i]["mass_amu"]) for i in idx], dtype=float)
        if float(np.sum(masses)) <= 0.0:
            raise ValueError(f"Non-positive solvent molecule mass for molecule id {mol}")
        solvent_site_indices_by_mol.append(idx)
        solvent_site_massfrac_by_mol.append(masses / np.sum(masses))

    ab_idx: List[int] = []
    ab_mass: List[float] = []
    for i, s in enumerate(sites):
        st = str(s["site_type"])
        if st in {"A", "B"}:
            ab_idx.append(i)
            ab_mass.append(float(s["mass_amu"]))
    if len(ab_idx) != 2:
        raise ValueError("Expected exactly two heavy complex sites A and B in restart topology.")
    ab_mass_arr = np.asarray(ab_mass, dtype=float)
    if float(np.sum(ab_mass_arr)) <= 0.0:
        raise ValueError("Non-positive A/B total mass in restart topology.")

    return Topology(
        n_solvent_molecules=n_solv,
        n_sites=len(sites),
        solvent_mol_ids=solvent_mol_ids,
        solvent_site_indices_by_mol=solvent_site_indices_by_mol,
        solvent_site_massfrac_by_mol=solvent_site_massfrac_by_mol,
        ab_indices=np.asarray(ab_idx, dtype=int),
        ab_massfrac=ab_mass_arr / np.sum(ab_mass_arr),
    )


def parse_time_fs(comment: str, fallback_frame: int) -> float:
    m = TIME_RE.search(comment)
    if m is None:
        return float(fallback_frame)
    try:
        return float(m.group(1))
    except ValueError:
        return float(fallback_frame)


def iter_xyz_frames(path: Path, n_sites_expected: int) -> Iterator[Tuple[int, float, np.ndarray]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    i = 0
    frame = 0
    n_lines = len(lines)
    while i < n_lines:
        if not lines[i].strip():
            i += 1
            continue
        try:
            n_atoms = int(lines[i].strip())
        except ValueError as exc:
            raise ValueError(f"Invalid XYZ atom count at line {i+1} in {path}") from exc
        if n_atoms != n_sites_expected:
            raise ValueError(
                f"XYZ atom count mismatch in {path}: frame {frame}, got {n_atoms}, expected {n_sites_expected}"
            )
        if i + 1 >= n_lines:
            raise ValueError(f"Truncated XYZ comment line in {path} at frame {frame}")
        comment = lines[i + 1]
        time_fs = parse_time_fs(comment, frame)

        start = i + 2
        end = start + n_atoms
        if end > n_lines:
            raise ValueError(f"Truncated XYZ frame in {path} at frame {frame}")

        pos = np.zeros((n_atoms, 3), dtype=float)
        for j, ln in enumerate(lines[start:end]):
            parts = ln.split()
            if len(parts) < 4:
                raise ValueError(f"Malformed XYZ coordinate line in {path}: '{ln}'")
            pos[j, 0] = float(parts[1])
            pos[j, 1] = float(parts[2])
            pos[j, 2] = float(parts[3])

        yield frame, time_fs, pos
        frame += 1
        i = end


def solvent_coms(pos: np.ndarray, topo: Topology) -> np.ndarray:
    out = np.zeros((topo.n_solvent_molecules, 3), dtype=float)
    for m in range(topo.n_solvent_molecules):
        idx = topo.solvent_site_indices_by_mol[m]
        w = topo.solvent_site_massfrac_by_mol[m]
        out[m, :] = np.sum(pos[idx, :] * w[:, None], axis=0)
    return out


def ab_com(pos: np.ndarray, topo: Topology) -> np.ndarray:
    return np.sum(pos[topo.ab_indices, :] * topo.ab_massfrac[:, None], axis=0)


def connected_to_anchor(solvent_xyz: np.ndarray, anchor_xyz: np.ndarray, cutoff: float) -> np.ndarray:
    n = solvent_xyz.shape[0]
    diff_anchor = solvent_xyz - anchor_xyz[None, :]
    d_anchor = np.sqrt(np.sum(diff_anchor * diff_anchor, axis=1))
    anchor_conn = d_anchor <= cutoff

    diff = solvent_xyz[:, None, :] - solvent_xyz[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=2))
    adj = (dist <= cutoff)
    np.fill_diagonal(adj, False)

    connected = np.zeros(n, dtype=bool)
    stack = list(np.where(anchor_conn)[0])
    connected[anchor_conn] = True
    while stack:
        i = stack.pop()
        nbr = np.where(adj[i, :] & (~connected))[0]
        if nbr.size == 0:
            continue
        connected[nbr] = True
        stack.extend(int(x) for x in nbr)
    return connected


def analyze_run(run_dir: Path, batch_dir: Path, topo: Topology, trajectory_name: str, cutoff: float, min_persist: int) -> RunEvaporationResult:
    traj = run_dir / trajectory_name
    if not traj.exists():
        raise FileNotFoundError(f"Missing trajectory file: {traj}")

    n_solv = topo.n_solvent_molecules
    streak = np.zeros(n_solv, dtype=int)
    evaporated_set: set[int] = set()
    first_evap_frame: Optional[int] = None
    first_evap_time: Optional[float] = None
    max_dist = 0.0
    n_frames = 0

    for frame_idx, time_fs, pos in iter_xyz_frames(traj, topo.n_sites):
        n_frames += 1
        solv = solvent_coms(pos, topo)
        anchor = ab_com(pos, topo)
        d = np.sqrt(np.sum((solv - anchor[None, :]) ** 2, axis=1))
        frame_max = float(np.max(d))
        if frame_max > max_dist:
            max_dist = frame_max

        conn = connected_to_anchor(solv, anchor, cutoff)
        disc = ~conn
        streak[disc] += 1
        streak[~disc] = 0

        newly_evap = np.where(streak >= min_persist)[0]
        if newly_evap.size > 0 and first_evap_frame is None:
            first_evap_frame = int(frame_idx)
            first_evap_time = float(time_fs)
        for idx in newly_evap:
            evaporated_set.add(topo.solvent_mol_ids[int(idx)])

    return RunEvaporationResult(
        batch_dir=str(batch_dir.resolve()),
        run_dir=str(run_dir.resolve()),
        trajectory_path=str(traj.resolve()),
        n_frames=n_frames,
        evaporated=(len(evaporated_set) > 0),
        first_evap_frame=first_evap_frame,
        first_evap_time_fs=first_evap_time,
        evaporated_molecule_ids=sorted(evaporated_set),
        max_solvent_com_distance_to_ab_ang=max_dist,
        edge_cutoff_ang=cutoff,
        min_persist_frames=min_persist,
    )


def write_csv(path: Path, rows: List[RunEvaporationResult]) -> None:
    header = [
        "batch_dir",
        "run_dir",
        "trajectory_path",
        "n_frames",
        "evaporated",
        "first_evap_frame",
        "first_evap_time_fs",
        "evaporated_molecule_ids",
        "max_solvent_com_distance_to_ab_ang",
        "edge_cutoff_ang",
        "min_persist_frames",
    ]
    lines = [",".join(header)]
    for r in rows:
        vals = [
            r.batch_dir,
            r.run_dir,
            r.trajectory_path,
            str(r.n_frames),
            str(r.evaporated),
            "" if r.first_evap_frame is None else str(r.first_evap_frame),
            "" if r.first_evap_time_fs is None else f"{r.first_evap_time_fs:.6f}",
            "|".join(str(x) for x in r.evaporated_molecule_ids),
            f"{r.max_solvent_com_distance_to_ab_ang:.10f}",
            f"{r.edge_cutoff_ang:.6f}",
            str(r.min_persist_frames),
        ]
        escaped = [f'"{v.replace("\"", "\"\"")}"' if ("," in v or '"' in v) else v for v in vals]
        lines.append(",".join(escaped))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def move_evaporated_runs(rows: List[RunEvaporationResult]) -> int:
    moved = 0
    for r in rows:
        if not r.evaporated:
            continue
        src = Path(r.run_dir)
        if not src.exists():
            continue
        batch_dir = Path(r.batch_dir)
        dst_parent = batch_dir / "completed_evaporated"
        dst_parent.mkdir(parents=True, exist_ok=True)
        dst = dst_parent / src.name
        if dst.exists():
            raise RuntimeError(f"Destination already exists while moving evaporated run: {dst}")
        src.rename(dst)
        r.run_dir = str(dst.resolve())
        r.trajectory_path = str((dst / Path(r.trajectory_path).name).resolve())
        moved += 1
    return moved


def main() -> None:
    args = parse_args()
    if args.edge_cutoff_ang <= 0.0:
        raise ValueError("--edge-cutoff-ang must be > 0.")
    if args.min_persist_frames <= 0:
        raise ValueError("--min-persist-frames must be > 0.")

    root = args.root.resolve()
    restart = args.restart_input.resolve()
    if not restart.exists():
        raise FileNotFoundError(f"Restart snapshot not found: {restart}")

    batches = resolve_batch_paths(root, args.batches)
    topo = build_topology(restart)

    results: List[RunEvaporationResult] = []
    for batch_dir, run_dir in iter_completed_run_dirs(batches):
        try:
            res = analyze_run(
                run_dir=run_dir,
                batch_dir=batch_dir,
                topo=topo,
                trajectory_name=args.trajectory_name,
                cutoff=float(args.edge_cutoff_ang),
                min_persist=int(args.min_persist_frames),
            )
            results.append(res)
        except Exception as exc:
            # Keep the tool robust over large ensembles; skip corrupt runs with a short notice.
            print(f"[warn] Skipping run due to parse/analyze failure: {run_dir} ({exc})")

    if not results:
        raise RuntimeError("No analyzable completed trajectories found.")

    results_sorted = sorted(results, key=lambda r: r.run_dir)
    moved = 0
    if args.move_evaporated:
        moved = move_evaporated_runs(results_sorted)
        results_sorted = sorted(results_sorted, key=lambda r: r.run_dir)

    out_csv = args.output_csv.resolve()
    out_json = args.output_json.resolve()
    out_non = args.output_non_evap_runs.resolve()

    write_csv(out_csv, results_sorted)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps([asdict(r) for r in results_sorted], indent=2), encoding="utf-8")

    non_evap = [r.run_dir for r in results_sorted if not r.evaporated]
    out_non.parent.mkdir(parents=True, exist_ok=True)
    out_non.write_text("\n".join(non_evap) + ("\n" if non_evap else ""), encoding="utf-8")

    n_total = len(results_sorted)
    n_evap = sum(1 for r in results_sorted if r.evaporated)
    n_non = n_total - n_evap

    print("FBTS evaporation analysis completed.")
    print(f"Batches analyzed: {len(batches)}")
    print(f"Completed runs analyzed: {n_total}")
    print(f"Evaporated runs: {n_evap}")
    print(f"Non-evaporated runs: {n_non}")
    if args.move_evaporated:
        print(f"Evaporated runs moved to completed_evaporated/: {moved}")
    print(f"CSV: {out_csv}")
    print(f"JSON: {out_json}")
    print(f"Non-evaporated run list: {out_non}")


if __name__ == "__main__":
    main()
