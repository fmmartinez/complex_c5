#!/usr/bin/env python3
"""Launch an ensemble of independent FBTS trajectories in parallel.

Features:
- Parallel process execution across available CPUs (or user-selected worker count).
- Pass-through of FBTS CLI arguments to run_fbts.py.
- Two completion policies:
  - keep-all: run exactly N attempts and keep all outcomes.
  - require-complete: keep launching attempts until N completed trajectories are collected.
- Per-attempt output isolation to avoid file collisions.
- Manifest outputs in both CSV and JSON formats.
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import time
from typing import Dict, List, Optional


DEFAULT_STEPS = 1000


@dataclass
class AttemptResult:
    attempt_id: int
    policy: str
    seed: int
    requested_steps: int
    final_step: Optional[int]
    status: str  # completed | early_stop | error
    accepted: bool
    exit_code: int
    wall_time_s: float
    run_dir: str
    command: str
    stdout_path: str
    stderr_path: str
    clamp_detected: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run an ensemble of FBTS trajectories in parallel. "
            "Unknown arguments are forwarded to run_fbts.py."
        )
    )
    parser.add_argument("--n-traj", type=int, required=True, help="Target number of trajectories (or completed trajectories for require-complete).")
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Maximum parallel workers (default: CPU count).",
    )
    parser.add_argument(
        "--policy",
        choices=["keep-all", "require-complete"],
        default="keep-all",
        help="Ensemble policy (default: keep-all).",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=None,
        help=(
            "Maximum attempts for require-complete policy (default: 10*n-traj). "
            "Ignored for keep-all."
        ),
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("fbts_ensemble_runs"),
        help="Output root directory for ensemble batches (default: fbts_ensemble_runs).",
    )
    parser.add_argument(
        "--run-label",
        type=str,
        default=None,
        help="Optional label appended to auto-created batch directory name.",
    )
    parser.add_argument(
        "--append-to",
        type=Path,
        default=None,
        help="Append new attempts to an existing ensemble batch directory.",
    )
    parser.add_argument(
        "--python-exe",
        type=str,
        default=sys.executable,
        help="Python executable used to launch run_fbts.py (default: current interpreter).",
    )
    parser.add_argument(
        "--run-fbts-script",
        type=Path,
        default=Path("run_fbts.py"),
        help="Path to run_fbts.py (default: run_fbts.py).",
    )

    known, passthrough = parser.parse_known_args()
    if passthrough and passthrough[0] == "--":
        passthrough = passthrough[1:]
    known.fbts_args = passthrough
    return known


def _read_int_env(name: str) -> Optional[int]:
    raw = os.environ.get(name)
    if raw is None:
        return None
    try:
        val = int(raw)
    except ValueError:
        return None
    return val if val > 0 else None


def detect_default_workers() -> tuple[int, str]:
    # Prefer explicit Slurm task allocation if present.
    slurm_cpus_per_task = _read_int_env("SLURM_CPUS_PER_TASK")
    if slurm_cpus_per_task is not None:
        return slurm_cpus_per_task, "SLURM_CPUS_PER_TASK"

    # Next prefer cpuset/affinity-constrained CPU visibility (common in schedulers/cgroups).
    try:
        affinity_count = len(os.sched_getaffinity(0))
        if affinity_count > 0:
            return affinity_count, "sched_getaffinity"
    except Exception:
        pass

    # Fallback to Slurm node-level CPU count if exported.
    slurm_cpus_on_node = _read_int_env("SLURM_CPUS_ON_NODE")
    if slurm_cpus_on_node is not None:
        return slurm_cpus_on_node, "SLURM_CPUS_ON_NODE"

    # Final fallback: host visible CPU count.
    return (os.cpu_count() or 1), "os.cpu_count"


def sanitize_label(label: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", label.strip())
    safe = safe.strip("._-")
    return safe or "run"


def resolve_batch_outdir(root_outdir: Path, run_label: Optional[str], append_to: Optional[Path]) -> tuple[Path, bool]:
    if append_to is not None:
        outdir = append_to if append_to.is_absolute() else (Path.cwd() / append_to)
        outdir = outdir.resolve()
        if not outdir.exists():
            raise FileNotFoundError(f"--append-to target does not exist: {outdir}")
        return outdir, True

    root = root_outdir if root_outdir.is_absolute() else (Path.cwd() / root_outdir)
    root.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"ens_{ts}"
    if run_label:
        name += f"_{sanitize_label(run_label)}"
    outdir = root / name
    suffix = 1
    while outdir.exists():
        outdir = root / f"{name}_{suffix:02d}"
        suffix += 1
    outdir.mkdir(parents=True, exist_ok=False)
    return outdir.resolve(), False


def discover_next_attempt_id(outdir: Path) -> int:
    pat = re.compile(r"^attempt_(\d{6,})$")
    max_id = 0
    for folder in ("attempts", "completed", "completed_evaporated", "early_stop", "error"):
        d = outdir / folder
        if not d.exists():
            continue
        for child in d.iterdir():
            if not child.is_dir():
                continue
            m = pat.match(child.name)
            if m is None:
                continue
            aid = int(m.group(1))
            if aid > max_id:
                max_id = aid
    return max_id + 1


def extract_int_flag(args: List[str], flag: str, default: int) -> int:
    value = default
    i = 0
    while i < len(args):
        tok = args[i]
        if tok == flag:
            if i + 1 < len(args):
                value = int(args[i + 1])
                i += 2
                continue
            break
        if tok.startswith(flag + "="):
            value = int(tok.split("=", 1)[1])
        i += 1
    return value


def extract_path_flag(args: List[str], flag: str, default: str) -> Path:
    value = default
    i = 0
    while i < len(args):
        tok = args[i]
        if tok == flag:
            if i + 1 < len(args):
                value = args[i + 1]
                i += 2
                continue
            break
        if tok.startswith(flag + "="):
            value = tok.split("=", 1)[1]
        i += 1
    p = Path(value)
    if not p.is_absolute():
        p = (Path.cwd() / p).resolve()
    return p


def backup_input_files_to_batch(outdir: Path, restart_input: Path, diabatic_json: Path, append_mode: bool) -> None:
    backups = [
        (restart_input, outdir / "restart_snapshot.json"),
        (diabatic_json, outdir / "diabatic_matrices.json"),
    ]
    for src, dst in backups:
        if not src.exists():
            raise FileNotFoundError(f"FBTS input file not found for batch backup: {src}")
        if dst.exists():
            if append_mode:
                continue
            raise FileExistsError(f"Refusing to overwrite existing batch backup file: {dst}")
        shutil.copy2(src, dst)


def parse_last_step(energy_log: Path) -> Optional[int]:
    if not energy_log.exists():
        return None
    last_step: Optional[int] = None
    with energy_log.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx == 0:
                continue
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split()
            if not parts:
                continue
            try:
                last_step = int(parts[0])
            except ValueError:
                continue
    return last_step


def build_command(
    python_exe: str,
    run_fbts_script: Path,
    fbts_args: List[str],
    run_dir: Path,
    seed: int,
) -> List[str]:
    # Append output paths at the end so these override any same-name flags in forwarded args.
    return [
        python_exe,
        str(run_fbts_script),
        *fbts_args,
        "--coherent-seed",
        str(seed),
        "--trajectory",
        str(run_dir / "fbts_nve.xyz"),
        "--energy-log",
        str(run_dir / "fbts_energy.log"),
        "--observables-log",
        str(run_dir / "fbts_observables.log"),
        "--populations-log",
        str(run_dir / "fbts_populations.log"),
        "--h-eff-log",
        str(run_dir / "fbts_effective_hamiltonian.log"),
        "--coherent-vars-log",
        str(run_dir / "fbts_coherent_state_vars.log"),
        "--forces-log",
        str(run_dir / "fbts_forces.log"),
        "--projected-force-log",
        str(run_dir / "fbts_rab_force_projection.log"),
    ]


def run_attempt(
    attempt_id: int,
    policy: str,
    seed: int,
    requested_steps: int,
    outdir: Path,
    python_exe: str,
    run_fbts_script: Path,
    fbts_args: List[str],
    cwd: Path,
) -> AttemptResult:
    attempts_dir = outdir / "attempts"
    attempts_dir.mkdir(parents=True, exist_ok=True)
    run_tmp = attempts_dir / f"attempt_{attempt_id:06d}"
    run_tmp.mkdir(parents=True, exist_ok=False)

    cmd = build_command(python_exe, run_fbts_script, fbts_args, run_tmp, seed)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    elapsed = time.perf_counter() - t0

    stdout_path = run_tmp / "stdout.log"
    stderr_path = run_tmp / "stderr.log"
    stdout_path.write_text(proc.stdout, encoding="utf-8")
    stderr_path.write_text(proc.stderr, encoding="utf-8")

    energy_log = run_tmp / "fbts_energy.log"
    final_step = parse_last_step(energy_log)
    clamp_detected = "outside diabatic tabulation range" in proc.stdout.lower()

    if proc.returncode != 0:
        status = "error"
    elif final_step is None:
        status = "error"
    elif final_step < requested_steps:
        status = "early_stop"
    else:
        status = "completed"

    status_dir = outdir / status
    status_dir.mkdir(parents=True, exist_ok=True)
    run_final = status_dir / run_tmp.name
    if run_final.exists():
        raise RuntimeError(f"Attempt directory collision detected: {run_final}")
    run_tmp.rename(run_final)

    return AttemptResult(
        attempt_id=attempt_id,
        policy=policy,
        seed=seed,
        requested_steps=requested_steps,
        final_step=final_step,
        status=status,
        accepted=False,
        exit_code=proc.returncode,
        wall_time_s=elapsed,
        run_dir=str(run_final.resolve()),
        command=" ".join(cmd),
        stdout_path=str((run_final / "stdout.log").resolve()),
        stderr_path=str((run_final / "stderr.log").resolve()),
        clamp_detected=clamp_detected,
    )


def load_existing_manifest_rows(outdir: Path) -> List[dict]:
    json_path = outdir / "ensemble_manifest.json"
    if not json_path.exists():
        return []
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if not isinstance(payload, list):
        return []
    rows: List[dict] = []
    for row in payload:
        if isinstance(row, dict):
            rows.append(row)
    return rows


def write_manifests(outdir: Path, rows: List[dict]) -> None:
    rows = sorted(rows, key=lambda x: int(x.get("attempt_id", 0)))

    json_path = outdir / "ensemble_manifest.json"
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    csv_path = outdir / "ensemble_manifest.csv"
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    else:
        csv_path.write_text("", encoding="utf-8")


def summarize(results: List[AttemptResult]) -> Dict[str, int]:
    counts = {"completed": 0, "early_stop": 0, "error": 0, "accepted": 0}
    for r in results:
        counts[r.status] += 1
        if r.accepted:
            counts["accepted"] += 1
    return counts


def main() -> None:
    args = parse_args()
    if args.n_traj <= 0:
        raise ValueError("--n-traj must be > 0.")
    if args.append_to is not None and args.run_label is not None:
        raise ValueError("--run-label cannot be used together with --append-to.")

    if args.max_workers is not None:
        workers = args.max_workers
        workers_source = "user --max-workers"
    else:
        workers, workers_source = detect_default_workers()
    if workers <= 0:
        raise ValueError("--max-workers must be > 0.")

    outdir, append_mode = resolve_batch_outdir(args.outdir, args.run_label, args.append_to)

    run_fbts_script: Path = args.run_fbts_script
    if not run_fbts_script.is_absolute():
        run_fbts_script = (Path.cwd() / run_fbts_script).resolve()
    if not run_fbts_script.exists():
        raise FileNotFoundError(f"run_fbts script not found: {run_fbts_script}")

    requested_steps = extract_int_flag(args.fbts_args, "--steps", DEFAULT_STEPS)
    restart_input = extract_path_flag(args.fbts_args, "--restart-input", "restart_snapshot.json")
    diabatic_json = extract_path_flag(args.fbts_args, "--diabatic-json", "diabatic_matrices.json")
    backup_input_files_to_batch(outdir, restart_input, diabatic_json, append_mode=append_mode)
    max_attempts = args.max_attempts
    if args.policy == "require-complete" and max_attempts is None:
        max_attempts = 10 * args.n_traj
    if max_attempts is None:
        max_attempts = args.n_traj
    if max_attempts <= 0:
        raise ValueError("--max-attempts must be > 0.")

    effective_workers = min(workers, args.n_traj)
    next_attempt_id = discover_next_attempt_id(outdir)
    print(
        f"Ensemble launch: n_traj={args.n_traj}, policy={args.policy}, "
        f"max_workers={effective_workers}, requested_steps={requested_steps}, max_attempts={max_attempts}"
    )
    print(f"Batch directory: {outdir}")
    print(f"Batch mode: {'append' if append_mode else 'new'}")
    print(f"Next attempt id: {next_attempt_id}")
    print(f"Batch input backup: restart={outdir / 'restart_snapshot.json'}")
    print(f"Batch input backup: diabatic={outdir / 'diabatic_matrices.json'}")
    print(f"Worker detection source: {workers_source}")
    if args.fbts_args:
        print("Forwarded FBTS args:", " ".join(args.fbts_args))

    results: List[AttemptResult] = []
    accepted_count = 0
    attempts_started = 0
    attempt_seq = next_attempt_id - 1

    futures: Dict[Future, int] = {}

    with ThreadPoolExecutor(max_workers=effective_workers) as pool:
        while True:
            if args.policy == "keep-all":
                remaining_to_start = args.n_traj - attempts_started
            else:
                remaining_needed = args.n_traj - accepted_count
                # Prevent overshooting accepted completions.
                remaining_to_start = remaining_needed - len(futures)

            can_start = min(max_attempts - attempts_started, max(0, remaining_to_start))
            while can_start > 0:
                attempt_seq += 1
                attempts_started += 1
                seed = secrets.randbits(64)
                fut = pool.submit(
                    run_attempt,
                    attempt_seq,
                    args.policy,
                    seed,
                    requested_steps,
                    outdir,
                    args.python_exe,
                    run_fbts_script,
                    args.fbts_args,
                    Path.cwd(),
                )
                futures[fut] = attempt_seq
                can_start -= 1

            if not futures:
                break

            done, _ = wait(set(futures.keys()), return_when=FIRST_COMPLETED)
            for fut in done:
                attempt_id = futures.pop(fut)
                res = fut.result()
                if args.policy == "keep-all":
                    res.accepted = res.status == "completed"
                else:
                    if res.status == "completed" and accepted_count < args.n_traj:
                        res.accepted = True
                        accepted_count += 1
                    else:
                        res.accepted = False
                results.append(res)
                print(
                    f"attempt={attempt_id} status={res.status} accepted={res.accepted} "
                    f"step={res.final_step} seed={res.seed} t={res.wall_time_s:.2f}s"
                )

            if args.policy == "keep-all" and attempts_started >= args.n_traj and not futures:
                break
            if args.policy == "require-complete":
                if accepted_count >= args.n_traj:
                    if not futures:
                        break
                if attempts_started >= max_attempts and not futures:
                    break

    existing_rows = load_existing_manifest_rows(outdir)
    launch_rows = [asdict(r) for r in results]
    all_rows = existing_rows + launch_rows
    write_manifests(outdir, all_rows)
    counts = summarize(results)
    total_counts = summarize(
        [
            AttemptResult(
                attempt_id=int(row.get("attempt_id", 0)),
                policy=str(row.get("policy", "")),
                seed=int(row.get("seed", 0)),
                requested_steps=int(row.get("requested_steps", 0)),
                final_step=(None if row.get("final_step", None) is None else int(row.get("final_step"))),
                status=str(row.get("status", "error")),
                accepted=bool(row.get("accepted", False)),
                exit_code=int(row.get("exit_code", 1)),
                wall_time_s=float(row.get("wall_time_s", 0.0)),
                run_dir=str(row.get("run_dir", "")),
                command=str(row.get("command", "")),
                stdout_path=str(row.get("stdout_path", "")),
                stderr_path=str(row.get("stderr_path", "")),
                clamp_detected=bool(row.get("clamp_detected", False)),
            )
            for row in all_rows
        ]
    )

    print("Ensemble finished.")
    print(
        f"this_launch: completed={counts['completed']} early_stop={counts['early_stop']} "
        f"error={counts['error']} accepted={counts['accepted']}"
    )
    print(
        f"cumulative: completed={total_counts['completed']} early_stop={total_counts['early_stop']} "
        f"error={total_counts['error']} accepted={total_counts['accepted']}"
    )
    print(f"Manifest JSON: {(outdir / 'ensemble_manifest.json').resolve()}")
    print(f"Manifest CSV: {(outdir / 'ensemble_manifest.csv').resolve()}")

    if args.policy == "require-complete" and counts["accepted"] < args.n_traj:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
