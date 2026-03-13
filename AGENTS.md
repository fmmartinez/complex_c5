# AGENTS.md

## Project Description
This repository models a proton-transfer cluster (phenol–trimethylamine in chloromethane solvent) with mixed quantum-classical dynamics.
- Classical subsystem: solvent + heavy sites A/B.
- Quantum subsystem: proton described via precomputed diabatic states along the A–B axis.
- Main production method: FBTS (Forward-Backward Trajectory Solution) with coherent-state variables.

## Tech Stack
- Python 3
- NumPy
- SciPy (spline interpolation)
- Numba (optional JIT acceleration)
- Matplotlib (analysis plotting)

Install dependencies:
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Repository Structure
- `generate_solvent_initial_config.py`: classical cluster preparation/equilibration and restart snapshot generation.
- `generate_adiabatic_states.py`: builds adiabatic proton states on the r_AH grid for tabulated R_AB.
- `generate_diabatic_from_adiabatic.py`: transforms adiabatic output into reduced diabatic matrices/states.
- `run_fbts.py`: single-trajectory FBTS simulation.
- `run_fbts_ensemble.py`: parallel launcher for many FBTS trajectories.
- `analyze_fbts_evaporation.py`: evaporation detection on completed runs; can optionally move evaporated runs to `completed_evaporated/`.
- `analyze_fbts_raw_classical_histograms.py`: aggregated raw + weighted histogram/KDE analysis (1D/2D).
- `analyze_fbts_ensemble_observables.py`: ensemble time-averaged observables/populations.
- `restart_snapshot.json`, `adiabatic_states.json`, `diabatic_matrices.json`: key input data artifacts.
- `fbts_ensemble_runs/`: ensemble outputs and analysis artifacts.

## Build / Run / Analyze Commands
Single FBTS run:
```bash
source .venv/bin/activate
python run_fbts.py --steps 1000 --dt-fs 0.1 --force-mode analytic --run-mode production
```

Single FBTS run with fixed-R_AB controlled mode:
```bash
python run_fbts.py --fixed-rab --fixed-rab-value 2.70 --fixed-rab-match-tol 0.005 --steps 1000 --dt-fs 0.1 --force-mode analytic --run-mode production
```

Ensemble launch:
```bash
python run_fbts_ensemble.py --n-traj 100 --policy keep-all --outdir fbts_ensemble_runs --steps 1000 --dt-fs 0.1 --force-mode analytic --run-mode production
```

Raw + weighted histogram analysis:
```bash
python analyze_fbts_raw_classical_histograms.py --root fbts_ensemble_runs --batches <batch_dir_1> [<batch_dir_2> ...]
```

Ensemble averaged time series:
```bash
python analyze_fbts_ensemble_observables.py --root fbts_ensemble_runs --batches <batch_dir_1> [<batch_dir_2> ...]
```

Evaporation filtering (optional move of evaporated runs out of `completed/`):
```bash
python analyze_fbts_evaporation.py --root fbts_ensemble_runs --batches <batch_dir_1> [<batch_dir_2> ...] --move-evaporated
```

## Coding Conventions
- Follow existing style in `run_fbts.py`: small pure helpers + explicit data flow.
- Use clear physical naming (`R_AB`, `r_AH`, `h_eff`, `E_spol`, etc.).
- Preserve units consistency:
  - length: Angstrom
  - time: fs (integration input), ps in some constants
  - energy: kcal/mol
- Do not silently change estimator definitions; expose alternatives as explicit columns/flags.
- Keep output columns stable; append new columns rather than reordering existing ones.

## Architectural Rules (Important)
- Proton is quantum in FBTS; do not reintroduce classical proton propagation in `run_fbts.py`.
- `run_fbts.py` must use `restart_snapshot.json` + `diabatic_matrices.json` as primary inputs.
- In fixed-R_AB mode (`--fixed-rab`), A-B distance is constrained and a single tabulated diabatic slice is used for the full trajectory (nearest point within tolerance, no per-step diabatic interpolation).
- Outside-tabulated R_AB behavior is clamp-and-terminate (model validity limit).
- Ensemble workflows rely on per-run isolated output paths; never allow output collisions.
- `run_fbts_ensemble.py` writes batch-level backups of `restart_snapshot.json` and `diabatic_matrices.json`; keep these with manifests for reproducibility.
- When appending to a batch, attempt IDs must be monotonic across `completed/`, `completed_evaporated/`, `early_stop/`, and `error/`.
- Analysis scripts aggregate only `completed/` attempts unless explicitly extended.
- Strict time alignment across logs is required for ensemble time-averaging.

## Files To Avoid Modifying Automatically
Treat these as generated data/artifacts unless task explicitly asks to regenerate/edit:
- `adiabatic_states.json`
- `diabatic_matrices.json`
- `restart_snapshot.json` (except when intentionally regenerating initial conditions)
- `solvent_*.xyz`, `solvent_energy.log`
- `fbts_ensemble_runs/**`
- `fbts_evaporation_summary.csv`, `fbts_evaporation_summary.json`, `fbts_non_evaporated_runs.txt`
- `adiabatic_state_density_plots/**`, `diabatic_state_density_plots/**`, `*.png` outputs

## Typical Developer Workflow
1. Prepare classical initial state (`generate_solvent_initial_config.py`).
2. Generate quantum tables (`generate_adiabatic_states.py` -> `generate_diabatic_from_adiabatic.py`).
3. Run one FBTS trajectory (`run_fbts.py`) and verify logs/energy behavior.
4. Launch ensemble (`run_fbts_ensemble.py`) with chosen policy.
5. Filter evaporation if needed (`analyze_fbts_evaporation.py`; optionally move evaporated runs to `completed_evaporated/`).
6. Aggregate/analyze:
   - histograms/KDE: `analyze_fbts_raw_classical_histograms.py`
   - averaged observables: `analyze_fbts_ensemble_observables.py`
7. Keep manifests, batch input backups, and seeds for reproducibility.

