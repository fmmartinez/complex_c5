#!/usr/bin/env python3
"""Analyze trajectory outcomes as a function of time-0 coherent-state variables.

For selected ensemble batches, this script scans run outcome folders and builds
one feature row per trajectory from the initial coherent-state variables
(`fbts_coherent_state_vars.log`, step 0).

Outcome classes are inferred from folder membership:
- completed
- completed_evaporated
- early_stop
- error

It writes:
- a trajectory-level dataset CSV
- counts by class
- feature statistics by class
- Fisher-score feature ranking
- PCA projection CSV and scatter plot
- histograms for the top-ranked separating features
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np


OUTCOME_FOLDERS = (
    ("completed", "completed"),
    ("completed_evaporated", "completed_evaporated"),
    ("early_stop", "early_stop"),
    ("error", "error"),
)


@dataclass
class RunRow:
    batch: str
    outcome: str
    run_dir: str
    feature_values: Dict[str, float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze FBTS trajectory outcomes using time-0 coherent-state variables "
            "from selected ensemble batches."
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
        help="Batch directories to analyze (relative to --root or absolute).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Output directory. Default: <root>/analysis_coherent_outcomes_<timestamp>."
        ),
    )
    parser.add_argument(
        "--top-features",
        type=int,
        default=6,
        help="Number of top Fisher-score features to plot (default: 6).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip PCA and histogram plots; write only tabular outputs.",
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


def load_whitespace_table(path: Path) -> Tuple[List[str], List[List[str]]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError(f"Empty file: {path}")
    header = lines[0].split()
    rows = [ln.split() for ln in lines[1:] if ln.strip()]
    if not rows:
        raise ValueError(f"No data rows in {path}")
    return header, rows


def header_map(header: List[str]) -> Dict[str, int]:
    return {name: i for i, name in enumerate(header)}


def vector_norm(values: np.ndarray) -> float:
    return float(np.sqrt(np.sum(values * values)))


def compute_features_from_logs(run_dir: Path) -> Dict[str, float]:
    coh_path = run_dir / "fbts_coherent_state_vars.log"
    obs_path = run_dir / "fbts_observables.log"
    pop_path = run_dir / "fbts_populations.log"
    if not coh_path.exists():
        raise FileNotFoundError(f"Missing coherent variable log: {coh_path}")
    if not obs_path.exists():
        raise FileNotFoundError(f"Missing observables log: {obs_path}")

    h_coh, rows_coh = load_whitespace_table(coh_path)
    idx_coh = header_map(h_coh)
    row0 = rows_coh[0]

    p_fwd_cols = [name for name in h_coh if name.startswith("p_fwd_")]
    q_fwd_cols = [name for name in h_coh if name.startswith("q_fwd_")]
    p_bwd_cols = [name for name in h_coh if name.startswith("p_bwd_")]
    q_bwd_cols = [name for name in h_coh if name.startswith("q_bwd_")]
    n_states = len(p_fwd_cols)
    if not (n_states == len(q_fwd_cols) == len(p_bwd_cols) == len(q_bwd_cols)):
        raise ValueError(f"Inconsistent coherent variable header layout in {coh_path}")

    p_fwd = np.asarray([float(row0[idx_coh[c]]) for c in p_fwd_cols], dtype=float)
    q_fwd = np.asarray([float(row0[idx_coh[c]]) for c in q_fwd_cols], dtype=float)
    p_bwd = np.asarray([float(row0[idx_coh[c]]) for c in p_bwd_cols], dtype=float)
    q_bwd = np.asarray([float(row0[idx_coh[c]]) for c in q_bwd_cols], dtype=float)

    feats: Dict[str, float] = {
        "n_states": float(n_states),
        "p_fwd_norm": vector_norm(p_fwd),
        "q_fwd_norm": vector_norm(q_fwd),
        "p_bwd_norm": vector_norm(p_bwd),
        "q_bwd_norm": vector_norm(q_bwd),
        "fwd_total_amp": float(np.sum(p_fwd * p_fwd + q_fwd * q_fwd)),
        "bwd_total_amp": float(np.sum(p_bwd * p_bwd + q_bwd * q_bwd)),
        "fb_overlap_re": float(np.sum(q_fwd * q_bwd + p_fwd * p_bwd)),
        "fb_overlap_im": float(np.sum(q_fwd * p_bwd - p_fwd * q_bwd)),
        "fwd_minus_bwd_norm": vector_norm(
            np.concatenate((p_fwd - p_bwd, q_fwd - q_bwd))
        ),
        "fwd_plus_bwd_norm": vector_norm(
            np.concatenate((p_fwd + p_bwd, q_fwd + q_bwd))
        ),
    }

    for i in range(n_states):
        ii = i + 1
        feats[f"p_fwd_{ii}"] = float(p_fwd[i])
        feats[f"q_fwd_{ii}"] = float(q_fwd[i])
        feats[f"p_bwd_{ii}"] = float(p_bwd[i])
        feats[f"q_bwd_{ii}"] = float(q_bwd[i])
        feats[f"amp_fwd_{ii}"] = float(p_fwd[i] * p_fwd[i] + q_fwd[i] * q_fwd[i])
        feats[f"amp_bwd_{ii}"] = float(p_bwd[i] * p_bwd[i] + q_bwd[i] * q_bwd[i])
        feats[f"state_overlap_re_{ii}"] = float(q_fwd[i] * q_bwd[i] + p_fwd[i] * p_bwd[i])
        feats[f"state_overlap_im_{ii}"] = float(q_fwd[i] * p_bwd[i] - p_fwd[i] * q_bwd[i])

    # Time-0 weighted estimator is a useful quality diagnostic.
    h_obs, rows_obs = load_whitespace_table(obs_path)
    idx_obs = header_map(h_obs)
    obs0 = rows_obs[0]
    req_obs = [
        "weighted_fbts_identity_estimator_re",
        "weighted_fbts_identity_estimator_im",
        "fbts_identity_estimator_re",
        "fbts_identity_estimator_im",
        "E_spol_classical",
        "d_com_classical",
    ]
    for name in req_obs:
        if name in idx_obs:
            feats[f"{name}_t0"] = float(obs0[idx_obs[name]])

    # Initial populations can help identify problematic coherent-state sectors.
    if pop_path.exists():
        h_pop, rows_pop = load_whitespace_table(pop_path)
        idx_pop = header_map(h_pop)
        pop0 = rows_pop[0]
        for name in h_pop:
            if name in {"step", "time_fs"}:
                continue
            feats[f"{name}_t0"] = float(pop0[idx_pop[name]])

    return feats


def collect_rows(batch_dirs: List[Path]) -> List[RunRow]:
    rows: List[RunRow] = []
    for batch in batch_dirs:
        for folder_name, outcome in OUTCOME_FOLDERS:
            d = batch / folder_name
            if not d.exists() or not d.is_dir():
                continue
            for run_dir in sorted(d.iterdir()):
                if not run_dir.is_dir():
                    continue
                try:
                    feats = compute_features_from_logs(run_dir)
                except Exception as exc:
                    print(f"[warn] Skipping run {run_dir}: {exc}")
                    continue
                rows.append(
                    RunRow(
                        batch=batch.name,
                        outcome=outcome,
                        run_dir=str(run_dir.resolve()),
                        feature_values=feats,
                    )
                )
    return rows


def build_matrix(rows: List[RunRow]) -> Tuple[List[str], np.ndarray]:
    feature_names = sorted(rows[0].feature_values.keys())
    x = np.zeros((len(rows), len(feature_names)), dtype=float)
    for i, row in enumerate(rows):
        for j, name in enumerate(feature_names):
            x[i, j] = row.feature_values[name]
    return feature_names, x


def fisher_scores(x: np.ndarray, labels: np.ndarray) -> np.ndarray:
    overall_mean = np.mean(x, axis=0)
    scores = np.zeros(x.shape[1], dtype=float)
    for cls in np.unique(labels):
        mask = labels == cls
        x_cls = x[mask]
        if x_cls.shape[0] == 0:
            continue
        mean_cls = np.mean(x_cls, axis=0)
        var_cls = np.var(x_cls, axis=0)
        scores += x_cls.shape[0] * (mean_cls - overall_mean) ** 2
        scores /= 1.0  # no-op to keep expression explicit
    denom = np.zeros(x.shape[1], dtype=float)
    for cls in np.unique(labels):
        mask = labels == cls
        x_cls = x[mask]
        if x_cls.shape[0] == 0:
            continue
        denom += x_cls.shape[0] * np.var(x_cls, axis=0)
    return scores / np.maximum(denom, 1e-14)


def pca_projection(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mu = np.mean(x, axis=0)
    sigma = np.std(x, axis=0)
    sigma_safe = np.where(sigma > 1e-12, sigma, 1.0)
    xz = (x - mu) / sigma_safe
    u, s, vh = np.linalg.svd(xz, full_matrices=False)
    coords = xz @ vh[:2].T if vh.shape[0] >= 2 else np.column_stack((xz @ vh[0].T, np.zeros(x.shape[0])))
    explained = (s * s) / np.sum(s * s) if s.size > 0 else np.array([0.0, 0.0])
    return coords, explained[:2]


def write_dataset_csv(path: Path, rows: List[RunRow], feature_names: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["batch", "outcome", "run_dir"] + feature_names)
        for row in rows:
            writer.writerow([row.batch, row.outcome, row.run_dir] + [row.feature_values[name] for name in feature_names])


def write_counts_csv(path: Path, rows: List[RunRow]) -> None:
    counts: Dict[Tuple[str, str], int] = {}
    for row in rows:
        key = (row.batch, row.outcome)
        counts[key] = counts.get(key, 0) + 1
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["batch", "outcome", "count"])
        for key in sorted(counts):
            writer.writerow([key[0], key[1], counts[key]])


def write_feature_stats_csv(path: Path, rows: List[RunRow], feature_names: List[str], x: np.ndarray) -> None:
    labels = np.asarray([row.outcome for row in rows], dtype=object)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["outcome", "feature", "count", "mean", "std", "median", "min", "max"])
        for outcome in sorted(set(labels.tolist())):
            mask = labels == outcome
            x_cls = x[mask]
            for j, name in enumerate(feature_names):
                col = x_cls[:, j]
                writer.writerow(
                    [
                        outcome,
                        name,
                        col.size,
                        float(np.mean(col)),
                        float(np.std(col)),
                        float(np.median(col)),
                        float(np.min(col)),
                        float(np.max(col)),
                    ]
                )


def write_fisher_csv(path: Path, feature_names: List[str], scores: np.ndarray) -> List[str]:
    order = np.argsort(scores)[::-1]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["rank", "feature", "fisher_score"])
        for rank, idx in enumerate(order, start=1):
            writer.writerow([rank, feature_names[idx], float(scores[idx])])
    return [feature_names[idx] for idx in order.tolist()]


def write_pca_csv(path: Path, rows: List[RunRow], coords: np.ndarray) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["batch", "outcome", "run_dir", "pc1", "pc2"])
        for row, xy in zip(rows, coords):
            writer.writerow([row.batch, row.outcome, row.run_dir, float(xy[0]), float(xy[1])])


def maybe_make_plots(
    output_dir: Path,
    rows: List[RunRow],
    coords: np.ndarray,
    explained: np.ndarray,
    feature_names: List[str],
    x: np.ndarray,
    top_features: List[str],
) -> None:
    import matplotlib.pyplot as plt

    labels = np.asarray([row.outcome for row in rows], dtype=object)
    classes = sorted(set(labels.tolist()))
    colors = {
        "completed": "#1f77b4",
        "completed_evaporated": "#d62728",
        "early_stop": "#ff7f0e",
        "error": "#7f7f7f",
    }

    plt.figure(figsize=(7, 5.5))
    for cls in classes:
        mask = labels == cls
        plt.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=22,
            alpha=0.75,
            label=cls,
            color=colors.get(cls, None),
        )
    xlab = f"PC1 ({100.0 * explained[0]:.1f}% var)" if explained.size > 0 else "PC1"
    ylab = f"PC2 ({100.0 * explained[1]:.1f}% var)" if explained.size > 1 else "PC2"
    plt.xlabel(xlab)
    plt.ylabel(ylab)
    plt.title("Time-0 Coherent Variables: PCA by Outcome")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "pca_outcomes.png", dpi=180)
    plt.close()

    if not top_features:
        return

    n = len(top_features)
    ncols = 2
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(10, 3.2 * nrows))
    axes_arr = np.atleast_1d(axes).reshape(-1)
    for ax, feat in zip(axes_arr, top_features):
        j = feature_names.index(feat)
        for cls in classes:
            mask = labels == cls
            vals = x[mask, j]
            ax.hist(vals, bins=30, alpha=0.45, density=True, label=cls, color=colors.get(cls, None))
        ax.set_title(feat)
    for ax in axes_arr[n:]:
        ax.axis("off")
    handles, labels_legend = axes_arr[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels_legend, loc="upper right")
    fig.suptitle("Top Outcome-Separating Initial Coherent Features", y=0.995)
    fig.tight_layout()
    fig.savefig(output_dir / "top_feature_histograms.png", dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if args.top_features <= 0:
        raise ValueError("--top-features must be > 0.")

    root = args.root.resolve()
    batch_dirs = resolve_batch_paths(root, args.batches)
    if args.output_dir is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = root / f"analysis_coherent_outcomes_{ts}"
    else:
        output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = collect_rows(batch_dirs)
    if not rows:
        raise RuntimeError("No analyzable runs found in the selected batches.")

    feature_names, x = build_matrix(rows)
    labels = np.asarray([row.outcome for row in rows], dtype=object)
    scores = fisher_scores(x, labels)
    ranked_features = write_fisher_csv(output_dir / "feature_fisher_scores.csv", feature_names, scores)
    coords, explained = pca_projection(x)

    write_dataset_csv(output_dir / "coherent_outcome_dataset.csv", rows, feature_names)
    write_counts_csv(output_dir / "outcome_counts.csv", rows)
    write_feature_stats_csv(output_dir / "feature_stats_by_outcome.csv", rows, feature_names, x)
    write_pca_csv(output_dir / "pca_projection.csv", rows, coords)

    top_features = ranked_features[: min(args.top_features, len(ranked_features))]
    if not args.no_plots:
        maybe_make_plots(output_dir, rows, coords, explained, feature_names, x, top_features)

    summary_lines = [
        f"batches_used {len(batch_dirs)}",
        f"runs_used {len(rows)}",
        "classes " + " ".join(sorted(set(labels.tolist()))),
        "top_features " + " ".join(top_features),
    ]
    (output_dir / "summary.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print("Coherent outcome analysis completed.")
    print(f"Output directory: {output_dir}")
    print(f"Batches used: {len(batch_dirs)}")
    print(f"Runs used: {len(rows)}")
    print(f"Outcome classes: {', '.join(sorted(set(labels.tolist())))}")
    if top_features:
        print(f"Top separating features: {', '.join(top_features[:min(5, len(top_features))])}")


if __name__ == "__main__":
    main()
