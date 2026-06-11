#!/usr/bin/env python
"""Benchmark BANKSY augmentation at different cell counts.

Records peak memory, wall-clock time, and X matrix size for the
BANKSY augmented matrix at each target cell count.
"""

from __future__ import annotations

import argparse
import gc
import os
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-banksy")

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import psutil
from scipy import sparse

from banksy import create_banksy_adata

PROCESS = psutil.Process(os.getpid())
THRESHOLD = 1e-7


def _rss_mb() -> float:
    return PROCESS.memory_info().rss / (1024 * 1024)


def _x_bytes(X) -> int:
    if sparse.issparse(X):
        X_csr = X.tocsr()
        return X_csr.data.nbytes + X_csr.indices.nbytes + X_csr.indptr.nbytes
    return X.nbytes


def benchmark_one(
    adata_full: ad.AnnData,
    n_cells: int,
    *,
    k_geom: int,
    max_m: int,
    lambda_param: float,
    seed: int,
) -> dict:
    if n_cells >= adata_full.n_obs:
        adata = adata_full.copy()
        label = f"all ({adata_full.n_obs})"
    else:
        rng = np.random.RandomState(seed)
        idx = rng.choice(adata_full.n_obs, size=n_cells, replace=False)
        idx.sort()
        adata = adata_full[idx].copy()
        label = str(n_cells)

    gc.collect()
    _ = _rss_mb()

    mem_before = _rss_mb()
    t0 = time.perf_counter()
    banksy_adata = create_banksy_adata(
        adata,
        k_geom=k_geom,
        max_m=max_m,
        lambda_param=lambda_param,
    )
    elapsed = time.perf_counter() - t0
    mem_after = _rss_mb()
    peak_mem = max(mem_after, mem_before)

    mat_X = banksy_adata.X
    if hasattr(mat_X, "toarray"):
        mat_X = mat_X.toarray()
    n_nonzero = int(np.count_nonzero(mat_X))
    n_abs_above = int(np.sum(np.abs(mat_X) > THRESHOLD))
    total = mat_X.size
    nonzero_ratio = n_nonzero / total if total > 0 else 0.0
    abs_above_ratio = n_abs_above / total if total > 0 else 0.0
    x_mb = _x_bytes(banksy_adata.X) / (1024 * 1024)

    print(
        f"[n_cells={label}] "
        f"time={elapsed:.2f}s  peak_mem={peak_mem:.1f}MB  "
        f"X_size={x_mb:.1f}MB  "
        f"shape={banksy_adata.shape}  "
        f"nonzero_ratio={nonzero_ratio:.6f}  "
        f"abs>{THRESHOLD:g}_ratio={abs_above_ratio:.6f}",
        flush=True,
    )

    del banksy_adata, adata, mat_X
    gc.collect()

    return {
        "n_cells": n_cells if n_cells < adata_full.n_obs else adata_full.n_obs,
        "label": label,
        "elapsed_s": elapsed,
        "peak_mem_mb": peak_mem,
        "x_size_mb": x_mb,
        "nonzero_ratio": nonzero_ratio,
        "abs_above_ratio": abs_above_ratio,
    }


def plot_results(results: list[dict], output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(20, 5))

    ax = axes[0]
    ax.plot(
        [r["n_cells"] for r in results],
        [r["elapsed_s"] for r in results],
        "o-", color="tab:blue", linewidth=2, markersize=8,
    )
    ax.set_xlabel("Number of cells")
    ax.set_ylabel("Wall-clock time (s)")
    ax.set_title("Runtime")
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(
        [r["n_cells"] for r in results],
        [r["peak_mem_mb"] for r in results],
        "o-", color="tab:blue", linewidth=2, markersize=8,
    )
    ax.set_xlabel("Number of cells")
    ax.set_ylabel("Peak RSS memory (MB)")
    ax.set_title("Peak process memory (RSS)")
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    ax.plot(
        [r["n_cells"] for r in results],
        [r["x_size_mb"] for r in results],
        "o-", color="tab:blue", linewidth=2, markersize=8,
    )
    ax.set_xlabel("Number of cells")
    ax.set_ylabel("X matrix size (MB)")
    ax.set_title("BANKSY matrix memory footprint")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    out_path = output_dir / "banksy_benchmark.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved benchmark plot: {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", default="outputs/benchmark_banksy")
    parser.add_argument("--k-geom", type=int, default=15)
    parser.add_argument("--max-m", type=int, default=1)
    parser.add_argument("--lambda-param", type=float, default=0.2)
    parser.add_argument("--n-top-hvg", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--cell-counts",
        type=int,
        nargs="+",
        default=[10000, 20000, 30000, 40000, 50000],
    )
    args = parser.parse_args()

    np.random.seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    import scanpy as sc
    adata_full = sc.read_h5ad(args.input)
    adata_full.var_names_make_unique()
    if "spatial" not in adata_full.obsm:
        adata_full.obsm["spatial"] = adata_full.obs.loc[:, ["x", "y"]].to_numpy()
    if "highly_variable" in adata_full.var:
        hvg_var = adata_full.var.loc[adata_full.var["highly_variable"].to_numpy(dtype=bool)]
        if "dispersions_norm" in hvg_var:
            hvg_var = hvg_var.sort_values("dispersions_norm", ascending=False)
        selected_genes = hvg_var.index[: args.n_top_hvg]
        adata_full = adata_full[:, selected_genes].copy()
    else:
        adata_full = adata_full.copy()
    adata_full.obsp.clear()
    adata_full.uns.pop("neighbors", None)

    total_cells = adata_full.n_obs
    print(f"Loaded full dataset: {total_cells} cells x {adata_full.n_vars} genes", flush=True)

    cell_counts = sorted(c for c in args.cell_counts if c < total_cells)
    cell_counts.append(total_cells)

    results: list[dict] = []
    for n in cell_counts:
        res = benchmark_one(
            adata_full,
            n,
            k_geom=args.k_geom,
            max_m=args.max_m,
            lambda_param=args.lambda_param,
            seed=args.seed,
        )
        results.append(res)

    plot_results(results, output_dir)

    csv_path = output_dir / "banksy_benchmark.csv"
    with open(csv_path, "w") as f:
        f.write("label,n_cells,elapsed_s,peak_mem_mb,x_size_mb,nonzero_ratio,abs_above_ratio\n")
        for r in results:
            f.write(
                f'{r["label"]},{r["n_cells"]},'
                f'{r["elapsed_s"]:.4f},{r["peak_mem_mb"]:.1f},{r["x_size_mb"]:.1f},'
                f'{r["nonzero_ratio"]:.6f},{r["abs_above_ratio"]:.6f}\n'
            )
    print(f"Saved benchmark CSV: {csv_path}", flush=True)


if __name__ == "__main__":
    main()
