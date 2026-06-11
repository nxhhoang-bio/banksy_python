#!/usr/bin/env python
"""Run BANKSY on a Visium dataset with configurable preprocessing."""

import argparse

import scanpy as sc
import numpy as np

from banksy import (
    create_banksy_adata,
    pca_reduce,
    leiden_partition,
    embed_2d,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BANKSY clustering")
    parser.add_argument("--k-geom", type=int, default=15)
    parser.add_argument("--max-m", type=int, default=1)
    parser.add_argument("--lambda-param", type=float, default=0.2)
    parser.add_argument("--n-components", type=int, default=20)
    parser.add_argument("--n-neighbors", type=int, default=50)
    parser.add_argument("--resolution", type=float, default=0.7)

    # Preprocessing options
    parser.add_argument("--preprocess", action="store_true", default=False,
                        help="Run QC + normalization + feature selection")
    parser.add_argument("--no-qc", action="store_true", default=False,
                        help="Skip quality control filtering")
    parser.add_argument("--normalization", default="log1p",
                        choices=["log1p", "pearson_residuals", "scran"])
    parser.add_argument("--feature-selection", default="hvg",
                        choices=["hvg", "deviance", "none"])
    parser.add_argument("--n-top-genes", type=int, default=1000)
    parser.add_argument("--qc-nmads", type=int, default=5)
    parser.add_argument("--qc-mt-percent", type=float, default=8.0)
    parser.add_argument("--embedding", default="umap",
                        choices=["umap", "tsne", "none"],
                        help="2-D embedding for visualization")

    args = parser.parse_args()

    adata = sc.datasets.visium_sge(sample_id="V1_Breast_Cancer_Block_A_Section_1")
    adata.var_names_make_unique()

    if not args.preprocess:
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        sc.pp.highly_variable_genes(adata, n_top_genes=args.n_top_genes, flavor="seurat")
        adata = adata[:, adata.var["highly_variable"]].copy()

    print(f"Input: {adata.n_obs} cells x {adata.n_vars} genes", flush=True)

    bm = create_banksy_adata(
        adata,
        k_geom=args.k_geom,
        max_m=args.max_m,
        lambda_param=args.lambda_param,
        preprocess=args.preprocess,
        qc=not args.no_qc,
        normalization=args.normalization,
        feature_selection=args.feature_selection,
        n_top_genes=args.n_top_genes,
    )
    print(f"BANKSY matrix shape: {bm.shape}", flush=True)

    emb = pca_reduce(bm.X, n_components=args.n_components)
    labels = leiden_partition(emb, n_neighbors=args.n_neighbors, resolution=args.resolution)

    adata.obs["banksy_cluster"] = labels
    sc.pl.spatial(adata, color="banksy_cluster", spot_size=150, show=True)

    if args.embedding != "none":
        coords_2d = embed_2d(emb, method=args.embedding)
        adata.obsm[f"X_{args.embedding}"] = coords_2d


if __name__ == "__main__":
    main()
