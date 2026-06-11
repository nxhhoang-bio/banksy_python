# BANKSY

**Building Aggregates with a Neighborhood Kernel and Spatial Yardstick** — a spatial clustering algorithm that unifies cell typing and tissue domain segmentation for scalable spatial omics data analysis.

## Publication

Vipul Singhal, Nigel Chou, Joseph Lee, Yifei Yue, Jinyue Liu, Wan Kee Chock, Li Lin, Yun-Ching Chang, Erica Mei Ling Teo, Jonathan Aow, Hwee Kuan Lee, Kok Hao Chen & Shyam Prabhakar.

*BANKSY unifies cell typing and tissue domain segmentation for scalable spatial omics data analysis.*

**Nature Genetics** 56, 431–441 (2024).

https://www.nature.com/articles/s41588-024-01664-3

## Installation

### Conda (recommended)

```bash
conda env create -f environment.yml
conda activate banksy
```

### Pip

```bash
pip install -e .
```

Requires Python >= 3.10.

## Quick Start

### Command line

Run BANKSY on the built-in Visium breast cancer dataset:

```bash
python scripts/run_banksy.py
```

With custom parameters:

```bash
python scripts/run_banksy.py --k-geom 15 --lambda-param 0.2 --resolution 0.7 --preprocess
```

Key arguments:

| Argument | Default | Description |
|---|---|---|
| `--k-geom` | 15 | Number of spatial neighbors |
| `--max-m` | 1 | Maximum azimuthal order for AGF kernel |
| `--lambda-param` | 0.2 | Mixing parameter (0 = non-spatial, higher = domain segmentation) |
| `--n-components` | 20 | Number of PCA components |
| `--n-neighbors` | 50 | Neighbors for graph construction |
| `--resolution` | 0.7 | Leiden clustering resolution |
| `--preprocess` | False | Run QC + normalization + feature selection |
| `--normalization` | log1p | Normalization method (`log1p`, `pearson_residuals`, `scran`) |
| `--feature-selection` | hvg | Feature selection method (`hvg`, `deviance`, `none`) |
| `--embedding` | umap | 2-D embedding (`umap`, `tsne`, `none`) |

### Python API

```python
import scanpy as sc
from banksy import create_banksy_adata, pca_reduce, leiden_partition, embed_2d

adata = sc.datasets.visium_sge(sample_id="V1_Breast_Cancer_Block_A_Section_1")
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=1000, flavor="seurat")
adata = adata[:, adata.var["highly_variable"]].copy()

bm = create_banksy_adata(adata, k_geom=15, max_m=1, lambda_param=0.2)
emb = pca_reduce(bm.X, n_components=20)
labels = leiden_partition(emb, n_neighbors=50, resolution=0.7)
coords = embed_2d(emb, method="umap")

adata.obs["banksy_cluster"] = labels
adata.obsm["X_umap"] = coords
```

## Running Tests

```bash
pip install -e ".[dev]"
pytest
```

## Project Structure

```
banksy/
├── src/banksy/       # Core library
│   ├── augment.py     # Neighborhood feature augmentation
│   ├── kernel.py      # Spatial kernel (Gaussian, AGF)
│   ├── spatial_graph.py
│   ├── preprocess.py  # QC, normalization, feature selection
│   ├── reduction.py   # PCA reduction
│   ├── community.py   # Leiden/Louvain clustering
│   ├── transform.py
│   ├── data.py
│   └── helpers.py
├── scripts/           # CLI entry points
├── notebooks/         # Jupyter notebooks
├── tests/             # Unit & integration tests
├── environment.yml    # Conda environment
└── pyproject.toml     # Package configuration
```

## License

GPL-3.0
