"""Utility helpers for BANKSY matrix construction."""

from __future__ import annotations

import pandas as pd
import anndata
import numpy as np
from scipy import sparse


def make_combined_var(adata: anndata.AnnData, num_k: int) -> pd.DataFrame:
    """Build the concatenated ``var`` frame for the BANKSY AnnData.

    The original gene annotations are repeated for each neighbour block
    with an ``is_nbr`` flag and a ``k`` index.

    Parameters
    ----------
    adata : anndata.AnnData
        Source AnnData whose ``var`` is duplicated.
    num_k : int
        Number of neighbour blocks (mean + AGF orders).

    Returns
    -------
    pd.DataFrame
    """
    var_self = adata.var.copy()
    var_self["is_nbr"] = False
    var_self["k"] = -1

    parts = [var_self]
    for k in range(num_k):
        var_nbr = adata.var.copy()
        var_nbr["is_nbr"] = True
        var_nbr["k"] = k
        var_nbr.index = var_nbr.index + f"_nbr_{k}"
        parts.append(var_nbr)
    return pd.concat(parts)


def to_dense_array(x) -> np.ndarray:
    """Dense float64 view of a (possibly sparse) expression matrix.

    Parameters
    ----------
    x
        Array or sparse matrix.

    Returns
    -------
    np.ndarray, dtype float64
    """
    if sparse.issparse(x):
        return x.toarray().astype(np.float64, copy=False)
    return np.asarray(x, dtype=np.float64)
