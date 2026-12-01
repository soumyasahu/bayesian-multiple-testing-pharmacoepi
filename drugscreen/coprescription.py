"""Drug-by-drug correlation matrices from co-prescription counts.

The three measures are those of Supplement S.0 of the paper. For drugs A and B, let a be the
number of patients who filled both, b the number who filled A but not B, c the number who filled
B but not A, and d the number who filled neither.
"""

import numpy as np
import pandas as pd


def coprescription_matrix(counts, n_total, measure="pearson"):
    """Pairwise association between drugs from co-prescription counts.

    Parameters
    ----------
    counts : square array or DataFrame
        Entry (i, i) is the number of patients who filled drug i; entry (i, j) is the number who
        filled both drug i and drug j.
    n_total : int
        Number of patients in the population from which the counts come.
    measure : {"conditional", "pearson", "tetrachoric"}
        ``"conditional"``: the average of the two conditional probabilities,
        (a / (a + b) + a / (a + c)) / 2.
        ``"pearson"``: the correlation of the two binary fill indicators,
        (ad - bc) / sqrt((a + b)(c + d)(a + c)(b + d)).
        ``"tetrachoric"``: the approximation cos(pi / (1 + sqrt(ad / bc))).

    Returns
    -------
    Symmetric matrix with ones on the diagonal (a DataFrame if ``counts`` is one). Undefined
    entries, such as those for a drug that nobody filled, are set to 0. The tetrachoric
    approximation is set to 1 when bc = 0 < ad and to -1 when ad = 0 < bc. The result is often
    not positive definite; pass it through :func:`nearest_correlation` before fitting.
    """
    labels = counts.index if isinstance(counts, pd.DataFrame) else None
    C = np.asarray(counts, dtype=float)
    if C.ndim != 2 or C.shape[0] != C.shape[1]:
        raise ValueError("counts must be a square matrix")
    if not np.allclose(C, C.T):
        raise ValueError("counts must be symmetric")
    if np.any(C < 0):
        raise ValueError("counts must be non-negative")
    single = np.diag(C)
    if np.any(single > n_total):
        raise ValueError("a diagonal count exceeds n_total")
    ni, nj = single[:, None], single[None, :]
    if np.any(C > np.minimum(ni, nj) + 1e-9):
        raise ValueError("a joint count exceeds the count of one of its two drugs")

    a = C
    b = ni - a
    c = nj - a
    d = n_total - ni - nj + a
    with np.errstate(divide="ignore", invalid="ignore"):
        if measure == "conditional":
            R = 0.5 * (a / ni + a / nj)
        elif measure == "pearson":
            R = (a * d - b * c) / np.sqrt((a + b) * (c + d) * (a + c) * (b + d))
        elif measure == "tetrachoric":
            ad, bc = a * d, b * c
            R = np.cos(np.pi / (1.0 + np.sqrt(ad / bc)))
            R = np.where((bc == 0) & (ad > 0), 1.0, R)
            R = np.where((ad == 0) & (bc > 0), -1.0, R)
        else:
            raise ValueError("measure must be 'conditional', 'pearson' or 'tetrachoric'")
    R = np.where(np.isfinite(R), R, 0.0)
    np.fill_diagonal(R, 1.0)
    if labels is not None:
        return pd.DataFrame(R, index=labels, columns=labels)
    return R


def nearest_correlation(R, min_eigenvalue=1e-6, max_iter=1000, tol=1e-10):
    """A positive definite correlation matrix close to R.

    Uses the alternating projections of Higham (2002, IMA Journal of Numerical Analysis
    22:329-343), as does ``nearPD`` in the R package Matrix, then raises any eigenvalue below
    ``min_eigenvalue`` and rescales to a unit diagonal. Small entries can change sign in the
    process.
    """
    labels = R.index if isinstance(R, pd.DataFrame) else None
    A = np.asarray(R, dtype=float)
    A = (A + A.T) / 2.0
    Y = A.copy()
    dS = np.zeros_like(A)
    for _ in range(max_iter):
        Rk = Y - dS
        w, V = np.linalg.eigh(Rk)
        X = (V * np.maximum(w, 0.0)) @ V.T
        dS = X - Rk
        Y_new = X.copy()
        np.fill_diagonal(Y_new, 1.0)
        change = np.linalg.norm(Y_new - Y) / max(1.0, np.linalg.norm(Y))
        Y = Y_new
        if change < tol:
            break
    w, V = np.linalg.eigh(Y)
    Y = (V * np.maximum(w, min_eigenvalue)) @ V.T
    s = np.sqrt(np.diag(Y))
    Y = Y / np.outer(s, s)
    Y = (Y + Y.T) / 2.0
    if labels is not None:
        return pd.DataFrame(Y, index=labels, columns=labels)
    return Y
