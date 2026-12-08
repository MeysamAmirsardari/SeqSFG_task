"""MATLAB R2025b sum and mean for real double arrays, bit for bit.

MATLAB's order of additions, found with adversarial inputs (wide exponent
range, random signs) so that every order gives different bits:

* vector sum, and sum(M, 1) per column: sequential when n < 44; otherwise four
  strided accumulators (elements j, j+4, j+8, ... for j = 0..3), each a
  left-to-right chain, combined as ((a0 + a1) + a2) + a3. Exact for every
  length tested up to 65,537 in a 15-thread session. From about 100,000
  elements MATLAB splits the work across threads and the order changes; that
  regime is not reproduced (the model never sums that many numbers).
* sum(M, 2) with two or more rows: a sweep over columns, out = out + M(:, c),
  c ascending (row-wise sequential). A single row uses the vector rule.
* mean = sum / n.

Chains start from the first element (equivalently from -0.0), so a sum of
negative zeros is -0.0 as in MATLAB. Evidence: results/parity/mlmath-python/
reductions/ (rule44.py) and results/parity/reduce-cmr/.
"""
import numpy as np

__all__ = ['vsum', 'sum_dim1', 'sum_dim2', 'mean_vec', 'mean_dim2', 'mean_dim1']

SEQ_LIMIT = 44
THREAD_LIMIT = 65537  # largest length verified; longer vectors are refused


def _chain(v):
    acc = -0.0
    for x in v.tolist():
        acc = acc + x
    return acc


def vsum(v):
    """MATLAB sum(v) for a real double vector."""
    v = np.ascontiguousarray(v, dtype=np.float64).reshape(-1)
    n = v.size
    if n > THREAD_LIMIT:
        raise ValueError('vsum: MATLAB splits sums of %d elements across threads; '
                         'order not reproduced' % n)
    if n == 0:
        return 0.0
    if n < SEQ_LIMIT:
        return _chain(v)
    a = [_chain(v[j::4]) for j in range(4)]
    return ((a[0] + a[1]) + a[2]) + a[3]


def sum_dim1(M):
    """MATLAB sum(M, 1) for a real 2-D double array (one value per column)."""
    M = np.asarray(M, dtype=np.float64)
    r, c = M.shape
    if r < SEQ_LIMIT:
        out = np.full(c, -0.0)
        for i in range(r):
            out = out + M[i, :]
        return out
    return np.array([vsum(M[:, j]) for j in range(c)])


def sum_dim2(M):
    """MATLAB sum(M, 2) for a real 2-D double array (one value per row)."""
    M = np.asarray(M, dtype=np.float64)
    r, c = M.shape
    if r == 1:
        return np.array([vsum(M[0])])
    out = np.full(r, -0.0)
    for j in range(c):
        out = out + M[:, j]
    return out


def mean_vec(v):
    """MATLAB mean(v) for a vector."""
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    return vsum(v) / v.size


def mean_dim1(M):
    M = np.asarray(M, dtype=np.float64)
    return sum_dim1(M) / M.shape[0]


def mean_dim2(M):
    M = np.asarray(M, dtype=np.float64)
    return sum_dim2(M) / M.shape[1]
