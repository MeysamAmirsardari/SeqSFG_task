"""MATLAB R2025b resample(x, p, q) for a real double vector, bit for bit.

Default design only (N = 10, beta = 5), the form the BEZ2018 model uses:
resample(powerLawIn, 1, 10) in the synapse and resample(y, 1000, 1) in
ffGn_2018. The code follows signal.internal.resample.* line by line:

    pqmax = max(p, q); fc = 1/2/pqmax; L = 2*N*pqmax + 1
    h1 = firls(L-1, [0 2*fc 2*fc 1], [1 1 0 0]) .* kaiser(L, beta)'
    h1 = p*h1/sum(h1)
    findDelayAndZeroPadFilter -> h, delay
    y = upfirdn(x, h, p, q); y = y(delay + (1:ceil(Lx*p/q)))

firls takes its closed-form branch (full band, constant weights); sinc uses
MATLAB's fdlibm sin, kaiser uses MATLAB's AMOS besseli, sum uses MATLAB's
order (vtc.mlreduce). upfirdn adds h[j]*x[m] in ascending filter index j,
starting from 0.0, without fused multiply-add, which matched MATLAB's upfirdn
MEX for (p, q) = (1, 1), (1, 10), (7, 1) and (3, 2).
"""
import math
from functools import lru_cache

import numpy as np

from ._fdlibm.fd2 import fsin
from ._fdlibm.amos2 import besseli0
from .mlreduce import vsum

__all__ = ['resample', 'design_filter', 'upfirdn', 'firls_lowpass', 'kaiser', 'sinc']


def sinc(x):
    """MATLAB sinc for a vector without zeros: sin(pi*x)./(pi*x)."""
    x = np.asarray(x, dtype=np.float64)
    pix = np.pi * x
    s = np.array([fsin(v) for v in pix.tolist()])
    return s / pix


def firls_lowpass(order, fc):
    """firls(order, [0 2*fc 2*fc 1], [1 1 0 0]) for even order (odd length)."""
    N = order + 1
    if N % 2 != 1:
        raise ValueError('only odd filter lengths (type I) are implemented')
    Lh = (N - 1) // 2
    k = np.arange(1, Lh + 1, dtype=np.float64)
    F2 = (2 * fc) / 2                     # F = freq(:)/2
    b0 = 0.0 + (1.0 * (F2 - 0.0) + (0.0 / 2) * (F2 * F2 - 0.0 * 0.0)) * 1.0
    b0 = b0 + (0.0 * (0.5 - F2) + (0.0 / 2) * (0.5 * 0.5 - F2 * F2)) * 1.0
    b = F2 * 1.0 * sinc(2 * k * F2)      # F(2)*(m_s*F(2)+b1)*sinc(2*k*F(2)), m_s=0, b1=1
    a = 4.0 * np.concatenate([[b0], b])
    a[0] = a[0] / 2
    return np.concatenate([a[Lh:0:-1] / 2, [a[0]], a[1:] / 2])


def kaiser(nw, beta):
    """MATLAB kaiser(nw, beta) as a 1-D array (odd or even nw)."""
    bes = abs(besseli0(beta))
    odd = nw % 2
    xind = float((nw - 1) ** 2)
    n = (nw + 1) // 2
    xi = np.arange(n, dtype=np.float64) + 0.5 * (1 - odd)
    xi = 4 * (xi * xi)
    arg = beta * np.sqrt(1 - xi / xind)
    w = np.array([besseli0(v) for v in arg.tolist()]) / bes
    return np.abs(np.concatenate([w[n - 1:odd - 1 if odd else None:-1] if odd else w[::-1], w]))


@lru_cache(maxsize=16)
def _design(p, q, n=10, beta=5.0):
    pqmax = max(p, q)
    fc = 1 / 2 / pqmax
    L = 2 * n * pqmax + 1
    h1 = firls_lowpass(L - 1, fc) * kaiser(L, beta)
    h1 = (p * h1) / vsum(h1)
    h1.setflags(write=False)
    return h1, L


def design_filter(p, q, n=10, beta=5.0):
    """The filter resample designs (before zero padding) and its length L."""
    h1, L = _design(int(p), int(q), int(n), float(beta))
    return h1.copy(), L


def _delay_and_pad(h, L, Lx, p, q):
    Lhalf = (L - 1) / 2
    nzb = int(math.floor(q - math.fmod(Lhalf, q)))
    h = np.concatenate([np.zeros(nzb), h])
    Lhalf = Lhalf + nzb
    delay = int(math.floor(math.ceil(Lhalf) / q))
    nze = 0
    while math.ceil(((Lx - 1) * p + len(h) + nze) / q) - delay < math.ceil(Lx * p / q):
        nze += 1
    return np.concatenate([h, np.zeros(nze)]), delay


def upfirdn(x, h, p=1, q=1):
    """MATLAB upfirdn(x, h, p, q) for real double vectors (MATLAB's summation order)."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    h = np.asarray(h, dtype=np.float64).reshape(-1)
    Lx, Lh = x.size, h.size
    Ly = -(-((Lx - 1) * p + Lh) // q)
    y = np.zeros(Ly)
    for j in range(Lh):
        hj = h[j]
        # outputs i with i*q - j = p*m, 0 <= m < Lx
        if p == 1:
            i0 = -(-j // q)
            i1 = min(Ly - 1, (Lx - 1 + j) // q)
            if i1 < i0:
                continue
            m0 = i0 * q - j
            y[i0:i1 + 1] = y[i0:i1 + 1] + x[m0:m0 + (i1 - i0) * q + 1:q] * hj
        elif q == 1:
            m1 = min(Lx - 1, (Ly - 1 - j) // p)
            if m1 < 0:
                continue
            y[j:j + m1 * p + 1:p] = y[j:j + m1 * p + 1:p] + x[:m1 + 1] * hj
        else:
            i = np.arange(Ly)
            num = i * q - j
            ok = (num % p == 0) & (num >= 0) & (num < Lx * p)
            idx = i[ok]
            y[idx] = y[idx] + x[num[ok] // p] * hj
    return y


def resample(x, p, q, n=10, beta=5.0):
    """MATLAB resample(x, p, q) for a real double vector; returns a 1-D array."""
    p, q = int(p), int(q)
    g = math.gcd(p, q)
    p, q = p // g, q // g
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if p == 1 and q == 1:
        return x.copy()
    h1, L = _design(p, q, int(n), float(beta))
    h, delay = _delay_and_pad(h1, L, x.size, p, q)
    yfull = upfirdn(x, h, p, q)
    Ly = int(math.ceil(x.size * p / q))
    return yfull[delay:delay + Ly]
