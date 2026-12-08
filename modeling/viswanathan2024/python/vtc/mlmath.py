"""MATLAB R2025b elementwise math, bit for bit.

MATLAB does not use the platform libm for its built-in elementwise functions:
exp, log, log10, power and sin are fdlibm variants (MathWorks' exp has a
special case for exp(1)), and besseli(0, x) is the AMOS code. The kernels in
vtc._fdlibm reproduce them exactly; this module gives them one interface.

Verified bit for bit against MATLAB R2025b Update 4 (2026-12-05):
  exp 40,500/40,500 values; log and log10 25,000 each; power (10.^x) 20,000;
  sin(pi*x) 10,100; besseli(0, x) for 0 <= x < 21.78, 10,103 kaiser arguments.
Not yet verified: cos, besseli outside 0 <= x < 21.78.

The kernels are scalar pure Python (slow: about a microsecond or more per
value). The vectorised wrappers below loop over the elements. A compiled fast
path may replace the loop later; it must give identical bits.
"""
import numpy as np

from ._fdlibm.fd import mexp as exp_scalar, flog as log_scalar, flog10 as log10_scalar
from ._fdlibm.fd2 import fpow as pow_scalar, fsin as sin_scalar, fcos as cos_scalar
from ._fdlibm.amos2 import besseli0 as besseli0_scalar

__all__ = ['exp', 'log', 'log10', 'power', 'sin', 'cos', 'besseli0',
           'exp_scalar', 'log_scalar', 'log10_scalar', 'pow_scalar',
           'sin_scalar', 'cos_scalar', 'besseli0_scalar']


def _apply(f, x):
    x = np.asarray(x, dtype=np.float64)
    out = np.empty(x.shape, dtype=np.float64)
    flat_in, flat_out = x.reshape(-1), out.reshape(-1)
    for i in range(flat_in.size):
        flat_out[i] = f(float(flat_in[i]))
    return out


def exp(x):
    """MATLAB exp(x) for real double input."""
    return _apply(exp_scalar, x)


def log(x):
    """MATLAB log(x) for real x >= 0 (negative x gives complex in MATLAB; not handled)."""
    return _apply(log_scalar, x)


def log10(x):
    """MATLAB log10(x) for real x >= 0."""
    return _apply(log10_scalar, x)


def power(x, y):
    """MATLAB x.^y for real doubles where the result is real."""
    x, y = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
    out = np.empty(x.shape, dtype=np.float64)
    fx, fy, fo = x.reshape(-1), y.reshape(-1), out.reshape(-1)
    for i in range(fo.size):
        fo[i] = pow_scalar(float(fx[i]), float(fy[i]))
    return out


def sin(x):
    """MATLAB sin(x)."""
    return _apply(sin_scalar, x)


def cos(x):
    """MATLAB cos(x) (ported, not yet verified against MATLAB)."""
    return _apply(cos_scalar, x)


def besseli0(x):
    """MATLAB besseli(0, x) for real 0 <= x < 21.78 (the kaiser-window range)."""
    return _apply(besseli0_scalar, x)
