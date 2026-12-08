"""fdlibm-style kernels in pure Python (no FMA: Python float ops round each step)."""
import math, struct

def d2u(x): return struct.unpack('<Q', struct.pack('<d', x))[0]
def u2d(u): return struct.unpack('<d', struct.pack('<Q', u & 0xFFFFFFFFFFFFFFFF))[0]
def hi_word(x):
    h = d2u(x) >> 32
    return h - (1 << 32) if h & 0x80000000 else h  # signed int32
def lo_word(x): return d2u(x) & 0xFFFFFFFF
def set_hi(x, h): return u2d(((h & 0xFFFFFFFF) << 32) | lo_word(x))
H = lambda u: u2d(u)

# ---------------- exp (MathWorks variant, from disassembly) ----------------
O_THR = H(0x40862E42FEFA39EF); U_THR = H(0xC0874910D52D3051)
LN2HI = H(0x3fe62e42fee00000); LN2LO = H(0x3dea39ef35793c76)
INVLN2 = H(0x3ff71547652b82fe)
EP1 = H(0x3fc555555555553e); EP2 = H(0xbf66c16c16bebd93); EP3 = H(0x3f11566aaf25de2c)
EP4 = H(0xbebbbd41c5d26bf1); EP5 = H(0x3e66376972bea4d0)
SMALL = H(0x3fd62e4200000000); MED = H(0x3ff0a2b200000000); TINY = H(0x3e30000000000000)
E1 = H(0x4005BF0A8B145769)

def mexp(x):
    if x != x: return x
    if x > O_THR: return math.inf
    if x < U_THR: return 0.0
    ax = abs(x)
    if ax <= SMALL:
        if ax < TINY: return x + 1.0
        k = 0; hi = lo = 0.0
    elif ax < MED:
        if x == 1.0: return E1
        k = -1 if x <= 0 else 1
        hi = x + k * (-LN2HI); lo = k * LN2LO; x = hi - lo
    else:
        k = int(x * INVLN2 + (0.5 if x > 0 else -0.5))
        t = float(k)
        hi = x + t * (-LN2HI); lo = t * LN2LO; x = hi - lo
    t = x * x
    P = (((t * EP5 + EP4) * t + EP3) * t + EP2) * t + EP1
    c = x - t * P
    xc = x * c
    if k == 0:
        return (x - xc / (c + (-2.0))) + 1.0
    y = (hi - (lo - xc / (2.0 - c))) + 1.0
    return math.ldexp(y, k)

# ---------------- log (fdlibm e_log.c) ----------------
ln2_hi = H(0x3fe62e42fee00000); ln2_lo = H(0x3dea39ef35793c76); two54 = H(0x4350000000000000)
Lg1 = H(0x3FE5555555555593); Lg2 = H(0x3FD999999997FA04); Lg3 = H(0x3FD2492494229359)
Lg4 = H(0x3FCC71C51D8E78AF); Lg5 = H(0x3FC7466496CB03DE); Lg6 = H(0x3FC39A09D078C69F)
Lg7 = H(0x3FC2F112DF3E5244)
THIRD = 0.33333333333333333

def flog(x):
    hx = hi_word(x); lx = lo_word(x)
    k = 0
    if hx < 0x00100000:
        if ((hx & 0x7fffffff) | lx) == 0: return -math.inf
        if hx < 0: return math.nan
        k -= 54; x *= two54; hx = hi_word(x)
    if hx >= 0x7ff00000: return x + x
    k += (hx >> 20) - 1023
    hx &= 0x000fffff
    i = (hx + 0x95f64) & 0x100000
    x = set_hi(x, hx | (i ^ 0x3ff00000))
    k += (i >> 20)
    f = x - 1.0
    if (0x000fffff & (2 + hx)) < 3:
        if f == 0.0:
            if k == 0: return 0.0
            dk = float(k); return dk * ln2_hi + dk * ln2_lo
        R = f * f * (0.5 - THIRD * f)
        if k == 0: return f - R
        dk = float(k); return dk * ln2_hi - ((R - dk * ln2_lo) - f)
    s = f / (2.0 + f)
    dk = float(k)
    z = s * s
    i = hx - 0x6147a
    w = z * z
    j = 0x6b851 - hx
    t1 = w * (Lg2 + w * (Lg4 + w * Lg6))
    t2 = z * (Lg1 + w * (Lg3 + w * (Lg5 + w * Lg7)))
    i |= j
    R = t2 + t1
    if i > 0:
        hfsq = 0.5 * f * f
        if k == 0: return f - (hfsq - s * (hfsq + R))
        return dk * ln2_hi - ((hfsq - (s * (hfsq + R) + dk * ln2_lo)) - f)
    if k == 0: return f - s * (f - R)
    return dk * ln2_hi - ((s * (f - R) - dk * ln2_lo) - f)

# ---------------- log10 (fdlibm e_log10.c) ----------------
ivln10 = H(0x3FDBCB7B1526E50E); log10_2hi = H(0x3FD34413509F6000); log10_2lo = H(0x3D59FEF311F12B36)

def flog10(x):
    hx = hi_word(x); lx = lo_word(x)
    k = 0
    if hx < 0x00100000:
        if ((hx & 0x7fffffff) | lx) == 0: return -math.inf
        if hx < 0: return math.nan
        k -= 54; x *= two54; hx = hi_word(x)
    if hx >= 0x7ff00000: return x + x
    k += (hx >> 20) - 1023
    i = 1 if k < 0 else 0
    hx = (hx & 0x000fffff) | ((0x3ff - i) << 20)
    y = float(k + i)
    x = set_hi(x, hx)
    z = y * log10_2lo + ivln10 * flog(x)
    return z + y * log10_2hi
