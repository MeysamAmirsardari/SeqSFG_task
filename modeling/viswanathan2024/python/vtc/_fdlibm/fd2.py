"""fdlibm pow and sin/cos (5.3) in pure Python."""
import math
from .fd import d2u, u2d, hi_word, lo_word, set_hi, H

def set_lo(x, l): return u2d((d2u(x) & 0xFFFFFFFF00000000) | (l & 0xFFFFFFFF))
def mk(hi, lo=0): return u2d(((hi & 0xFFFFFFFF) << 32) | (lo & 0xFFFFFFFF))

bp = (1.0, 1.5); dp_h = (0.0, H(0x3FE2B80340000000)); dp_l = (0.0, H(0x3E4CFDEB43CFD006))
two53 = H(0x4340000000000000); huge = 1.0e300; tiny = 1.0e-300
L1 = H(0x3FE3333333333303); L2 = H(0x3FDB6DB6DB6FABFF); L3 = H(0x3FD55555518F264D)
L4 = H(0x3FD17460A91D4101); L5 = H(0x3FCD864A93C9DB65); L6 = H(0x3FCA7E284A454EEF)
P1 = H(0x3FC555555555553E); P2 = H(0xBF66C16C16BEBD93); P3 = H(0x3F11566AAF25DE2C)
P4 = H(0xBEBBBD41C5D26BF1); P5 = H(0x3E66376972BEA4D0)
lg2 = H(0x3FE62E42FEFA39EF); lg2_h = H(0x3FE62E4300000000); lg2_l = H(0xBE205C610CA86C39)
ovt = 8.0085662595372944372e-17
cp = H(0x3FEEC709DC3A03FD); cp_h = H(0x3FEEC709E0000000); cp_l = H(0xBE3E2FE0145B01F5)
ivln2 = H(0x3FF71547652B82FE); ivln2_h = H(0x3FF7154760000000); ivln2_l = H(0x3E54AE0BF85DDF44)

def s32(v):
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v & 0x80000000 else v

def fpow(x, y):
    hx = hi_word(x); lx = lo_word(x); hy = hi_word(y); ly = lo_word(y)
    ix = hx & 0x7fffffff; iy = hy & 0x7fffffff
    if (iy | ly) == 0: return 1.0
    if ix > 0x7ff00000 or (ix == 0x7ff00000 and lx != 0) or iy > 0x7ff00000 or (iy == 0x7ff00000 and ly != 0):
        return x + y
    yisint = 0
    if hx < 0:
        if iy >= 0x43400000: yisint = 2
        elif iy >= 0x3ff00000:
            k = (iy >> 20) - 0x3ff
            if k > 20:
                j = ly >> (52 - k)
                if ((j << (52 - k)) & 0xFFFFFFFF) == ly: yisint = 2 - (j & 1)
            elif ly == 0:
                j = iy >> (20 - k)
                if (j << (20 - k)) == iy: yisint = 2 - (j & 1)
    if ly == 0:
        if iy == 0x7ff00000:
            if ((ix - 0x3ff00000) | lx) == 0: return y - y
            elif ix >= 0x3ff00000: return y if hy >= 0 else 0.0
            else: return -y if hy < 0 else 0.0
        if iy == 0x3ff00000:
            return 1.0 / x if hy < 0 else x
        if hy == 0x40000000: return x * x
        if hy == 0x3fe00000:
            if hx >= 0: return math.sqrt(x)
    ax = abs(x)
    if lx == 0:
        if ix == 0x7ff00000 or ix == 0 or ix == 0x3ff00000:
            z = ax
            if hy < 0: z = 1.0 / z if z != 0 else math.inf
            if hx < 0:
                if ((ix - 0x3ff00000) | yisint) == 0: z = math.nan
                elif yisint == 1: z = -z
            return z
    n = (hx >> 31) + 1   # arithmetic shift: hx<0 -> -1+1 = 0
    if (n | yisint) == 0: return math.nan
    s = 1.0
    if (n | (yisint - 1)) == 0: s = -1.0
    if iy > 0x41e00000:
        if iy > 0x43f00000:
            if ix <= 0x3fefffff: return math.inf if hy < 0 else 0.0
            if ix >= 0x3ff00000: return math.inf if hy > 0 else 0.0
        if ix < 0x3fefffff: return s * (math.inf if hy < 0 else 0.0)
        if ix > 0x3ff00000: return s * (math.inf if hy > 0 else 0.0)
        t = ax - 1.0
        w = (t * t) * (0.5 - t * (0.3333333333333333333333 - t * 0.25))
        u = ivln2_h * t
        v = t * ivln2_l - w * ivln2
        t1 = set_lo(u + v, 0)
        t2 = v - (t1 - u)
    else:
        n = 0
        if ix < 0x00100000:
            ax *= two53; n -= 53; ix = hi_word(ax)
        n += (ix >> 20) - 0x3ff
        j = ix & 0x000fffff
        ix = j | 0x3ff00000
        if j <= 0x3988E: k = 0
        elif j < 0xBB67A: k = 1
        else:
            k = 0; n += 1; ix -= 0x00100000
        ax = set_hi(ax, ix)
        u = ax - bp[k]
        v = 1.0 / (ax + bp[k])
        ss = u * v
        s_h = set_lo(ss, 0)
        t_h = mk(((ix >> 1) | 0x20000000) + 0x00080000 + (k << 18), 0)
        t_l = ax - (t_h - bp[k])
        s_l = v * ((u - s_h * t_h) - s_h * t_l)
        s2 = ss * ss
        r = s2 * s2 * (L1 + s2 * (L2 + s2 * (L3 + s2 * (L4 + s2 * (L5 + s2 * L6)))))
        r += s_l * (s_h + ss)
        s2 = s_h * s_h
        t_h = set_lo(3.0 + s2 + r, 0)
        t_l = r - ((t_h - 3.0) - s2)
        u = s_h * t_h
        v = s_l * t_h + t_l * ss
        p_h = set_lo(u + v, 0)
        p_l = v - (p_h - u)
        z_h = cp_h * p_h
        z_l = cp_l * p_h + p_l * cp + dp_l[k]
        t = float(n)
        t1 = set_lo(((z_h + z_l) + dp_h[k]) + t, 0)
        t2 = z_l - (((t1 - t) - dp_h[k]) - z_h)
    y1 = set_lo(y, 0)
    p_l = (y - y1) * t1 + y * t2
    p_h = y1 * t1
    z = p_l + p_h
    j = hi_word(z); i = lo_word(z)
    if j >= 0x40900000:
        if ((j - 0x40900000) | i) != 0: return s * math.inf
        elif p_l + ovt > z - p_h: return s * math.inf
    elif (j & 0x7fffffff) >= 0x4090cc00:
        if (s32(j - s32(0xc090cc00)) | i) != 0: return s * 0.0
        elif p_l <= z - p_h: return s * 0.0
    i = j & 0x7fffffff
    k = (i >> 20) - 0x3ff
    n = 0
    if i > 0x3fe00000:
        n = s32(j + (0x00100000 >> (k + 1)))
        k = ((n & 0x7fffffff) >> 20) - 0x3ff
        t = mk(n & ~(0x000fffff >> k), 0)
        n = ((n & 0x000fffff) | 0x00100000) >> (20 - k)
        if j < 0: n = -n
        p_h -= t
    t = set_lo(p_l + p_h, 0)
    u = t * lg2_h
    v = (p_l - (t - p_h)) * lg2 + t * lg2_l
    z = u + v
    w = v - (z - u)
    t = z * z
    t1 = z - t * (P1 + t * (P2 + t * (P3 + t * (P4 + t * P5))))
    r = (z * t1) / (t1 - 2.0) - (w + z * w)
    z = 1.0 - (r - z)
    j = hi_word(z)
    j += (n << 20)
    if (j >> 20) <= 0: z = math.ldexp(z, n)
    else: z = set_hi(z, j)
    return s * z

# ---- sin / cos ----
S1 = H(0xBFC5555555555549); S2 = H(0x3F8111111110F8A6); S3 = H(0xBF2A01A019C161D5)
S4 = H(0x3EC71DE357B1FE7D); S5 = H(0xBE5AE5E68A2B9CEB); S6 = H(0x3DE5D93A5ACFD57C)
C1 = H(0x3FA555555555554C); C2 = H(0xBF56C16C16C15177); C3 = H(0x3EFA01A019CB1590)
C4 = H(0xBE927E4F809C52AD); C5 = H(0x3E21EE9EBDB4B1C4); C6 = H(0xBDA8FAE9BE8838D4)

def k_sin(x, y, iy):
    ix = hi_word(x) & 0x7fffffff
    if ix < 0x3e400000:
        if int(x) == 0: return x
    z = x * x; v = z * x
    r = S2 + z * (S3 + z * (S4 + z * (S5 + z * S6)))
    if iy == 0: return x + v * (S1 + z * r)
    return x - ((z * (0.5 * y - v * r) - y) - v * S1)

def k_cos(x, y):
    ix = hi_word(x) & 0x7fffffff
    if ix < 0x3e400000:
        if int(x) == 0: return 1.0
    z = x * x
    r = z * (C1 + z * (C2 + z * (C3 + z * (C4 + z * (C5 + z * C6)))))
    if ix < 0x3FD33333:
        return 1.0 - (0.5 * z - (z * r - x * y))
    if ix > 0x3fe90000: qx = 0.28125
    else: qx = mk(ix - 0x00200000, 0)
    hz = 0.5 * z - qx
    a = 1.0 - qx
    return a - (hz - (z * r - x * y))

npio2_hw = [0x3FF921FB, 0x400921FB, 0x4012D97C, 0x401921FB, 0x401F6A7A, 0x4022D97C,
0x4025FDBB, 0x402921FB, 0x402C463A, 0x402F6A7A, 0x4031475C, 0x4032D97C,
0x40346B9C, 0x4035FDBB, 0x40378FDB, 0x403921FB, 0x403AB41B, 0x403C463A,
0x403DD85A, 0x403F6A7A, 0x40407E4C, 0x4041475C, 0x4042106C, 0x4042D97C,
0x4043A28C, 0x40446B9C, 0x404534AC, 0x4045FDBB, 0x4046C6CB, 0x40478FDB,
0x404858EB, 0x404921FB]
invpio2 = H(0x3FE45F306DC9C883)
pio2_1 = H(0x3FF921FB54400000); pio2_1t = H(0x3DD0B4611A626331)
pio2_2 = H(0x3DD0B4611A600000); pio2_2t = H(0x3BA3198A2E037073)
pio2_3 = H(0x3BA3198A2E000000); pio2_3t = H(0x397B839A252049C1)

def rem_pio2(x):
    hx = hi_word(x); ix = hx & 0x7fffffff
    if ix <= 0x3fe921fb: return 0, x, 0.0
    if ix < 0x4002d97c:
        if hx > 0:
            z = x - pio2_1
            if ix != 0x3ff921fb:
                y0 = z - pio2_1t; y1 = (z - y0) - pio2_1t
            else:
                z -= pio2_2; y0 = z - pio2_2t; y1 = (z - y0) - pio2_2t
            return 1, y0, y1
        z = x + pio2_1
        if ix != 0x3ff921fb:
            y0 = z + pio2_1t; y1 = (z - y0) + pio2_1t
        else:
            z += pio2_2; y0 = z + pio2_2t; y1 = (z - y0) + pio2_2t
        return -1, y0, y1
    if ix <= 0x413921fb:
        t = abs(x)
        n = int(t * invpio2 + 0.5)
        fn = float(n)
        r = t - fn * pio2_1
        w = fn * pio2_1t
        if n < 32 and ix != npio2_hw[n - 1]:
            y0 = r - w
        else:
            j = ix >> 20
            y0 = r - w
            i = j - ((hi_word(y0) >> 20) & 0x7ff)
            if i > 16:
                t = r; w = fn * pio2_2; r = t - w
                w = fn * pio2_2t - ((t - r) - w)
                y0 = r - w
                i = j - ((hi_word(y0) >> 20) & 0x7ff)
                if i > 49:
                    t = r; w = fn * pio2_3; r = t - w
                    w = fn * pio2_3t - ((t - r) - w)
                    y0 = r - w
        y1 = (r - y0) - w
        if hx < 0: return -n, -y0, -y1
        return n, y0, y1
    raise NotImplementedError('large argument reduction (|x| > 2^19*pi/2)')

def fsin(x):
    ix = hi_word(x) & 0x7fffffff
    if ix <= 0x3fe921fb: return k_sin(x, 0.0, 0)
    if ix >= 0x7ff00000: return x - x
    n, y0, y1 = rem_pio2(x)
    n &= 3
    if n == 0: return k_sin(y0, y1, 1)
    if n == 1: return k_cos(y0, y1)
    if n == 2: return -k_sin(y0, y1, 1)
    return -k_cos(y0, y1)

def fcos(x):
    ix = hi_word(x) & 0x7fffffff
    if ix <= 0x3fe921fb: return k_cos(x, 0.0)
    if ix >= 0x7ff00000: return x - x
    n, y0, y1 = rem_pio2(x)
    n &= 3
    if n == 0: return k_cos(y0, y1)
    if n == 1: return -k_sin(y0, y1, 1)
    if n == 2: return -k_cos(y0, y1)
    return k_sin(y0, y1, 1)
