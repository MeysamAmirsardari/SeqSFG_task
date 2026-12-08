"""AMOS ZBESI path for besseli(0, x), real x >= 0 (ZSERI for x <= 2, ZMLRI for 2 < x < RL)."""
import math, struct
from .fd import mexp, flog
from .fd2 import fsin, fcos

D1MACH1 = 2.2250738585072014e-308
D1MACH4 = 2.220446049250313e-16
D1MACH5 = math.log10(2.0)  # 0.30102999566398120 (AMOS uses D1MACH(5)=log10(2))
TOL = max(D1MACH4, 1.0e-18)

def f32(x):
    return struct.unpack('f', struct.pack('f', x))[0]

def azabs(zr, zi):
    u = abs(zr); v = abs(zi); s = u + v
    s = s * 1.0
    if s == 0.0: return 0.0
    if u > v:
        q = v / u; return u * math.sqrt(1.0 + q * q)
    q = u / v; return v * math.sqrt(1.0 + q * q)

def zseri0(x):
    zr, zi = x, 0.0
    az = azabs(zr, zi)
    if az == 0.0: return 1.0
    arm = 1.0e3 * D1MACH1; rtr1 = math.sqrt(arm)
    hzr = 0.5 * zr; hzi = 0.5 * zi
    czr = 0.0; czi = 0.0
    if az > rtr1:
        czr = hzr * hzr - hzi * hzi; czi = hzr * hzi + hzi * hzr
    acz = azabs(czr, czi)
    # log(hz): real positive -> (log(hzr), 0)
    ckr = flog(hzr); cki = 0.0
    dfnu = 0.0; fnup = dfnu + 1.0
    ak1r = ckr * dfnu; ak1i = cki * dfnu
    ak = 0.0  # DGAMLN(1) = GLN(1) = 0
    ak1r = ak1r - ak
    aa = mexp(ak1r)
    coefr = aa * fcos(ak1i); coefi = aa * fsin(ak1i)
    atol = TOL * acz / fnup
    s1r = 1.0; s1i = 0.0
    if not (acz < TOL * fnup):
        ak1r = 1.0; ak1i = 0.0
        ak = fnup + 2.0; s = fnup; aa = 2.0
        while True:
            rs = 1.0 / s
            st_r = ak1r * czr - ak1i * czi
            st_i = ak1r * czi + ak1i * czr
            ak1r = st_r * rs; ak1i = st_i * rs
            s1r = s1r + ak1r; s1i = s1i + ak1i
            s = s + ak; ak = ak + 2.0
            aa = aa * acz * rs
            if not (aa > atol): break
    s2r = s1r * coefr - s1i * coefi
    return s2r * 1.0

def zmlri0(x, sngl=True):
    zr, zi = x, 0.0
    fnu = 0.0; n = 1
    scle = D1MACH1 / TOL
    az = azabs(zr, zi)
    iaz = int(f32(az)) if sngl else int(az)
    ifnu = 0
    inu = ifnu + n - 1
    at = float(iaz) + 1.0
    raz = 1.0 / az
    st_r = zr * raz; st_i = -zi * raz
    ckr = st_r * at * raz; cki = st_i * at * raz
    rzr = (st_r + st_r) * raz; rzi = (st_i + st_i) * raz
    p1r = 0.0; p1i = 0.0; p2r = 1.0; p2i = 0.0
    ack = (at + 1.0) * raz
    rho = ack + math.sqrt(ack * ack - 1.0)
    rho2 = rho * rho
    tst = (rho2 + rho2) / ((rho2 - 1.0) * (rho - 1.0))
    tst = tst / TOL
    ak = at
    found = False
    for i in range(1, 81):
        ptr = p2r; pti = p2i
        p2r = p1r - (ckr * ptr - cki * pti)
        p2i = p1i - (cki * ptr + ckr * pti)
        p1r = ptr; p1i = pti
        ckr = ckr + rzr; cki = cki + rzi
        ap = azabs(p2r, p2i)
        if ap > tst * ak * ak:
            found = True; break
        ak = ak + 1.0
    if not found: raise RuntimeError('ZMLRI no convergence')
    i = i + 1
    k = 0
    if not (inu < iaz):
        p1r = 0.0; p1i = 0.0; p2r = 1.0; p2i = 0.0
        at = float(inu) + 1.0
        st_r = zr * raz; st_i = -zi * raz
        ckr = st_r * at * raz; cki = st_i * at * raz
        ack = at * raz
        tst = math.sqrt(ack / TOL)
        itime = 1
        found = False
        for k in range(1, 81):
            ptr = p2r; pti = p2i
            p2r = p1r - (ckr * ptr - cki * pti)
            p2i = p1i - (ckr * pti + cki * ptr)
            p1r = ptr; p1i = pti
            ckr = ckr + rzr; cki = cki + rzi
            ap = azabs(p2r, p2i)
            if ap < tst: continue
            if itime == 2: found = True; break
            ack = azabs(ckr, cki)
            flam = ack + math.sqrt(ack * ack - 1.0)
            fkap = ap / azabs(p1r, p1i)
            rho = min(flam, fkap)
            tst = tst * math.sqrt(rho / (rho * rho - 1.0))
            itime = 2
        if not found: raise RuntimeError('ZMLRI no convergence (2)')
    k = k + 1
    kk = max(i + iaz, k + inu)
    fkk = float(kk)
    p1r = 0.0; p1i = 0.0
    p2r = scle; p2i = 0.0
    fnf = fnu - float(ifnu); tfnf = fnf + fnf
    bk = mexp(0.0)  # DGAMLN(fkk+1)-DGAMLN(fkk+1)-DGAMLN(1) = 0
    sumr = 0.0; sumi = 0.0
    km = kk - inu
    for _ in range(km):
        ptr = p2r; pti = p2i
        p2r = p1r + (fkk + fnf) * (rzr * ptr - rzi * pti)
        p2i = p1i + (fkk + fnf) * (rzi * ptr + rzr * pti)
        p1r = ptr; p1i = pti
        ak = 1.0 - tfnf / (fkk + tfnf)
        ack = bk * ak
        sumr = sumr + (ack + bk) * p1r
        sumi = sumi + (ack + bk) * p1i
        bk = ack
        fkk = fkk - 1.0
    yr = p2r; yi = p2i
    ptr = zr; pti = zi
    # AZLOG(RZR, RZI): rzi is -0.0 == 0 -> real branch
    str_ = flog(rzr); sti = 0.0
    p1r = -fnf * str_ + ptr
    p1i = -fnf * sti + pti
    ap = 0.0  # DGAMLN(1)
    ptr = p1r - ap; pti = p1i
    p2r = p2r + sumr; p2i = p2i + sumi
    ap = azabs(p2r, p2i)
    p1r = 1.0 / ap
    zm = mexp(ptr)
    str_ = zm * fcos(pti); sti = zm * fsin(pti)
    ckr = str_ * p1r; cki = sti * p1r
    ptr = p2r * p1r; pti = -p2i * p1r
    cnr = ckr * ptr - cki * pti; cni = ckr * pti + cki * ptr
    return yr * cnr - yi * cni

def besseli0(x, sngl=True):
    az = abs(x)
    if az <= 2.0: return zseri0(az)
    return zmlri0(az, sngl)
