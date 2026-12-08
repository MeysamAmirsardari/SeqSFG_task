"""MATLAB besseli(0,x), real x>=0: CSERI (x<=2) and the complex SLATEC-style CMLRI (2<x<RL),
real-argument path, operation order taken from the disassembly of libmwmathspec CMLRI."""
import math
from .fd import mexp
from .amos import zseri0, TOL, D1MACH1

def cmlri0(x):
    az = abs(x)
    iaz = int(az)
    inu = 0
    at = float(iaz) + 1.0
    ck = at / x
    rz = 2.0 / x
    scle = (1000.0 * D1MACH1) / TOL
    ack = (at + 1.0) / az
    rho = ack + math.sqrt((ack * ack + (-1.0)) + 0.0)
    rho2 = rho * rho
    tst = ((rho2 + rho2) / ((rho + (-1.0)) * (rho2 + (-1.0)))) / TOL
    ak = at; p1 = 0.0; p2 = 1.0
    for i in range(1, 81):
        pt = p2
        p2 = p1 - p2 * ck
        p1 = pt
        ck = rz + ck
        ap = abs(p2)
        if ap > ak * (tst * ak):
            break
        ak = ak + 1.0
    else:
        raise RuntimeError('CMLRI: no convergence')
    if not (inu < iaz):
        raise NotImplementedError('second CMLRI loop (x < 1) not needed for x > 2')
    k = 0
    kk = max(i + 1 + iaz, k + inu + 1)
    fkk = float(kk)
    fnf = 0.0; tfnf = fnf + fnf
    bk = mexp(0.0 - 0.0)   # exp(GAMLN(FKK+1)-GAMLN(FKK+1)-GAMLN(1)), GAMLN(1)=0
    p1 = 0.0; p2 = scle; sm = 0.0
    for _ in range(kk - inu):
        pt = p2
        w = rz * (fnf + fkk)
        p2 = p1 + pt * w
        p1 = pt
        akk = 1.0 - tfnf / (tfnf + fkk)
        ack = bk * akk
        sm = sm + pt * (bk + ack)
        bk = ack
        fkk = fkk + (-1.0)
    y = p2
    ptr = x - 0.0              # (-FNF*log(RZ)) + Z.re - GAMLN(1)
    p2 = p2 + sm
    ap = abs(p2)
    p1 = 1.0 / ap
    ckr = p1 * mexp(ptr)
    ptr2 = p2 * p1
    cnorm = ckr * ptr2
    return y * cnorm

def besseli0(x):
    az = abs(x)
    if az <= 2.0: return zseri0(az)
    if az < 21.784271729432426:  # RL = 1.2*DIG+3
        return cmlri0(az)
    raise NotImplementedError('asymptotic branch (x >= RL)')
