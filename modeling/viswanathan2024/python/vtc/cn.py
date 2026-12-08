"""Cochlear-nucleus (CN) unit and PSTH binning, ported from the authors' MATLAB.

Sources (read-only copies under ``modeling/viswanathan2024/upstream/``):

* ``modeling-consonant-confusions/CNunit.m`` (Viswanathan et al., 2022): the CN
  unit, a narrowband cell excited by its on-CF auditory-nerve (AN) channel and
  inhibited by a wideband inhibitor that pools AN channels from two octaves
  below to one octave above CF.  :func:`cn_unit` is a line-by-line port.
* ``modeling-consonant-confusions/cams.m`` / ``invcams.m``: ERB-number scale
  used to space the 30 model CFs (:func:`model_cfs`).
* ``Viswanathan2024_SpectralResolutionAndTemporalCoherence/predictCMR.m``
  lines 69-70: the PSTH in spikes/s from the summed spike counts returned by
  the BEZ2018 synapse model (:func:`psth_from_spikes`).

The module also holds small helpers that reproduce MATLAB's own arithmetic
where numpy differs (:func:`mround`, :func:`colon`, :func:`linspace`).  They
are needed because the CN kernels and the growth-curve grids of
``predictCMR.m`` are built with MATLAB's colon operator and ``linspace``,
whose elements are not computed the way ``numpy.arange``/``numpy.linspace``
compute theirs; :mod:`vtc.cmr` imports them from here.

Indexing: MATLAB indices are 1-based; every index argument in this module is
0-based.  The paper's CN unit at MATLAB ``indCF_model = 22`` (3225.5 Hz) is
``ind_cf = 21`` here (:data:`IND_CF_MODEL`).

Paper vs code: the paper (Sec. II B) describes the inhibitory pool as AN
fibres "spanning 2 octaves below to 1 octave above the CF".  The code's pool
is ``CF/4 < cf < 2*CF`` with both ends open, and it includes the on-CF channel
itself (``list_CFs >= CF``), so the on-CF channel feeds both the excitatory
and the inhibitory path.  We follow the code.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "IND_CF_MODEL",
    "F_LOW",
    "F_HIGH",
    "N_CFS",
    "mround",
    "colon",
    "linspace",
    "cams",
    "invcams",
    "model_cfs",
    "inhibitory_channels",
    "cn_channels",
    "cn_unit",
    "psth_from_spikes",
]

# predictCMR.m model settings
F_LOW = 125.0
F_HIGH = 8000.0
N_CFS = 30
IND_CF_MODEL = 21  # 0-based; MATLAB indCF_model = 22 (CF = 3225.5 Hz)

_EPS = np.finfo(float).eps  # MATLAB eps = 2^-52


# ---------------------------------------------------------------------------
# MATLAB arithmetic helpers
# ---------------------------------------------------------------------------

def mround(x):
    """MATLAB ``round``: halves go away from zero (numpy rounds them to even).

    Computed as ``trunc(x) + sign(x)*(|x - trunc(x)| >= 0.5)``; ``x - trunc(x)``
    is exact in binary floating point, so unlike ``floor(x + 0.5)`` this is
    also right for inputs such as 0.49999999999999994.
    """
    x = np.asarray(x, dtype=float)
    r = np.trunc(x)
    return r + np.where(np.abs(x - r) >= 0.5, np.sign(x), 0.0)


def colon(base, increment, limit):
    """MATLAB ``base:increment:limit`` for real double scalars, bit for bit.

    MATLAB does not build ``a:d:b`` by repeated addition or as ``a + k*d``:
    the first half of the elements is ``a + k*d``, the second half is
    ``last - k*d`` counted back from the end point (which snaps to ``b`` when
    it is within ``2*eps*max(|a|,|b|)``), and the middle element of an even
    number of intervals is ``(a + last)/2``.  This is MathWorks' published
    reference algorithm (``colonop.m``); test_cn_cmr.py checks it against
    MATLAB R2025b on the grids used by the model and on random inputs.
    numpy's ``arange`` (``a + k*d`` throughout) differs from it in the last
    bit of some elements, e.g. in ``0:0.02:2``.
    """
    a = float(base)
    d = float(increment)
    b = float(limit)
    if not (np.isfinite(a) and np.isfinite(d) and np.isfinite(b)):
        raise ValueError("colon() supports finite inputs only")
    if d == 0 or (a < b and d < 0) or (b < a and d > 0):
        return np.zeros(0)
    tol = 2.0 * _EPS * max(abs(a), abs(b))
    sig = 1.0 if d > 0 else -1.0
    # n = number of intervals = number of elements - 1
    if a == np.floor(a) and d == 1:
        n = np.floor(b) - a  # consecutive integers
    elif a == np.floor(a) and d == np.floor(d):
        q = np.floor(a / d)  # integers with integer spacing
        r = a - q * d
        n = np.floor((b - r) / d) - np.floor((a - r) / d)
    else:
        n = float(mround((b - a) / d))
        if sig * (a + n * d - b) > tol:
            n = n - 1
    n = int(n)
    last = a + n * d
    if sig * (last - b) > -tol:
        last = b
    out = np.zeros(n + 1)
    k = np.arange(0, n // 2 + 1, dtype=float)
    ki = k.astype(int)
    out[ki] = a + k * d
    out[n - ki] = last - k * d
    if n % 2 == 0:
        out[n // 2] = (a + last) / 2
    return out


def linspace(d1, d2, n):
    """MATLAB ``linspace(d1, d2, n)`` (R2025b ``linspace.m``), bit for bit.

    MATLAB computes ``d1 + ((0:n-1).*(d2-d1))./(n-1)`` and then sets the end
    points; numpy computes ``d1 + k*((d2-d1)/(n-1))``, which rounds
    differently.  Used for the CF list and for the five d' criteria.
    """
    d1 = float(d1)
    d2 = float(d2)
    n = int(np.floor(n))
    n1 = n - 1
    if d1 == -d2 and n > 2:
        y = np.arange(-n1, n1 + 1, 2, dtype=float) * (d2 / n1)
        y[0] = d1
        y[-1] = d2
        if n1 % 2 == 0:  # odd number of points: exact zero in the middle
            y[n1 // 2] = 0.0
        return y
    k = np.arange(0, n1 + 1, dtype=float)  # 0:n1
    with np.errstate(divide="ignore", invalid="ignore"):
        c = (d2 - d1) * (n1 - 1)  # MATLAB checks this for overflow
        if np.isinf(c):
            if np.isinf(d2 - d1):  # opposite signs overflow
                y = d1 + (d2 / n1) * k - (d1 / n1) * k
            else:
                y = d1 + k * ((d2 - d1) / n1)
        else:
            y = d1 + k * (d2 - d1) / n1  # ((0:n1).*(d2-d1))./n1, left to right
    if y.size:
        if y.size == 1:
            y[0] = d2
        elif d1 == d2:
            y[:] = d1
        else:
            y[0] = d1
            y[-1] = d2
    return y


# ---------------------------------------------------------------------------
# CFs
# ---------------------------------------------------------------------------

def cams(f):
    """ERB-number (Cams) of frequency ``f`` in Hz; upstream ``cams.m``."""
    return 21.4 * np.log10(0.00437 * np.asarray(f, dtype=float) + 1)


def invcams(E):
    """Frequency in Hz of ERB-number ``E``; upstream ``invcams.m``."""
    return (10.0 ** (np.asarray(E, dtype=float) / 21.4) - 1) / 0.00437


def model_cfs(f_low=F_LOW, f_high=F_HIGH, nfilts=N_CFS):
    """The model CFs of predictCMR.m: ``invcams(linspace(cams(125), cams(8000), 30))``.

    30 CFs from 125 to 8000 Hz, equally spaced on the ERB-number scale.
    Index 21 (0-based) is 3225.5 Hz, the CF of the CN unit.
    """
    return invcams(linspace(cams(f_low), cams(f_high), nfilts))


# ---------------------------------------------------------------------------
# CN unit
# ---------------------------------------------------------------------------

def inhibitory_channels(cfs, ind_cf):
    """Boolean mask of the AN channels pooled by the wideband inhibitor.

    CNunit.m: ``(list_CFs >= CF & list_CFs < 2*CF) | (list_CFs < CF & list_CFs > CF/4)``,
    which includes the on-CF channel.  ``ind_cf`` is 0-based.
    """
    cfs = np.asarray(cfs, dtype=float).ravel()
    cf = cfs[ind_cf]
    ind_above = (cfs >= cf) & (cfs < cf * 2)  # "the inhibition is wideband, not lateral"
    ind_below = (cfs < cf) & (cfs > cf / 4)
    return ind_above | ind_below


def cn_channels(cfs, ind_cf):
    """0-based indices of every AN channel the CN unit reads (on-CF + inhibitory).

    For the model CFs and ``ind_cf = 21`` these are channels 10..27
    (MATLAB 11..28, 818-6395 Hz).
    """
    mask = inhibitory_channels(cfs, ind_cf)
    mask[ind_cf] = True
    return np.flatnonzero(mask)


def cn_unit(psth_multichan, cfs, ind_cf, psthbinwidth):
    """Output PSTH of the CN unit at CF index ``ind_cf``; upstream ``CNunit.m``.

    Parameters
    ----------
    psth_multichan : array (n_cfs, n_bins)
        AN PSTHs in spikes/s, one row per CF.
    cfs : array (n_cfs,)
        CFs in Hz (only used to pick the inhibitory channels).
    ind_cf : int
        0-based index of the CN unit's CF in ``cfs`` (MATLAB ``indCF`` - 1).
    psthbinwidth : float
        PSTH bin width in s.

    Returns
    -------
    array (n_bins + 1,)
        As in MATLAB, one sample longer than the input; predictCMR.m keeps
        the first ``n_bins``.

    Notes
    -----
    Kept exactly as in CNunit.m:

    * time axis ``0:bw:(n_bins*bw - bw)`` built with MATLAB's colon rule;
    * excitatory kernel ``exp(-t/5 ms)`` normalised to unit L1 norm;
    * inhibitory kernel ``exp(-(t - 2 ms)/1 ms) .* (1 + sign(t - 2 ms))/2``,
      i.e. weight 1/2 (not 0 or 1) at ``t == 2 ms`` exactly (bin 2 for 1-ms
      bins), normalised to L1 norm 1/1.75 and inverted;
    * inhibitor = ``max(conv(h_excit/n_inhib, sum of pooled PSTHs), 0)``,
      then convolved with the inhibitory kernel; MATLAB ``conv(...,'full')``
      lengths (2n-1, then 3n-2 truncated to 2n-1);
    * output = inhibition + ``conv(h_excit, on-CF PSTH)``, half-wave rectified
      and cut to ``n_bins + 1`` samples.

    ``max(., 0)`` is ``np.fmax`` because MATLAB's ``max`` ignores NaN
    (``max(NaN, 0) == 0``) while ``np.maximum`` propagates it.  Convolutions
    use ``np.convolve`` (direct sums, as MATLAB's ``conv``), never an FFT,
    so exact zeros stay zero before the rectification.
    """
    P = np.asarray(psth_multichan, dtype=float)
    if P.ndim != 2:
        raise ValueError("psth_multichan must be 2-D (n_cfs, n_bins)")
    n_bins = P.shape[1]
    cfs = np.asarray(cfs, dtype=float).ravel()
    if cfs.size != P.shape[0]:
        raise ValueError("cfs must have one entry per PSTH row")
    psthbinwidth = float(psthbinwidth)

    # select inhibitory receptive field (two octaves below & one octave above CF)
    ind_inhib = inhibitory_channels(cfs, ind_cf)
    num_inhib_conns = np.float64(np.count_nonzero(ind_inhib))
    psth_inhib = P[ind_inhib, :]

    # time vector, as MATLAB's 0:psthbinwidth:(size(P,2)*psthbinwidth-psthbinwidth)
    t = colon(0.0, psthbinwidth, n_bins * psthbinwidth - psthbinwidth)

    # excitatory synapse imposes low-pass filtering
    a = 1.0
    tau1 = 5e-3
    h_excit = np.exp(-t / tau1)
    h_excit = a * h_excit / np.sum(np.abs(h_excit))

    # inhibitory synapse imposes low-pass filtering, delay, and inversion
    b = -a / 1.75
    delay_inh = 2e-3
    tau2 = 1e-3
    h_inhib = np.exp(-(t - delay_inh) / tau2) * (1 + np.sign(t - delay_inh)) / 2
    h_inhib = b * h_inhib / np.sum(np.abs(h_inhib))

    # weighted sum of the excitatory and inhibitory synaptic outputs
    with np.errstate(divide="ignore", invalid="ignore"):
        c = np.float64(1.0) / num_inhib_conns  # Inf if the pool is empty, as in MATLAB
        temp = np.fmax(np.convolve(c * h_excit, psth_inhib.sum(axis=0), mode="full"), 0)
    outp_inhib = np.convolve(h_inhib, temp, mode="full")
    outp_excit = np.convolve(h_excit, P[ind_cf, :], mode="full")
    outp = outp_inhib[: outp_excit.size] + outp_excit
    outp = np.fmax(outp, 0)  # half-wave rectify
    return outp[: n_bins + 1]


# ---------------------------------------------------------------------------
# PSTH binning
# ---------------------------------------------------------------------------

def psth_from_spikes(out1, nrep, fs, binwidth):
    """PSTH in spikes/s from the synapse model's summed spike counts.

    predictCMR.m lines 69-70::

        nTimePtsPerPSTHbin = round(psthbinwidth*fs_model);
        psth = sum(reshape(out1, nTimePtsPerPSTHbin, numPSTHbins));
        psth = psth/nrep1/psthbinwidth;

    ``out1`` is the ``psth`` output of ``model_Synapse_BEZ2018`` (spike counts
    summed over ``nrep`` repetitions, one value per 1/fs sample).  MATLAB's
    column-major reshape puts consecutive samples in one bin, which is a
    row-major reshape to ``(n_bins, n_per_bin)`` here.  The division is done
    in MATLAB's order (by ``nrep``, then by ``binwidth``).  The number of bins
    is ``round(len(out1)/n_per_bin)`` (predictCMR.m uses ``round(T*fs/n)``,
    the same number since ``len(out1) == T*fs``); like MATLAB's reshape, a
    length that is not a whole number of bins is an error.
    """
    out1 = np.asarray(out1, dtype=float).ravel()
    n_per_bin = int(mround(binwidth * fs))
    n_bins = int(mround(out1.size / n_per_bin))
    if n_per_bin * n_bins != out1.size:
        raise ValueError(
            f"{out1.size} samples are not {n_bins} bins of {n_per_bin} samples "
            "(MATLAB's reshape would fail)")
    counts = out1.reshape(n_bins, n_per_bin).sum(axis=1)
    return counts / nrep / binwidth
