function [thr, Lev, dRate] = fig3_threshold(f, cohc, r0, P, Lguess)
% Rate threshold of the model AN fiber for a tone at f Hz: the level
% (dB SPL) at which the time-averaged rate from 25 ms on exceeds the
% no-tone rate r0 by P.criterion (10) spikes/s (paper, text line 191).
%
% The level grid is 1 dB. Instead of running every level of the grid,
% the search (i) steps down or up from Lguess in P.L_coarse-dB steps until
% the criterion is bracketed, (ii) bisects the bracket down to adjacent
% 1-dB levels, and (iii) interpolates linearly between those two levels.
% For a rate that grows monotonically with level below threshold this
% gives exactly the result of scanning the whole 1-dB grid from the
% bottom; run_fig3.m checks that against full scans at several
% frequencies. Returns NaN if the criterion is not reached by P.L_max
% (and -Inf if it is already exceeded at P.L_min).
%   Lev, dRate - the levels run and their rate increase re r0 (spikes/s)
crit = P.criterion;
Lev = []; dRate = [];
    function d = drate(L)
        k = find(Lev == L, 1);
        if isempty(k)
            d = fig3_rate(fig3_tone(f, L, P), cohc, P) - r0;
            Lev(end+1) = L; dRate(end+1) = d;
        else
            d = dRate(k);
        end
    end
L = min(max(round(Lguess), P.L_min), P.L_max);
if drate(L) >= crit
    Lhi = L;                                   % step down to get below
    while true
        Llo = max(Lhi - P.L_coarse, P.L_min);
        if drate(Llo) < crit, break; end
        if Llo == P.L_min, thr = -Inf; return; end
        Lhi = Llo;
    end
else
    Llo = L;                                   % step up to get above
    while true
        Lhi = min(Llo + P.L_coarse, P.L_max);
        if drate(Lhi) >= crit, break; end
        if Lhi == P.L_max, thr = NaN; return; end
        Llo = Lhi;
    end
end
while Lhi - Llo > 1                            % bisect to adjacent 1-dB levels
    m = floor((Llo + Lhi) / 2);
    if drate(m) >= crit, Lhi = m; else, Llo = m; end
end
dlo = drate(Llo); dhi = drate(Lhi);
thr = Llo + (crit - dlo) / (dhi - dlo);
[Lev, k] = sort(Lev); dRate = dRate(k);
end
