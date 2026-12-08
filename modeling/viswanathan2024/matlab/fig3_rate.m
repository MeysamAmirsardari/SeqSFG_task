function [r_mr, r_psth, mr, psth] = fig3_rate(x, cohc, P, nrep)
% Time-averaged firing rate (spikes/s) of the model AN fiber at P.CF from
% P.t_onset (25 ms) to the end of the P.T-s response, for stimulus x (Pa).
%   r_mr   - from the synapse's analytic mean rate (2nd output of
%            model_Synapse_BEZ2018), averaged over the nrep repetitions
%   r_psth - from the spike counts (PSTH) of the same call
% Model calls and settings as in predictCMR.m (reptime = P.T).
if nargin < 4, nrep = P.nrep; end
vihc = model_IHC_BEZ2018(x, P.CF, nrep, 1/P.fs, P.T, cohc, P.cihc, P.species);
[psth, mr] = model_Synapse_BEZ2018(vihc, P.CF, nrep, 1/P.fs, P.noiseType, ...
    P.implnt, P.spont, P.tabs, P.trel);
i0 = round(P.t_onset * P.fs) + 1;              % first sample at 25 ms
r_mr = mean(mr(i0:end));
r_psth = sum(psth(i0:end)) / nrep / ((numel(psth) - i0 + 1) / P.fs);
end
