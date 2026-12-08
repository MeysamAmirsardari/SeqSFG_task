function P = fig3_params()
% Settings for the Fig. 3 replication of Viswanathan, Heinz &
% Shinn-Cunningham (2024, JASA 156:3862-3876): model auditory-nerve (AN)
% threshold tuning curves, rate-level curves and ERB vs threshold for
% outer-hair-cell (OHC) damage, all for the fiber at CF list_CFs(22).
%
% The AN-model settings are those of the authors' predictCMR.m. The paper
% (Sec. II B, text lines 189-201) leaves the stimulus and analysis details
% below open; each choice made here says why.
p = vtc_paths();
addpath(p.bez);    % BEZ2018 MEX files and ffGn_2018.m (called from the MEX)
addpath(p.repo22); % cams.m / invcams.m of the 2022 model
P.paths = p;

% CF exactly as predictCMR.m computes it: 30 ERB-spaced CFs, index 22
f_low = 125; f_high = 8000; nfilts = 30;
P.list_CFs = invcams(linspace(cams(f_low), cams(f_high), nfilts));
P.indCF = 22;
P.CF = P.list_CFs(P.indCF);          % 3225.5 Hz

% AN model (predictCMR.m): human Shera tuning, fixed fGn, spont 10/s
P.cihc = 1.0; P.species = 2; P.noiseType = 0; P.spont = 10; P.implnt = 0;
P.tabs = 0.6e-3; P.trel = 0.6e-3; P.fs = 100e3;

% OHC damage: the five values in the Fig. 3 legend (4^0 ... 4^-4)
P.cohc = 4.^-(0:4);

% Tone: 0.5 s (paper). Ramps are not stated for the tones; 10-ms
% raised-cosine (cos^2) ramps as in the CMR stimuli (paper line 33; the
% published CMRtestStimuli.mat onsets follow a cos^2 shape). As in
% predictCMR.m, reptime = T = stimulus length, so repetitions run back to
% back and the analysis window (25 ms on) includes the offset ramp.
P.T = 0.5; P.ramp = 10e-3;

% Rate measure: time average from 25 ms on (paper) of the synapse's
% analytic mean rate (2nd output of model_Synapse_BEZ2018) for nrep = 1.
% Threshold criterion: 10 spikes/s above the no-tone rate (Liberman 1978).
P.t_onset = 25e-3; P.criterion = 10; P.nrep = 1;

% Tone-frequency grid for the tuning curves: 1/32-octave steps anchored
% on CF so that CF itself is sampled, spanning 1001-4974 Hz (the paper's
% axis spans about 1.14-4.46 kHz).
P.f_tc = P.CF * 2.^((-54:20)/32);

% Level grids. Threshold search: 1-dB grid, -20 ... 140 dB SPL, refined
% only around the crossing (fig3_threshold.m). Rate-level curves at CF:
% the full 1-dB grid -10 ... 110 dB SPL (Fig. 3B plots -5 ... 90).
P.L_min = -20; P.L_max = 140; P.L_coarse = 8;
P.L_rl = -10:1:110;
end
