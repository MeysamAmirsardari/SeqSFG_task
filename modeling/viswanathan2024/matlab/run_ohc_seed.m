function run_ohc_seed(cohc, ofc_spl, tag, seed)
% run_ohc with a different spike-generator random stream, to measure
% run-to-run variability of the Fig. 6/7 CMR.
% The BEZ2018 synapse draws spike times with MATLAB's rand. Its fixed fGn
% (ffGn_2018, noiseType 0) calls randn('seed',37) on every call; the first
% such call switches MATLAB to the legacy generators and restarts rand at
% the default twister state, so every fresh session gives the same spikes.
% Making that switch here and then seeding rand gives a new, reproducible
% stream: later randn('seed',37) calls do not reset rand (checked
% 2026-12-07, MATLAB R2025b).
randn('seed', 37);
rand('twister', seed);
run_ohc(cohc, ofc_spl, tag);
end
