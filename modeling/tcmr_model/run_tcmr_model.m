function run_tcmr_model(name, suffix)
if nargin < 2, suffix = ''; end
% BEZ2018 AN model + Viswanathan CN unit (CF 1 kHz) on one tcmr condition.
% Model calls and settings as in the authors' predictCMR.m; the CF list keeps
% their cams spacing (30 CFs over 125-8000 Hz) but is shifted so one CF is 1 kHz.
here = fileparts(mfilename('fullpath'));
up = fullfile(here, '..', 'viswanathan2024', 'upstream');
addpath(fullfile(up, 'BEZ2018model')); addpath(fullfile(up, 'modeling-consonant-confusions'));
S = load(fullfile(here, ['stimuli' suffix], [name '.mat']));
fs_model = 100e3; nrep1 = 30; cohc = 1; cihc = 1; species = 2; noiseType = 0;
spont = 10; implnt = 0; tabs = 0.6e-3; trel = 0.6e-3; bw = 1e-3;
step = (cams(8000) - cams(125)) / 29;
k = ceil((cams(125) - cams(1000)) / step):floor((cams(8000) - cams(1000)) / step);
list_CFs = invcams(cams(1000) + k * step); indCF = find(k == 0);
CF0 = list_CFs(indCF);
used = find(((list_CFs >= CF0) & (list_CFs < 2*CF0)) | ((list_CFs < CF0) & (list_CFs > CF0/4)));
[nL, nT, ~] = size(S.x);
x1 = resample(squeeze(S.x(1, 1, :))', fs_model, S.fs);
T = numel(x1) / fs_model; nb = round(T / bw); nper = round(bw * fs_model);
x1 = x1(1:nb*nper); T = nb * bw;
CN = zeros(nL, nT, nb); AN1k = zeros(nL, nT, nb);
fprintf('%s | %s: %d levels x %d tokens, %d CFs, %.2f s\n', datestr(now, 31), name, nL, nT, numel(used), T);
t0 = tic;
for L = 1:nL
    for tok = 1:nT
        x = resample(squeeze(S.x(L, tok, :))', fs_model, S.fs); x = x(1:nb*nper);
        psth = zeros(numel(list_CFs), nb);
        for c = used
            vihc = model_IHC_BEZ2018(x, list_CFs(c), nrep1, 1/fs_model, T, cohc, cihc, species);
            out1 = model_Synapse_BEZ2018(vihc, list_CFs(c), nrep1, 1/fs_model, noiseType, implnt, spont, tabs, trel);
            psth(c, :) = sum(reshape(out1(1:nb*nper), nper, nb)) / nrep1 / bw;
        end
        tmp = CNunit(psth, list_CFs, indCF, bw);
        CN(L, tok, :) = tmp(1:nb); AN1k(L, tok, :) = psth(indCF, :);
    end
    fprintf('%s | level %d/%d (%.1f min)\n', datestr(now, 31), L, nL, toc(t0)/60);
end
levels = S.levels; target_on = S.target_on; burst_s = S.burst_s;
save(fullfile(here, ['results' suffix], [name '.mat']), 'CN', 'AN1k', 'levels', 'target_on', 'burst_s', 'bw', 'list_CFs', 'indCF', 'used', '-v7');
fprintf('%s | done in %.1f min\n', datestr(now, 31), toc(t0)/60);
end
