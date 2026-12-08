function run_ohc(cohc, ofc_spl, tag)
% Figs. 6 and 7 of Viswanathan, Heinz & Shinn-Cunningham (2024): CN-unit
% output for the Intact CMR stimuli with outer-hair-cell damage.
%   cohc    - OHC function (1 normal ... 0 none); the paper uses 4.^-(0:4)
%   ofc_spl - level of the on-frequency component in dB SPL (Fig. 6: 83;
%             Fig. 7, equal loudness: 48, 57, 64, 69, 69)
%   tag     - name for the output file results/matlab/ohc_<tag>.mat
% Same model calls and settings as the authors' predictCMR.m. Their OHC
% script is not published; differences from predictCMR.m:
%   * only the Intact stimuli, scaled by 10^((ofc_spl-48)/20) (the
%     published stimuli have the on-frequency component at 48 dB SPL);
%   * only the AN channels the CN unit reads (indices 11-28, 818-6395 Hz)
%     are simulated; CNunit ignores the others, so its output is the same.
p = vtc_paths();
addpath(p.bez); addpath(p.repo22);
outdir = fullfile(p.results, 'matlab');
if ~exist(outdir, 'dir'), mkdir(outdir); end

f_low = 125; f_high = 8000; nfilts = 30;
list_CFs = invcams(linspace(cams(f_low), cams(f_high), nfilts));
nCFs = numel(list_CFs);
cihc = 1.0; species = 2; noiseType = 0; spont = 10; implnt = 0;
tabs = 0.6e-3; trel = 0.6e-3; fs_model = 100e3;
indCF_model = 22; nrep1 = 30; nrep2 = 5;
T = 0.5; SNRs = [12:-6:-18, -inf]; nSNRs = numel(SNRs);
psthbinwidth = 1e-3;
nTimePtsPerPSTHbin = round(psthbinwidth*fs_model);
numPSTHbins = round((T*fs_model)/nTimePtsPerPSTHbin);

S = load(p.stim);
g = 10^((ofc_spl - 48)/20);
comod = g * reshape(S.inputComod_intact_voc_currSpread(1, :, :), nSNRs, []);
codev = g * reshape(S.inputCodev_intact_voc_currSpread(1, :, :), nSNRs, []);

CF0 = list_CFs(indCF_model);
used = find(((list_CFs >= CF0) & (list_CFs < 2*CF0)) | ((list_CFs < CF0) & (list_CFs > CF0/4)));
assert(ismember(indCF_model, used));

fprintf('%s | cohc %.6g, OFC %.1f dB SPL, %d CFs | start\n', datestr(now, 31), cohc, ofc_spl, numel(used));
t0 = tic;
psth_comod = zeros(nSNRs, nCFs, nrep2, numPSTHbins);
psth_codev = zeros(nSNRs, nCFs, nrep2, numPSTHbins);
for whichSNR = 1:nSNRs
    for whichCF = used
        CF = list_CFs(whichCF);
        for whichrep = 1:nrep2
            vihc = model_IHC_BEZ2018(comod(whichSNR, :), CF, nrep1, 1/fs_model, T, cohc, cihc, species);
            out1 = model_Synapse_BEZ2018(vihc, CF, nrep1, 1/fs_model, noiseType, implnt, spont, tabs, trel);
            psth_comod(whichSNR, whichCF, whichrep, :) = sum(reshape(out1, nTimePtsPerPSTHbin, numPSTHbins)) / nrep1 / psthbinwidth;
            vihc = model_IHC_BEZ2018(codev(whichSNR, :), CF, nrep1, 1/fs_model, T, cohc, cihc, species);
            out1 = model_Synapse_BEZ2018(vihc, CF, nrep1, 1/fs_model, noiseType, implnt, spont, tabs, trel);
            psth_codev(whichSNR, whichCF, whichrep, :) = sum(reshape(out1, nTimePtsPerPSTHbin, numPSTHbins)) / nrep1 / psthbinwidth;
        end
    end
    fprintf('%s | SNR %g done (%.1f min)\n', datestr(now, 31), SNRs(whichSNR), toc(t0)/60);
end
CNoutput_comod = zeros(nSNRs, nrep2, numPSTHbins);
CNoutput_codev = zeros(nSNRs, nrep2, numPSTHbins);
for whichSNR = 1:nSNRs
    for whichrep = 1:nrep2
        temp = CNunit(squeeze(psth_comod(whichSNR, :, whichrep, :)), list_CFs, indCF_model, psthbinwidth);
        CNoutput_comod(whichSNR, whichrep, :) = temp(1:numPSTHbins);
        temp = CNunit(squeeze(psth_codev(whichSNR, :, whichrep, :)), list_CFs, indCF_model, psthbinwidth);
        CNoutput_codev(whichSNR, whichrep, :) = temp(1:numPSTHbins);
    end
end
elapsed = toc(t0);
save(fullfile(outdir, sprintf('ohc_%s.mat', tag)), 'cohc', 'ofc_spl', 'CNoutput_comod', 'CNoutput_codev', ...
    'psth_comod', 'psth_codev', 'list_CFs', 'used', 'SNRs', 'nrep1', 'nrep2', 'elapsed', '-v7');
fprintf('%s | done in %.1f min\n', datestr(now, 31), elapsed/60);
end
