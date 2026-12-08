function run_ohc_fullloop(fig)
% Attempt an exact reproduction of Fig. 6 (fig = 6) or Fig. 7 (fig = 7).
% The authors' OHC script is not published. Its most likely form is
% predictCMR.m with the vocoding-condition loop replaced by a loop over the
% five cohc values, the Intact stimuli scaled to each condition's level,
% and all 30 CFs simulated in the same loop order. Run it in a fresh MATLAB
% session: the spike-generator random numbers then follow the same sequence
% as a fresh run of theirs, so an exact match is possible if the guess is right.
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

cohcs = 4.^-(0:4);
if fig == 6
    levels = 83*ones(1, 5);
else
    levels = [48 57 64 69 69];
end
nConds = numel(cohcs);
load(p.stim, 'inputComod_intact_voc_currSpread', 'inputCodev_intact_voc_currSpread');

fprintf('%s | Fig. %d full-loop | start\n', datestr(now, 31), fig);
t0 = tic;
psth_comod = zeros(nConds, nSNRs, nCFs, nrep2, numPSTHbins);
psth_codev = zeros(nConds, nSNRs, nCFs, nrep2, numPSTHbins);
CNoutput_comod = zeros(nConds, nSNRs, nrep2, numPSTHbins);
CNoutput_codev = zeros(nConds, nSNRs, nrep2, numPSTHbins);
for whichCond = 1:nConds
    cohc = cohcs(whichCond);
    g = 10^((levels(whichCond) - 48)/20);
    for whichSNR = 1:nSNRs
        for whichCF = 1:nCFs
            CF = list_CFs(whichCF);
            for whichrep = 1:nrep2
                vihc = model_IHC_BEZ2018(g*inputComod_intact_voc_currSpread(1, whichSNR, :), CF, nrep1, ...
                    1/fs_model, T, cohc, cihc, species);
                [out1, ~, ~] = model_Synapse_BEZ2018(vihc, CF, nrep1, 1/fs_model, noiseType, implnt, spont, tabs, trel);
                psth_comod(whichCond, whichSNR, whichCF, whichrep, :) = sum(reshape(out1, nTimePtsPerPSTHbin, numPSTHbins));
                psth_comod(whichCond, whichSNR, whichCF, whichrep, :) = psth_comod(whichCond, whichSNR, whichCF, whichrep, :)/nrep1/psthbinwidth;
                vihc = model_IHC_BEZ2018(g*inputCodev_intact_voc_currSpread(1, whichSNR, :), CF, nrep1, ...
                    1/fs_model, T, cohc, cihc, species);
                [out1, ~, ~] = model_Synapse_BEZ2018(vihc, CF, nrep1, 1/fs_model, noiseType, implnt, spont, tabs, trel);
                psth_codev(whichCond, whichSNR, whichCF, whichrep, :) = sum(reshape(out1, nTimePtsPerPSTHbin, numPSTHbins));
                psth_codev(whichCond, whichSNR, whichCF, whichrep, :) = psth_codev(whichCond, whichSNR, whichCF, whichrep, :)/nrep1/psthbinwidth;
            end
        end
    end
    fprintf('%s | cohc %.6g done (%.1f min)\n', datestr(now, 31), cohc, toc(t0)/60);
end
for whichCond = 1:nConds
    for whichSNR = 1:nSNRs
        for whichrep = 1:nrep2
            temp = CNunit(squeeze(psth_comod(whichCond, whichSNR, :, whichrep, :)), list_CFs, indCF_model, psthbinwidth);
            CNoutput_comod(whichCond, whichSNR, whichrep, :) = temp(1:numPSTHbins);
            temp = CNunit(squeeze(psth_codev(whichCond, whichSNR, :, whichrep, :)), list_CFs, indCF_model, psthbinwidth);
            CNoutput_codev(whichCond, whichSNR, whichrep, :) = temp(1:numPSTHbins);
        end
    end
end
[CMR_avethresh, dprime, CMR] = cmr_from_cn(CNoutput_comod, CNoutput_codev, SNRs);
CMR_mean = mean(CMR_avethresh, 2);
CMR_se = std(CMR_avethresh, [], 2) / sqrt(nrep2);
dprime_ave = squeeze(mean(dprime, 2));
elapsed = toc(t0);
for k = 1:nConds
    fprintf('cohc %-10.6g OFC %4.1f dB SPL | CMR %6.2f +- %5.2f dB\n', cohcs(k), levels(k), CMR_mean(k), CMR_se(k));
    fprintf('    d'' comod: %s\n    d'' codev: %s\n', sprintf('%5.2f ', squeeze(dprime_ave(k, 1, :))), sprintf('%5.2f ', squeeze(dprime_ave(k, 2, :))));
end
save(fullfile(outdir, sprintf('fig%d_fullloop.mat', fig)), 'cohcs', 'levels', 'CNoutput_comod', 'CNoutput_codev', ...
    'CMR', 'CMR_avethresh', 'CMR_mean', 'CMR_se', 'dprime', 'dprime_ave', 'SNRs', 'list_CFs', 'elapsed', '-v7');
fprintf('%s | done in %.1f min\n', datestr(now, 31), elapsed/60);
end
