function run_fig4()
% Reproduce Fig. 4(A,B) of Viswanathan, Heinz & Shinn-Cunningham (2024):
% run the authors' predictCMR.m unchanged in a fresh MATLAB session, then
% save its results and both figures to results/matlab/.
% Run from a fresh session: matlab -batch "run_fig4" (the spike-generator
% random numbers then start from the same state as a fresh run of theirs).
p = vtc_paths();
addpath(p.bez); addpath(p.repo22);
outdir = fullfile(p.results, 'matlab');
if ~exist(outdir, 'dir'), mkdir(outdir); end
fprintf('%s | MATLAB %s | start\n', datestr(now, 31), version);
t0 = tic;
run(fullfile(p.repo24, 'predictCMR.m'));
elapsed = toc(t0);
fprintf('%s | done in %.1f min\n', datestr(now, 31), elapsed/60);
CMR_mean = squeeze(mean(CMR_avethresh, 2));
CMR_se = squeeze(std(CMR_avethresh, [], 2) / sqrt(nrep2));
fprintf('CMR (dB), mean +- SE over %d repeats: Intact %.2f +- %.2f | Vocoded %.2f +- %.2f | Current Spread %.2f +- %.2f\n', ...
    nrep2, CMR_mean(1), CMR_se(1), CMR_mean(2), CMR_se(2), CMR_mean(3), CMR_se(3));
save(fullfile(outdir, 'fig4_predictCMR.mat'), 'CMR', 'CMR_avethresh', 'CMR_mean', 'CMR_se', ...
    'dprime', 'dprime_aveReps', 'dprime_steReps', 'CNoutput_comod', 'CNoutput_codev', ...
    'psth_comod', 'psth_codev', 'list_CFs', 'SNRs', 'varyDprimeThresh', 'nrep1', 'nrep2', ...
    'elapsed', '-v7');
figs = findobj('Type', 'figure');
for k = 1:numel(figs)
    f = figs(k);
    f.Position(3:4) = [1400 450];
    exportgraphics(f, fullfile(outdir, sprintf('fig4_matlab_figure%d.png', f.Number)), 'Resolution', 150);
end
end
