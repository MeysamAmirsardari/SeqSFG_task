function combine_ohc(fig)
% Combine the five run_ohc outputs of Fig. 6 (fig = 6, equal SPL) or Fig. 7
% (fig = 7, equal loudness) into d' curves, CMR per repeat (cmr_from_cn,
% i.e. the authors' method), a one-way ANOVA across cohc, and a figure.
% The five cohc conditions are processed in one array, the way
% predictCMR.m processes its three vocoding conditions.
p = vtc_paths();
outdir = fullfile(p.results, 'matlab');
figdir = fullfile(p.results, 'figures');
if ~exist(figdir, 'dir'), mkdir(figdir); end
K = 0:4;
for k = K
    R = load(fullfile(outdir, sprintf('ohc_fig%d_k%d.mat', fig, k)));
    if k == 0
        [nSNRs, nrep2, nbins] = size(R.CNoutput_comod);
        CNc = zeros(numel(K), nSNRs, nrep2, nbins); CNd = CNc;
        cohc = zeros(1, numel(K)); ofc = cohc; SNRs = R.SNRs;
    end
    CNc(k+1, :, :, :) = R.CNoutput_comod;
    CNd(k+1, :, :, :) = R.CNoutput_codev;
    cohc(k+1) = R.cohc; ofc(k+1) = R.ofc_spl;
end
[CMR_avethresh, dprime, CMR] = cmr_from_cn(CNc, CNd, SNRs);
CMR_mean = mean(CMR_avethresh, 2);
CMR_se = std(CMR_avethresh, [], 2) / sqrt(nrep2);
[pval, tbl] = anova1(CMR_avethresh', [], 'off');
F = tbl{2, 5}; df1 = tbl{2, 3}; df2 = tbl{3, 3};
dprime_ave = squeeze(mean(dprime, 2));   % cond x {comod,codev} x SNR
dprime_se = squeeze(std(dprime, [], 2) / sqrt(nrep2));
fprintf('Fig. %d (MATLAB, authors'' pipeline)\n', fig);
for k = 1:numel(K)
    fprintf('cohc %-10.6g OFC %4.1f dB SPL | CMR %6.2f +- %5.2f dB | per repeat: %s\n', cohc(k), ofc(k), ...
        CMR_mean(k), CMR_se(k), sprintf('%6.2f ', CMR_avethresh(k, :)));
    fprintf('    d'' comod (SNR 12..-18, none): %s\n', sprintf('%5.2f ', squeeze(dprime_ave(k, 1, :))));
    fprintf('    d'' codev (SNR 12..-18, none): %s\n', sprintf('%5.2f ', squeeze(dprime_ave(k, 2, :))));
end
fprintf('One-way ANOVA across cohc: F(%d,%d) = %.2f, p = %.3g\n', df1, df2, F, pval);
save(fullfile(outdir, sprintf('fig%d_summary.mat', fig)), 'cohc', 'ofc', 'SNRs', 'CMR', 'CMR_avethresh', ...
    'CMR_mean', 'CMR_se', 'dprime', 'dprime_ave', 'dprime_se', 'F', 'df1', 'df2', 'pval');

% Figure laid out like the paper's: d' panels and a CMR bar chart.
f = figure('Visible', 'off', 'Position', [100 100 1500 650]);
try, theme(f, 'light'); catch, end
tl = tiledlayout(2, 4, 'TileSpacing', 'compact', 'Padding', 'compact');
xs = [12 6 0 -6 -12 -18 -24];
oc = [239,138,98]/255; bc = [103,169,207]/255;
for k = 1:numel(K)
    nexttile(tl, k + (k > 3));
    errorbar(xs, squeeze(dprime_ave(k, 1, :)), squeeze(dprime_se(k, 1, :)), 's-', 'Color', oc, 'LineWidth', 1.5); hold on;
    errorbar(xs, squeeze(dprime_ave(k, 2, :)), squeeze(dprime_se(k, 2, :)), '^-', 'Color', bc, 'LineWidth', 1.5);
    set(gca, 'XTick', fliplr(xs), 'XTickLabel', {'None', '-18', '-12', '-6', '0', '6', '12'}); xlim([-26 14]);
    title(sprintf('C_{OHC} = %.4g (%g dB SPL)', cohc(k), ofc(k)));
    if k == 1, legend({'Comodulated', 'Codeviant'}, 'Location', 'northwest'); end
    ylabel('d'''); xlabel('SNR (dB)');
end
nexttile(tl, 4, [2 1]);
bar(1:numel(K), CMR_mean, 'FaceColor', 0.5*[1 1 1]); hold on;
errorbar(1:numel(K), CMR_mean, CMR_se, 'k', 'LineStyle', 'none', 'LineWidth', 1.5);
set(gca, 'XTick', 1:numel(K), 'XTickLabel', arrayfun(@(c) sprintf('%.4g', c), cohc, 'UniformOutput', false));
xlabel('C_{OHC}'); ylabel('CMR (dB)');
title(sprintf('F(%d,%d) = %.1f, p = %.2g', df1, df2, F, pval));
exportgraphics(f, fullfile(figdir, sprintf('fig%d_matlab.png', fig)), 'Resolution', 150);
end
