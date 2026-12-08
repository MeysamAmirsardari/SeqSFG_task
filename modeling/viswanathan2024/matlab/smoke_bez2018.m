function smoke_bez2018()
% One IHC + synapse call with the paper's settings, timed.
p = vtc_paths();
addpath(p.bez);
S = load(p.stim);
disp(fieldnames(S)); disp(size(S.inputComod_intact_voc_currSpread));
for k = [1 4 7]
    x = squeeze(S.inputComod_intact_voc_currSpread(1, k, :))';
    fprintf('Intact comod SNR index %d: rms %.6g Pa = %.2f dB SPL, %d samples\n', ...
        k, rms(x), 20*log10(rms(x)/20e-6), numel(x));
end
x0 = squeeze(S.inputComod_intact_voc_currSpread(1, 4, :))';
tic; vihc = model_IHC_BEZ2018(x0, 3225, 30, 1e-5, 0.5, 1, 1, 2); t1 = toc;
tic; [psth, mr] = model_Synapse_BEZ2018(vihc, 3225, 30, 1e-5, 0, 0, 10, 0.6e-3, 0.6e-3); t2 = toc;
fprintf('IHC %.3f s, synapse %.3f s, numel vihc %d, numel psth %d, spikes %d, mean rate %.1f /s\n', ...
    t1, t2, numel(vihc), numel(psth), sum(psth), mean(mr));
end
