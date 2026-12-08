function [CMR_avethresh, dprime, CMR] = cmr_from_cn(CNoutput_comod, CNoutput_codev, SNRs)
% d' and CMR from CN-unit outputs, copied line for line from the
% "Derive CMR predictions" section of the authors' predictCMR.m.
%   CNoutput_*: nCond x nSNRs x nrep2 x nbins (one row per condition)
% Kept as in the original, including two quirks:
%   * "if (dprime(:) < dprime_thresh)" tests ALL entries of the whole,
%     partly NaN-filled dprime array, so in practice it never fires;
%   * growthinv returns 94 dB when the criterion is above the fitted
%     plateau, and negative CMRs are set to 0 before averaging.
nVocodingConds = size(CNoutput_comod, 1);
nSNRs = numel(SNRs);
nrep2 = size(CNoutput_comod, 3);
null_ind = nSNRs;
cond = {'comod', 'codev'};
nconds = numel(cond);
varyDprimeThresh = linspace(0.2, 0.8, 5);
CMR = nan(numel(varyDprimeThresh), nVocodingConds, nrep2);
dprime = nan(nVocodingConds, nrep2, nconds, nSNRs);
for whichVocCond = 1:nVocodingConds
    for whichrep = 1:nrep2
        m = zeros(nconds, nSNRs);
        m0 = zeros(nconds, nSNRs);
        s0 = zeros(nconds, nSNRs);
        for c = 1:nconds
            if c == 1, src = CNoutput_comod; else, src = CNoutput_codev; end
            temp0 = squeeze(src(whichVocCond, :, whichrep, :));
            m(c, :) = mean(temp0, 2);
            m0(c, :) = mean(temp0(null_ind, :), 2);
            s0(c, :) = std(temp0(null_ind, :), [], 2);
        end
        dprime(whichVocCond, whichrep, :, :) = max((m - m0) ./ s0, 0);
        x = SNRs((end-1):-1:1)';
        a = 0.005:0.005:0.2;
        b = 0:0.02:2;
        c = 0;
        tt = -24:1:12;
        y = squeeze(dprime(whichVocCond, whichrep, 1, (end-1):-1:1));
        [~, params1] = growthfit(x, y, a, b, c, tt);
        y = squeeze(dprime(whichVocCond, whichrep, 2, (end-1):-1:1));
        [~, params2] = growthfit(x, y, a, b, c, tt);
        for kdprimethresh = 1:numel(varyDprimeThresh)
            dprime_thresh = varyDprimeThresh(kdprimethresh);
            thresh_comod = growthinv(dprime_thresh, params1);
            thresh_codev = growthinv(dprime_thresh, params2);
            CMR(kdprimethresh, whichVocCond, whichrep) = thresh_codev - thresh_comod;
            if (dprime(:) < dprime_thresh)
                CMR(kdprimethresh, whichVocCond, whichrep) = 0;
            end
        end
    end
end
CMR(CMR < 0) = 0;
CMR_avethresh = reshape(mean(CMR, 1), nVocodingConds, nrep2);
end

function y = growth(x, params)
a = params(1); b = params(2); c = params(3); t = params(4);
y = b./(1 + exp(-1*a*(x - t))) + c;
end

function y = growthinv(x, params)
a = params(1); b = params(2); c = params(3); t = params(4);
y = t - (1/a)*log(b./(x-c) - 1);
y(x > b) = 94;
y(y > 88) = 94;
end

function [val, fitted] = growthfit(x, y, a, b, c, t)
na = numel(a); nb = numel(b); nc = numel(c); nt = numel(t);
err = inf*ones(na, nb, nc, nt);
for ka = 1:na
    for kb = 1:nb
        for kc = 1:nc
            for kt = 1:nt
                params = [a(ka), b(kb), c(kc), t(kt)];
                ypred = growth(x, params);
                err(ka, kb, kc, kt) = nansum(abs(y - ypred));
            end
        end
    end
end
[val, ind] = min(err(:));
[oa, ob, oc, ot] = ind2sub([na, nb, nc, nt], ind);
fitted = [a(oa), b(ob), c(oc), t(ot)];
end
