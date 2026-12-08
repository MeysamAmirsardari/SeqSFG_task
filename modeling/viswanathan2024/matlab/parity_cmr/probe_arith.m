function probe_arith(inpath, outpath)
% Floating-point probe for the Python port (vtc.cn, vtc.cmr): records what
% MATLAB returns for the colon operator, linspace, short sums, nansum,
% mean/std along rows and the elementary functions used by CNunit.m and the
% growth-curve fit of predictCMR.m, so the Python side can check that it
% builds the same numbers bit for bit (or find out by how much it does not).
%   inpath  - .mat file written by python/tests/test_cn_cmr.py (probe inputs)
%   outpath - .mat file (-v7) with the MATLAB results
p = local_paths();
addpath(p.repo22);  % cams/invcams (never cd into upstream)
S = load(inpath);
R = struct();
R.matlab_version = version;

% Grids used by predictCMR.m and CNunit.m
R.grid_a = 0.005:0.005:0.2;
R.grid_b = 0:0.02:2;
R.grid_t = -24:1:12;
R.t500 = 0:1e-3:(500*1e-3-1e-3);
R.thr = linspace(0.2, 0.8, 5);
R.cfs = invcams(linspace(cams(125), cams(8000), 30));
R.snrs = [12:-6:-18, -inf];

% Colon and linspace on arbitrary inputs
nC = size(S.colon_cases, 1);
R.colon_out = cell(nC, 1);
for k = 1:nC
    R.colon_out{k} = S.colon_cases(k, 1):S.colon_cases(k, 2):S.colon_cases(k, 3);
end
nL = size(S.lin_cases, 1);
R.lin_out = cell(nL, 1);
for k = 1:nL
    R.lin_out{k} = linspace(S.lin_cases(k, 1), S.lin_cases(k, 2), S.lin_cases(k, 3));
end

% Sums of 6-element column vectors, as in growthfit's nansum(abs(y - ypred))
nV = size(S.v6, 1);
R.sum6 = zeros(nV, 1);
R.nansum6 = zeros(nV, 1);
for k = 1:nV
    v = S.v6(k, :)';
    R.sum6(k) = sum(v);
    w = S.v6nan(k, :)';
    R.nansum6(k) = nansum(w);
end

% Row means and std over 500 bins (d' statistics), and sums of 500 elements
R.mean_rows = mean(S.M, 2);
R.std_rows = std(S.M, [], 2);
R.sum_abs500 = sum(abs(S.M(1, :)));

% Elementary functions
R.exp_out = exp(S.xexp);
R.log_out = log(S.xlog);
R.log10_out = log10(S.xlog);
R.pow10_out = 10.^S.xpow;

save(outpath, '-struct', 'R', '-v7');
fprintf('probe_arith: wrote %s\n', outpath);
end

function p = local_paths()
here = fileparts(mfilename('fullpath'));
addpath(fileparts(here));  % matlab/ (vtc_paths.m)
p = vtc_paths();
end
