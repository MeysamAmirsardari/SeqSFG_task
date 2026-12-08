function probe_rand(outfile)
% MATLAB's global random stream in a fresh session, for vtc.mlrand.
%
%   probe_rand('/path/out.mat')
%
% Run in a FRESH session (matlab -batch "probe_rand(...)"): rand has not been
% used yet, so the global stream is mt19937ar with MATLAB seed 0, which is
% init_genrand(5489). Saves consecutive rand draws of several lengths and
% shapes, with legacy randn('seed',37) calls in between (ffGn_2018 does that on
% every synapse call), so Python can check that numpy's legacy MT19937
% (RandomState(5489).random_sample, genrand_res53) gives the same doubles and
% that the legacy normal generator leaves the global stream alone.
R = struct();
R.version = version;
s = RandStream.getGlobalStream;
R.type = s.Type;
R.seed = s.Seed;
R.ncomp = maxNumCompThreads;
R.a1 = rand(1, 7);
R.a2 = rand([1 1000003]);          % the form the synapse MEX uses: one size vector
R.a3 = rand(1, 1);
randn('seed', 37); %#ok<RAND>      % legacy v4 normal generator, as in ffGn_2018
R.n1 = randn(1, 1000);
R.a4 = rand([1 300001]);
randn('seed', 37); %#ok<RAND>
R.n2 = randn(1, 5);
R.a5 = rand(1, 2^21 + 5);
R.a6 = rand(3, 4);                 % matrix: filled in column-major order
R.a7 = rand(1, 0);                 % empty: must not consume anything
R.a8 = rand([1 17]);
s = RandStream.getGlobalStream;
R.type_after = s.Type;
save(outfile, '-struct', 'R', '-v7');
fprintf('saved %s (%d draws)\n', outfile, numel(R.a1) + numel(R.a2) + numel(R.a3) + ...
    numel(R.a4) + numel(R.a5) + numel(R.a6) + numel(R.a7) + numel(R.a8));
end
