function probe_lowlevel(outfile)
% Reference values for the Python ports of the MATLAB functions that the
% BEZ2018 synapse MEX file calls through mexCallMATLAB (vtc.ffgn and
% vtc.matlab_resample). Saved to OUTFILE (MAT v7) for
% python/tests/test_bez2018.py and for checking bit-for-bit agreement.
%
%   probe_lowlevel('/path/lowlevel.mat')
%
% Run in a fresh MATLAB: this function switches randn and rand to their
% legacy generators (randn('seed',...), as ffGn_2018.m does).
here = fileparts(mfilename('fullpath'));
addpath(fileparts(here));              % vtc_paths
p = vtc_paths();
addpath(p.bez);
R = struct();
R.matlab_version = version;

% 1) Legacy randn('seed',s): the MATLAB 4 ('v4') normal generator that
%    ffGn_2018.m uses for the fixed fGn (noiseType 0).
randn('seed', 37); R.randn_v4_37 = randn(1, 4096);
randn('seed', 37); a = randn(1, 3); b = randn(1, 5); R.randn_v4_37_split = [a b];
randn('seed', 37); a = randn(1, 512); b = randn(1, 512); R.randn_v4_37_two = [a b];
randn('seed', 1); R.randn_v4_1 = randn(1, 64);
randn('seed', 0); R.randn_v4_0 = randn(1, 64);
randn('seed', 123456789); R.randn_v4_123456789 = randn(1, 64);
rand('seed', 37); R.rand_v4_37 = rand(1, 64);

% 2) Pieces of resample's default anti-aliasing filter (N = 10, beta = 5),
%    for the two shapes the model uses.
pq = [1 10; 1000 1];
for k = 1:2
    P = pq(k, 1); Q = pq(k, 2); tag = sprintf('p%dq%d', P, Q);
    pqmax = max(P, Q); fc = 1/2/pqmax; L = 2*10*pqmax + 1;
    f = firls(L-1, [0 2*fc 2*fc 1], [1 1 0 0]);
    w = kaiser(L, 5);
    h1 = f'.*w;
    s = sum(h1);
    h = P*h1/s;
    [~, bres] = resample(ones(1, 500), P, Q);
    kk = (1:(L-1)/2)';
    xs = 2*kk*fc;
    R.(['firls_' tag]) = f;
    R.(['kaiser_' tag]) = w;
    R.(['h1_' tag]) = h1;
    R.(['sumh1_' tag]) = s;
    R.(['h_' tag]) = h;
    R.(['bres_' tag]) = bres;
    R.(['sincarg_' tag]) = xs;
    R.(['sinc_' tag]) = sinc(xs);
    R.(['sinpix_' tag]) = sin(pi*xs);
    nw = L; xind = (nw-1)^2; n = fix((nw+1)/2); xi = 4*((0:n-1)).^2;
    R.(['besarg_' tag]) = 5*sqrt(1-xi/xind);
    R.(['bes_' tag]) = besseli(0, 5*sqrt(1-xi/xind));
end
R.besseli05 = besseli(0, 5);
R.which_sinc = which('sinc');
R.which_resample = which('resample');

% 3) resample on the call shapes of the model (row vectors; exactly
%    representable test signals so that Python can rebuild them).
nd = 1506975;                          % powerLawIn length at CF 3225.5 Hz
xd = mod((1:nd)*7919, 10007)/10007 + 30;
R.down_x_n = nd;
R.down_y = resample(xd, 1, 10);
nu = 152;                              % ffGn_2018 pre-resample length
xu = mod((1:nu)*7919, 10007)/10007 - 0.5;
R.up_x_n = nu;
R.up_y = resample(xu, 1000, 1);
% upfirdn on its own, with a short known filter, to pin the summation order
hx = mod((1:37)*131, 101)/101 - 0.5;
xx = mod((1:300)*7919, 10007)/10007 - 0.5;
R.ufd_h = hx; R.ufd_x = xx;
R.ufd_y_1_1 = upfirdn(xx, hx, 1, 1);
R.ufd_y_1_10 = upfirdn(xx, hx, 1, 10);
R.ufd_y_7_1 = upfirdn(xx, hx, 7, 1);
R.ufd_y_3_2 = upfirdn(xx, hx, 3, 2);

% 4) ffGn_2018 with the arguments the synapse passes (noiseType 0, fixed
%    fGn) and the pieces of its computation.
cfs = [818 3225.5 6395 125 8000];
for k = 1:numel(cfs)
    cf = cfs(k);
    delaypoint = floor(7500/(cf/1e3));
    nop = ceil((1500000 + 2*delaypoint)*1e-5*10e3);
    tag = sprintf('cf%d', k);
    R.(['ffgn_nop_' tag]) = nop;
    for spont = [10 0.1 50]
        stag = sprintf('%s_sp%g', tag, spont); stag = strrep(stag, '.', 'p');
        R.(['ffgn_' stag]) = ffGn_2018(nop, 1/10e3, 0.9, 0, spont);
    end
    [y_pre, Zmag, rr] = ffgn_pre(nop, 1/10e3, 0.9);
    R.(['ffgn_pre_' tag]) = y_pre;
    R.(['ffgn_zmag_' tag]) = Zmag;
    R.(['ffgn_randn_' tag]) = rr;
    R.(['ffgn_upsampled_' tag]) = resample(y_pre, 1000, 1);
end
save(outfile, '-struct', 'R', '-v7');
fprintf('saved %s\n', outfile);
end

function [y, Zmag, rr] = ffgn_pre(N, tdres, H)
% The fixed-fGn part of ffGn_2018.m (noiseType 0, 0 < H < 1, H ~= 0.5),
% line for line, stopping before its resample(y,resamp,1).
resamp = ceil(1e-1/tdres);
N = ceil(N/resamp)+1;
if (N<10)
    N = 10;
end
Nfft = 2^ceil(log2(2*(N-1)));
NfftHalf = round(Nfft/2);
k = [0:NfftHalf, (NfftHalf-1):-1:1];
Zmag = 0.5 .* ( (k+1).^(2.*H) - 2.*k.^(2.*H) + (abs(k-1)).^(2.*H) );
Zmag = real(fft(Zmag));
Zmag = sqrt(Zmag);
randn('seed',37)
r1 = randn(1,Nfft); r2 = randn(1,Nfft);
rr = [r1; r2];
Z = Zmag.*(r1 + 1i.*r2);
y = real(ifft(Z)) .* sqrt(Nfft);
y((N+1):end) = [];
end
