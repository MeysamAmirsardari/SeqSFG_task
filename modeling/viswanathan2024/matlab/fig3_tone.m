function x = fig3_tone(f, L, P)
% Tone of frequency f (Hz) and level L (dB SPL, rms of the steady part
% re 20 uPa) lasting P.T s at P.fs, with P.ramp-s raised-cosine (cos^2)
% on and off ramps; a row vector in pascals, as model_IHC_BEZ2018 wants.
% L = -Inf gives silence (the no-tone reference).
n = round(P.T * P.fs);
t = (0:n-1) / P.fs;
x = sqrt(2) * 20e-6 * 10^(L/20) * sin(2*pi*f*t);
nr = round(P.ramp * P.fs);
w = sin(pi/2 * (0:nr-1) / nr).^2;    % rises from 0 to just below 1
x(1:nr) = x(1:nr) .* w;
x(end-nr+1:end) = x(end-nr+1:end) .* fliplr(w);
end
