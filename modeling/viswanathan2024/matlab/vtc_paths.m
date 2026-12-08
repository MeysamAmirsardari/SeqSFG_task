function p = vtc_paths()
% Paths used by the replication scripts. Third-party code lives in
% ../upstream (git-ignored): the two Viswanathan repos and the BEZ2018
% auditory-nerve model from Ian Bruce's site.
here = fileparts(mfilename('fullpath'));
root = fileparts(here);
p.root    = root;
p.up      = fullfile(root, 'upstream');
p.repo24  = fullfile(p.up, 'Viswanathan2024_SpectralResolutionAndTemporalCoherence');
p.repo22  = fullfile(p.up, 'modeling-consonant-confusions');
p.bez     = fullfile(p.up, 'BEZ2018model');
p.results = fullfile(root, 'results');
p.stim    = fullfile(p.repo24, 'CMRtestStimuli.mat');
end
