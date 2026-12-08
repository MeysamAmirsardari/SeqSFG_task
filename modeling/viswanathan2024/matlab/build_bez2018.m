function build_bez2018()
% Compile the BEZ2018 auditory-nerve model MEX files (same as the model's
% own mexANmodel.m, without -v).
p = vtc_paths();
old = cd(p.bez); c = onCleanup(@() cd(old));
cc = mex.getCompilerConfigurations('C', 'Selected');
fprintf('C compiler: %s\n', cc.Name);
mex('model_IHC_BEZ2018.c', 'complex.c');
mex('model_Synapse_BEZ2018.c', 'complex.c');
end
