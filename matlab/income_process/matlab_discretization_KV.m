function files = matlab_discretization_KV(outdir)

here = fileparts(mfilename('fullpath'));
workspaceRoot = fileparts(fileparts(here));
builderDir = here;
if nargin < 1 || isempty(outdir)
    outdir = fullfile(workspaceRoot, 'income_processes');
end
if isstring(outdir)
    assert(isscalar(outdir), 'matlab_discretization_KV:OutputDirectory', ...
        'The output directory must be a scalar path.');
    outdir = char(outdir);
end
assert(ischar(outdir) && isrow(outdir), 'matlab_discretization_KV:OutputDirectory', ...
    'The output directory must be a character vector or scalar string.');
assert(isfile(fullfile(builderDir, 'build_discrete_process.m')), ...
    'matlab_discretization_KV:BuilderMissing', ...
    'Expected the unchanged builder under %s. Install this function in matlab/income_process.', builderDir);
originalPath = path;
pathCleanup = onCleanup(@() path(originalPath));
addpath(builderDir, '-begin');

par = struct('rho',0.987,'s2_eta',0.0516,'lam_eta',0.237, ...
             's2_eps',1.6243,'lam_eps',0.073,'lambdascale',1.0);
opt = struct('ngpP',11,'ngpT',5,'sd_noise',0.0,'ngpXi',1, ...
             'mixing','decay','arrival','tauchen','n_eta',5, ...
             'lambda_scale_role','grid','transitory','eqa1', ...
             'n_eps_gh',5);
P = build_discrete_process(par, opt);

[uT,~,ig] = unique(round(P.logyTgrid(:),12));
if numel(uT) < numel(P.logyTgrid)
    wT = accumarray(ig,P.yTdist(:));
    P.logyTgrid = uT;
    P.yTdist = wT;
    k = numel(uT);
    P.y = kron(exp(P.logyPgrid(:)), exp(P.logyTgrid(:)));
    P.Pi = kron(P.yPtrans, ones(k,1)*P.yTdist(:)');
    P.pidist = kron(P.yPdist(:), P.yTdist(:));
    P.diag.n_states = numel(P.y);
    P.diag.nT = k;
    P.opt.ngpT = k;
end

tag = 'income_a2r3_estarr_tauchen_noise0';
files = export_process_for_python(P, tag, outdir);
fprintf(['Controlled estimated-arrival process: states=%d, nT=%d, ' ...
         'sd(log z)=%.10f, Var(log y_T)=%.10f, autocorr=%.10f, E[y]=%.10f\n'], ...
        numel(P.y), numel(P.logyTgrid), P.diag.sd_log_z, ...
        P.diag.var_logyT, P.diag.autocorr_1q, P.diag.E_y);
end
