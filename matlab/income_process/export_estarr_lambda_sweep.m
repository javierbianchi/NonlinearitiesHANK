clear; clc;
here = fileparts(mfilename('fullpath'));
workspaceRoot = fileparts(fileparts(here));
addpath(here);
outDir = fullfile(workspaceRoot, 'income_processes', 'lambda_sweep_estarr');
if ~exist(outDir, 'dir'), mkdir(outDir); end

LAM_ETA0 = 0.237; LAM_EPS0 = 0.073;
lamEps = [0.01 0.025 0.03 0.04 0.05 0.06 0.073 0.10 0.15 0.20 0.25 0.35 0.50];
lamEta = [0.01 0.025 0.05 0.10 0.15 0.237 0.30 0.40 0.50];
cells = [LAM_ETA0 * ones(numel(lamEps), 1), lamEps(:); lamEta(:), LAM_EPS0 * ones(numel(lamEta), 1)];
cells = unique(round(cells, 6), 'rows', 'stable');

opt = struct('ngpP',11,'ngpT',5,'sd_noise',0.0,'ngpXi',1, ...
             'mixing','decay','arrival','tauchen','n_eta',5, ...
             'lambda_scale_role','grid','transitory','eqa1','n_eps_gh',5);
fprintf('%-24s %8s %8s %10s %12s %12s\n', 'tag', 'lam_eta', 'lam_eps', 'states', 'sd_log_z', 'var_log_yT');
for k = 1:size(cells, 1)
    le = cells(k, 1); lp = cells(k, 2);
    par = struct('rho',0.987,'s2_eta',0.0516*(LAM_ETA0/le),'lam_eta',le, ...
                 's2_eps',1.6243*(LAM_EPS0/lp),'lam_eps',lp,'lambdascale',1.0);
    P = build_discrete_process(par, opt);
    [uT,~,ig] = unique(round(P.logyTgrid(:),12));
    if numel(uT) < numel(P.logyTgrid)
        wT = accumarray(ig,P.yTdist(:));
        P.logyTgrid = uT; P.yTdist = wT; n = numel(uT);
        P.y = kron(exp(P.logyPgrid(:)), exp(P.logyTgrid(:)));
        P.Pi = kron(P.yPtrans, ones(n,1)*P.yTdist(:)');
        P.pidist = kron(P.yPdist(:), P.yTdist(:));
        P.diag.n_states = numel(P.y); P.diag.nT = n; P.opt.ngpT = n;
    end
    tag = sprintf('income_estarr_h%03d_e%03d_noise0', round(1000*le), round(1000*lp));
    export_process_for_python(P, tag, outDir);
    fprintf('%-24s %8.3f %8.3f %10d %12.6f %12.8f\n', tag, le, lp, numel(P.y), P.diag.sd_log_z, P.diag.var_logyT);
end
