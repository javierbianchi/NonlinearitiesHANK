function P = build_discrete_process(par, opt)

if ~isfield(par,'lambdascale'), par.lambdascale = 1.0;  end
if ~isfield(opt,'ngpP'),        opt.ngpP     = 11;      end
if ~isfield(opt,'ngpT'),        opt.ngpT     = 5;       end
if ~isfield(opt,'sd_noise'),    opt.sd_noise = 0.0;     end
if ~isfield(opt,'ngpXi'),       opt.ngpXi    = 5;       end
if ~isfield(opt,'mixing'),      opt.mixing   = 'decay'; end
if ~isfield(opt,'n_eta'),       opt.n_eta    = 5;       end
if ~isfield(opt,'arrival'),     opt.arrival  = 'gh';    end
if opt.sd_noise <= 0,           opt.ngpXi    = 1;       end
if mod(opt.ngpT,2) == 0
    error('build_discrete_process:ngpT', 'opt.ngpT must be odd (centre atom).');
end
if abs(par.rho) >= 1
    error('build_discrete_process:rho', 'Need |rho| < 1 for stationarity.');
end

if ~isfield(opt,'lambda_scale_role') || isempty(opt.lambda_scale_role)
    opt.lambda_scale_role = 'grid';
end
switch lower(opt.lambda_scale_role)
    case 'grid'
        lam_grid = par.lambdascale .* par.lam_eta;
        lam_mix  = par.lam_eta;
    case 'mixing'
        lam_grid = par.lam_eta;
        lam_mix  = par.lambdascale .* par.lam_eta;
    otherwise
        error('build_discrete_process:lambdaScaleRole', ...
              'opt.lambda_scale_role must be ''grid'' or ''mixing''.');
end
sd_grid = sqrt(lam_grid .* par.s2_eta ./ (1 - par.rho.^2));
sd_true = sqrt(lam_mix  .* par.s2_eta ./ (1 - par.rho.^2));
sd_stat = sd_grid;

[xh, wh] = gh_std(max(opt.n_eta,3));

if any(strcmpi(opt.arrival, {'rouwenhorst','tauchen_hussey','th', ...
                             'tauchen_hussey_floden','th_floden'}))
    w_z = NaN;
elseif isfield(par,'ywidthP') && ~isempty(par.ywidthP)
    w_z = par.ywidthP;
else
    lo = 1.2; hi = 4.5;
    for it = 1:60
        mid = 0.5*(lo+hi);
        [~,~,~,sdm] = persistent_block(mid, par, opt, sd_grid, sd_true, xh, wh, lam_mix);
        if sdm < sd_true, lo = mid; else, hi = mid; end
    end
    w_z = 0.5*(lo+hi);
end
[logyPgrid, yPtrans, yPdist, sd_z] = ...
    persistent_block(w_z, par, opt, sd_grid, sd_true, xh, wh, lam_mix);

s2_eps_adj = par.s2_eps - (opt.sd_noise.^2)./par.lam_eps;
if s2_eps_adj <= 0
    error('build_discrete_process:noise', ...
        ['sd_noise = %g exhausts the transitory variance ' ...
         '(need sd_noise^2 < lam_eps*s2_eps = %g).'], ...
        opt.sd_noise, par.lam_eps.*par.s2_eps);
end

mu2 = par.lam_eps .* s2_eps_adj;
mu4 = 3 .* par.lam_eps .* (s2_eps_adj.^2);
if ~isfield(opt,'transitory') || isempty(opt.transitory)
    opt.transitory = 'kvsolve';
end
switch lower(opt.transitory)
    case 'kvsolve'
        o = optimoptions(@lsqnonlin,'Display','Off');
        lp = lsqnonlin(@(v) tran_resid(v, opt.ngpT, mu2, mu4), [2 0.1], [], [], o);
        [~, eT, qT] = tran_resid(lp, opt.ngpT, mu2, mu4);
    case 'eqa1'
        if ~isfield(opt,'n_eps_gh') || isempty(opt.n_eps_gh), opt.n_eps_gh = 15; end
        [xg, wg] = gh_std(opt.n_eps_gh);
        eT = [0; sqrt(s2_eps_adj).*xg(:)];
        qT = [1-par.lam_eps; par.lam_eps.*wg(:)];
    otherwise
        error('build_discrete_process:transitory', ...
              'opt.transitory must be kvsolve | eqA1');
end
qT = qT ./ sum(qT);

eT_atoms = eT(:);  qT_atoms = qT(:);
if opt.sd_noise > 0
    [xg, wg] = gh_std(opt.ngpXi);
    xi = -0.5.*opt.sd_noise.^2 + opt.sd_noise.*xg;
    logyTgrid = reshape(eT(:) + xi(:)', [], 1);
    yTdist    = reshape(qT(:) * wg(:)', [], 1);
else
    logyTgrid = eT(:);
    yTdist    = qT(:);
end
yTdist = yTdist ./ sum(yTdist);

logyPgrid = logyPgrid(:) - log(yPdist(:)' * exp(logyPgrid(:)));
logyTgrid = logyTgrid(:) - log(yTdist(:)' * exp(logyTgrid(:)));

nT = numel(yTdist);
Pi_T   = repmat(yTdist(:)', nT, 1);
Pi     = kron(yPtrans, Pi_T);
pidist = kron(yPdist(:), yTdist(:));
y      = kron(exp(logyPgrid), exp(logyTgrid));
y      = y ./ (pidist' * y);

P = struct();
P.logyPgrid = logyPgrid;  P.yPtrans = yPtrans;  P.yPdist = yPdist(:);
P.logyTgrid = logyTgrid;  P.yTdist  = yTdist(:);
P.logyTgrid_atoms = eT_atoms;  P.yTdist_atoms = qT_atoms;  P.sd_noise = opt.sd_noise;
P.y = y;  P.Pi = Pi;  P.pidist = pidist;
P.par = par;  P.opt = opt;

m = yPdist(:)' * logyPgrid;
d = struct();
d.sd_log_z        = sd_z;
d.sd_log_z_target = sd_true;
d.sd_log_z_grid   = sd_grid;
d.lam_mix         = lam_mix;
d.lam_grid        = lam_grid;
d.lambda_scale_role = opt.lambda_scale_role;
d.autocorr_1q     = (yPdist(:)' * ((logyPgrid-m).*(yPtrans*(logyPgrid-m)))) / sd_z^2;
d.autocorr_target = par.rho;
d.w_z             = w_z;
d.half_width      = w_z .* sd_stat;
d.s2_eps_adj      = s2_eps_adj;
d.var_logyT       = yTdist(:)' * (logyTgrid - yTdist(:)'*logyTgrid).^2;
d.var_logyT_target= par.lam_eps .* par.s2_eps;
d.E_expP          = yPdist(:)' * exp(logyPgrid);
d.E_expT          = yTdist(:)' * exp(logyTgrid);
d.E_y             = pidist' * y;
ly                = log(y);
d.sd_log_y        = sqrt(pidist' * (ly - pidist'*ly).^2);
d.n_states        = numel(y);
d.nT              = nT;
P.diag = d;
end

function [logyPgrid, yPtrans, yPdist, sd_z] = ...
            persistent_block(w, par, opt, sd_grid, sd_true, xh, wh, lam_mix)
n = opt.ngpP;
sd_stat = sd_grid;

if strcmpi(opt.arrival,'rouwenhorst')
    [logyPgrid, yPtrans] = rouwenhorst_ar1(n, par.rho, sd_true*sqrt(1-par.rho.^2));
    yPtrans = yPtrans ./ sum(yPtrans,2);
    yPdist  = ergodic(yPtrans);
    m       = yPdist(:)' * logyPgrid;
    sd_z    = sqrt(yPdist(:)' * (logyPgrid - m).^2);
    return
end

if any(strcmpi(opt.arrival, {'tauchen_hussey','th', ...
                             'tauchen_hussey_floden','th_floden'}))
    sd_eta = sqrt(par.s2_eta);
    if any(strcmpi(opt.arrival, {'tauchen_hussey_floden','th_floden'}))
        om    = 0.5 + par.rho/4;
        sd_w  = om*sd_eta + (1-om)*sd_true;
    else
        sd_w  = sd_eta;
    end
    [xq, wq]  = gh_std(n);
    logyPgrid = sd_w .* xq(:);
    P = zeros(n);
    for i = 1:n
        num    = normpdf_(logyPgrid, par.rho*logyPgrid(i), sd_eta);
        den    = normpdf_(logyPgrid, 0.0,                  sd_w);
        P(i,:) = (wq(:) .* num(:) ./ max(den(:), realmin))';
    end
    P = P ./ sum(P,2);
    switch lower(opt.mixing)
        case 'decay',    D = lottery(logyPgrid, par.rho.*logyPgrid);
        case 'identity', D = eye(n);
    end
    yPtrans = lam_mix.*P + (1-lam_mix).*D;
    yPtrans = yPtrans ./ sum(yPtrans,2);
    yPdist  = ergodic(yPtrans);
    m       = yPdist(:)' * logyPgrid;
    sd_z    = sqrt(yPdist(:)' * (logyPgrid - m).^2);
    return
end

logyPgrid = linspace(-w*sd_stat, w*sd_stat, n)';

switch lower(opt.arrival)
    case 'gh'
        P = zeros(n);
        for k = 1:numel(wh)
            P = P + wh(k) .* lottery(logyPgrid, ...
                        par.rho.*logyPgrid + sqrt(par.s2_eta).*xh(k));
        end
    case 'tauchen'
        P = zeros(n);
        for i = 1:n
            P(i,:) = discrete_normal_alt(logyPgrid, par.rho.*logyPgrid(i), ...
                                         sqrt(par.s2_eta));
        end
    case {'tauchen_hussey','th'}
        error('build_discrete_process:internal', ...
              'tauchen_hussey is handled before this switch');
    otherwise
        error('build_discrete_process:arrival', ...
              ['opt.arrival must be gh | tauchen | rouwenhorst | ' ...
               'tauchen_hussey | tauchen_hussey_floden']);
end

switch lower(opt.mixing)
    case 'decay',    D = lottery(logyPgrid, par.rho.*logyPgrid);
    case 'identity', D = eye(n);
    otherwise, error('build_discrete_process:mixing','mixing must be decay|identity');
end

yPtrans = lam_mix.*P + (1-lam_mix).*D;
yPtrans = yPtrans ./ sum(yPtrans,2);
yPdist  = ergodic(yPtrans);
m       = yPdist(:)' * logyPgrid;
sd_z    = sqrt(yPdist(:)' * (logyPgrid - m).^2);
end

function L = lottery(grid, targets)
n = numel(grid);
t = min(max(targets(:), grid(1)), grid(end));
j = min(max(sum(bsxfun(@le, grid(:)', t), 2), 1), n-1);
w = (t - grid(j)) ./ (grid(j+1) - grid(j));
rows = (1:numel(t))';
L = accumarray([rows j], 1-w, [numel(t) n]) + accumarray([rows j+1], w, [numel(t) n]);
end

function [grid, Pi] = rouwenhorst_ar1(n, rho, sigma_eps)
p = (1+rho)/2;
Pi = [p 1-p; 1-p p];
for k = 3:n
    z = zeros(k);
    z(1:end-1,1:end-1) = z(1:end-1,1:end-1) + p*Pi;
    z(1:end-1,2:end)   = z(1:end-1,2:end)   + (1-p)*Pi;
    z(2:end,1:end-1)   = z(2:end,1:end-1)   + (1-p)*Pi;
    z(2:end,2:end)     = z(2:end,2:end)     + p*Pi;
    z(2:end-1,:)       = z(2:end-1,:)/2;
    Pi = z;
end
psi  = sigma_eps/sqrt(1-rho^2)*sqrt(n-1);
grid = linspace(-psi, psi, n)';
end

function y = normpdf_(x, mu, sd)
y = exp(-0.5.*((x-mu)./sd).^2) ./ (sd.*sqrt(2*pi));
end

function p = ergodic(Pi)
n = size(Pi,1);
p = [Pi' - eye(n); ones(1,n)] \ [zeros(n,1); 1];
p = max(p,0);  p = p./sum(p);
end

function [x,w] = gh_std(n)
if n <= 1, x = 0; w = 1; return; end
k = (1:n-1)';
[V,D] = eig(diag(sqrt(k),1) + diag(sqrt(k),-1));
[x,ix] = sort(diag(D));
w = V(1,ix)'.^2;  x = x(:);  w = w(:)./sum(w);
end

function [f, lx, lp] = tran_resid(v, n, mu2, mu4)
lwidth = v(1); llam = v(2);
lx = linspace(-lwidth*sqrt(mu2), lwidth*sqrt(mu2), n)';
lp = discrete_normal_alt(lx, 0, sqrt(mu2));  lp = lp(:);
m0 = zeros(n,1);  m0((n+1)/2) = 1;
lp = (1-llam).*lp + llam.*m0;
f  = [sqrt(lp'*lx.^2) - sqrt(mu2); (lp'*lx.^4).^0.25 - mu4.^0.25];
end
