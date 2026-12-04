function files = export_process_for_python(P, tag, outdir)

if nargin < 3 || isempty(outdir), outdir = fullfile(pwd,'estimated_models'); end
if ~exist(outdir,'dir'), mkdir(outdir); end

discmodel1 = struct();
discmodel1.logyPgrid = P.logyPgrid(:);
discmodel1.yPtrans   = P.yPtrans;
discmodel1.yPdist    = P.yPdist(:);
discmodel1.logyTgrid = P.logyTgrid(:);
discmodel1.yTdist    = P.yTdist(:);
discmodel1.logyTgrid_atoms = P.logyTgrid_atoms(:);
discmodel1.yTdist_atoms    = P.yTdist_atoms(:);
discmodel1.sd_noise        = P.sd_noise;
discmodel1.y         = P.y(:);
discmodel1.Pi        = P.Pi;
discmodel1.pidist    = P.pidist(:);
discmodel1.par       = P.par;
discmodel1.opt       = P.opt;
discmodel1.diag      = P.diag;

matfile_ = fullfile(outdir, [tag '.mat']);
save(matfile_, 'discmodel1', '-v7');

csv_y  = fullfile(outdir, [tag '_y.csv']);
csv_Pi = fullfile(outdir, [tag '_Pi.csv']);
csv_pi = fullfile(outdir, [tag '_pi.csv']);
csv_md = fullfile(outdir, [tag '_meta.csv']);
csv_ok = true;
try
    writematrix(P.y(:),      csv_y);
    writematrix(P.Pi,        csv_Pi);
    writematrix(P.pidist(:), csv_pi);
catch ME
    csv_ok = false;
    warning('export_process_for_python:csv', ...
            'CSV export failed (%s); the .mat was written and is sufficient.', ...
            ME.message);
end

d = P.diag;
meta = { 'n_states',        d.n_states;
         'ngpP',            numel(P.logyPgrid);
         'nT',              d.nT;
         'sd_noise',        P.opt.sd_noise;
         'ngpXi',           P.opt.ngpXi;
         'mixing',          P.opt.mixing;
         'rho',             P.par.rho;
         's2_eta',          P.par.s2_eta;
         'lam_eta',         P.par.lam_eta;
         's2_eps',          P.par.s2_eps;
         's2_eps_adjusted', d.s2_eps_adj;
         'lam_eps',         P.par.lam_eps;
         'sd_log_z',        d.sd_log_z;
         'sd_log_z_target', d.sd_log_z_target;
         'autocorr_1q',     d.autocorr_1q;
         'autocorr_target', d.autocorr_target;
         'var_logyT',       d.var_logyT;
         'var_logyT_target',d.var_logyT_target;
         'E_expP',          d.E_expP;
         'E_expT',          d.E_expT;
         'E_y',             d.E_y;
         'sd_log_y',        d.sd_log_y };
try
    T = cell2table(meta, 'VariableNames', {'quantity','value'});
    writetable(T, csv_md);
catch
    csv_ok = false;
end

files = struct('mat', matfile_, 'y', csv_y, 'Pi', csv_Pi, 'pi', csv_pi, 'meta', csv_md);

fprintf('  exported %d-state process to\n', d.n_states);
fprintf('    %s\n', matfile_);
fprintf('    %s  (+ _Pi, _pi, _meta)\n', csv_y);
end
