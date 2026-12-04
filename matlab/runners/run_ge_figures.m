function run_ge_figures(outDir)

runnerDir = fileparts(mfilename('fullpath'));
codeRoot  = fileparts(fileparts(runnerDir));
workRoot  = codeRoot;
if ~isempty(getenv('SMALL_IS_SMALL_WORK')), workRoot = getenv('SMALL_IS_SMALL_WORK'); end
addpath(genpath(fullfile(codeRoot, 'matlab', 'final-figures-hank')));
addpath(runnerDir);
root = fullfile(workRoot, 'results', 'paper_matlab_root');
if nargin < 1 || isempty(outDir)
    outDir = fullfile(workRoot, 'plots', 'paper_ge');
end
if ~isfolder(outDir), mkdir(outDir); end

previous = {getenv('SMALL_IS_SMALL_ARTIFACT_ROOT'), getenv('SMALL_IS_SMALL_INCOME_PROCESS'), getenv('SMALL_IS_SMALL_FIGURE_DIR')};
restore = onCleanup(@() cellfun(@setenv, {'SMALL_IS_SMALL_ARTIFACT_ROOT', 'SMALL_IS_SMALL_INCOME_PROCESS', ...
    'SMALL_IS_SMALL_FIGURE_DIR'}, previous));
setenv('SMALL_IS_SMALL_ARTIFACT_ROOT', root);
setenv('SMALL_IS_SMALL_INCOME_PROCESS', 'a2r3_estarr_tauchen');
setenv('SMALL_IS_SMALL_FIGURE_DIR', outDir);

FigureCommon.setCloseBehavior(false);
ctx = FigureCommon.makeContext();
ctx.resultsDir    = root;
ctx.peMainDir     = fullfile(root, 'PE', 'outputs_pe_main');
ctx.peScenarioDir = fullfile(root, 'PE', 'outputs_pe_scenarios');
ctx.geScenarioDir = fullfile(root, 'GE', 'outputs_ge_scenarios');
ctx.shockXLim     = [0 10];
ctx.shockXTicks   = [0 1 2 5 10];
ctx.markerTargets = [5 10];
ctx.robustnessLegend = FigureCommon.robustnessLegendConfig();
geCtx = ctx; geCtx.figOutDir = outDir;
[geDfs, geLabels] = FigureCommon.loadGeScenarioData(ctx);
targetingRoot = fullfile(root, 'targeting_share_comparison');

jobs = {
  'ge_baseline_panel_impact_c0',  @() fig_ge_baseline_impact_c0(geCtx, 'double')
  'ge_flex_real_rate_*',          @() fig_ge_flex_real_rate_both(geCtx, 'standalone')
  'lnl_ratio_shock_current_impact_ratio_body', @() fig_ge_scenarios_body(geCtx, 'panel', geDfs, geLabels)
  'lnl_ratio_shock_current_legend', @() fig_ge_scenarios_legend(geCtx, 'standalone', geLabels)
  'legend cropped',               @() cropLegend(fullfile(outDir, 'lnl_ratio_shock_current_legend.pdf'), ...
                                       fullfile(outDir, 'lnl_ratio_shock_current_legend_cropped.pdf'), [30 15 30 15])
  'lnl_ratio_shock_current_avg1y_ratio_body', @() fig_ge_scenarios_avg1y_body(geCtx, 'panel', geDfs, geLabels)
  'ge_baseline_irf_1pct_*',       @() fig_ge_baseline_irf_1pct(geCtx, 'double')
  'ge_ftpl_irf_1pct_*',           @() fig_ge_ftpl_irf_1pct(geCtx, 'double')
  'GE_Fixed_share_irf',           @() fig_ge_fixed_share_irf(geCtx, fullfile(workRoot, 'results', ...
                                       'ge_fixed_share', 'ge1_baseline_fixed_share_irf_1pct.csv'))
  'hank_only_change_monetary',     @() fig_other_shocks_hank_only_level(geCtx, 'double', 'monetary', 'change')
  'hank_only_change_tfp',          @() fig_other_shocks_hank_only_level(geCtx, 'double', 'tfp', 'change')
  'hank_only_change_beta',         @() fig_other_shocks_hank_only_level(geCtx, 'double', 'beta', 'change')
  'hank_only_change_tau',          @() fig_other_shocks_hank_only_level(geCtx, 'double', 'tau', 'change')
  'hank_only_change_anticipated',  @() fig_other_shocks_hank_only_level(geCtx, 'double', 'anticipated', 'change')
  'ge_shocks_combined_double',   @() fig_ge_shocks_combined(geCtx, 'double', struct('yticks', [1 1.5 2]))
  'targeting_ge_only_bottom20',   @() fig_targeting_ge_only(geCtx, 'standalone', 0.2)
  'targeting_ge_lnl_ratio_bygroup', @() fig_targeting_ge_lnl_ratio_bygroup(geCtx, 'standalone', [1.0 0.5 0.2])
  'ge_contraction_expansion_output', @() fig_ge_contraction_expansion(geCtx, 'standalone')
};
status = cell(size(jobs, 1), 2);
for k = 1:size(jobs, 1)
    status{k, 1} = jobs{k, 1};
    try
        jobs{k, 2}();
        status{k, 2} = 'ok';
    catch err
        status{k, 2} = ['FAILED: ' err.message];
    end
    fprintf('[run_ge_figures] %-45s %s\n', status{k, 1}, status{k, 2});
end
close all force;
end


function cropLegend(src, dst, margins)
pdfcrop_gs(src, dst, margins);
delete(src);
end
