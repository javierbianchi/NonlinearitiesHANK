codeRoot = fileparts(fileparts(fileparts(mfilename('fullpath'))));
workRoot = codeRoot;
if ~isempty(getenv('SMALL_IS_SMALL_WORK')), workRoot = getenv('SMALL_IS_SMALL_WORK'); end
altRoot  = fullfile(workRoot, 'results', 'paper_matlab_root');
outDir   = fullfile(workRoot, 'plots', 'paper_pe_main');
assert(isfolder(altRoot), 'missing %s', altRoot);
if ~isfolder(outDir), mkdir(outDir); end

addpath(genpath(fullfile(codeRoot, 'matlab', 'final-figures-hank')));

oldEnv = {getenv('SMALL_IS_SMALL_ARTIFACT_ROOT'), getenv('SMALL_IS_SMALL_INCOME_PROCESS'), ...
          getenv('SMALL_IS_SMALL_FIGURE_DIR')};
setenv('SMALL_IS_SMALL_ARTIFACT_ROOT', altRoot);
setenv('SMALL_IS_SMALL_INCOME_PROCESS', 'a2r3_estarr_tauchen');
setenv('SMALL_IS_SMALL_FIGURE_DIR', outDir);
previousSizeConfig = FigureCommon.getFigureSizeConfig();
FigureCommon.setCloseBehavior(false);

ctx = FigureCommon.makeContext();
ctx.resultsDir    = altRoot;
ctx.peMainDir     = fullfile(altRoot, 'PE', 'outputs_pe_main');
ctx.peScenarioDir = fullfile(altRoot, 'PE', 'outputs_pe_scenarios');
ctx.peXiDir       = fullfile(altRoot, 'PE', 'outputs_pe_xi');
ctx.peAnalyticalXiDir = fullfile(altRoot, 'PE', 'outputs_pe_xi_analytical_continuum');
ctx.geScenarioDir = fullfile(altRoot, 'GE', 'outputs_ge_scenarios');
ctx.lambdaGridCsv = fullfile(altRoot, 'reports', 'estimated_arrivals', 'lambda_lnl_grid.csv');
ctx.shockXLim     = [0 10];
ctx.shockXTicks   = [0 1 2 5 10];
ctx.markerTargets = [5 10];
ctx.robustnessLegend = FigureCommon.robustnessLegendConfig();

ctx.figure1PaperLayout = true;
figCtx = ctx;  figCtx.peXiDir = figCtx.peMainDir;  figCtx.figOutDir = outDir;
extCtx = ctx;  extCtx.figOutDir = outDir;

fprintf('targetingShareComparisonRoot -> %s\n', targetingShareComparisonRoot());
[KVDfs, KVLabels] = FigureCommon.loadPeScenarioDataWithKV(figCtx);
fprintf('PE scenario series: %s\n', strjoin(KVLabels, ' | '));

jobs = {
  'Figure_1a_coh_top10_bottom10',            @() Figure_1a_coh(extCtx, 'double', [], [], 'top10_bottom10')
  'Figure_1b',                               @() Figure_1b(figCtx, 'double')
  'Fig2a_new',                               @() Figure_2a_new(figCtx, 'panel')
  'Fig_2_legend_seq2',                       @() Fig_2_legend_seq(figCtx, 'standalone', 2)
  'lnl_ratio_impact_KV_body_preferred',     @() fig_pe_scenarios_ars_preferred(figCtx, 'panel', KVDfs, KVLabels)
  'lnl_ratio_ars_legend(_cropped)',          @() fig_ars_legend(figCtx, 'standalone', KVDfs, KVLabels)
  'lnl_ratio_avg1y_body',                    @() fig_pe_scenarios_avg1y_ratio(figCtx, 'panel', KVDfs, KVLabels)
  'extensive_vs_intensive_margin_fixedshare', @() fig_pe_extensive_intensive_matlab(figCtx, 'double')
  'pe_constrained_share_baseline_level',     @() fig_pe_constrained_share_level(extCtx, 'double')
  'pe_constrained_share_gap_share',          @() fig_pe_constrained_share_gap_share(extCtx, 'panel')
  'targeting_pe_only_bottom20',              @() fig_targeting_pe_only(figCtx, 'standalone', 0.2)
  'targeting_pe_lnl_ratio_bygroup',          @() fig_targeting_pe_lnl_ratio_bygroup(figCtx, 'standalone', [1.0 0.5 0.2])
  'targeting_lnl_by_share_1pct',             @() fig_targeting_lnl_by_share(extCtx, 'double')
  'arrival_{share,lnl1}_{transitory,persistent}', @() fig_arrival_rates_share_lnl(extCtx, 'double')
};

status = cell(size(jobs, 1), 3);
for i = 1:size(jobs, 1)
    before = dir(fullfile(outDir, '*.pdf'));
    sigBefore = strcat({before.name}, '|', cellfun(@(d, b) sprintf('%.12g|%d', d, b), ...
        {before.datenum}, {before.bytes}, 'UniformOutput', false));
    pause(1.1);
    try
        lastwarn('');
        jobs{i, 2}();
        [w, ~] = lastwarn;
        after = dir(fullfile(outDir, '*.pdf'));
        sigAfter = strcat({after.name}, '|', cellfun(@(d, b) sprintf('%.12g|%d', d, b), ...
            {after.datenum}, {after.bytes}, 'UniformOutput', false));
        fresh = after(~ismember(sigAfter, sigBefore));
        names = strjoin({fresh.name}, ' ');
        if isempty(fresh)
            status(i, :) = {jobs{i, 1}, 'NO OUTPUT', w};
        else
            status(i, :) = {jobs{i, 1}, 'ok', names};
        end
    catch err
        status(i, :) = {jobs{i, 1}, 'ERROR', err.message};
    end
    close all force;
end

FigureCommon.setFigureSizeConfig(previousSizeConfig);
setenv('SMALL_IS_SMALL_ARTIFACT_ROOT', oldEnv{1});
setenv('SMALL_IS_SMALL_INCOME_PROCESS', oldEnv{2});
setenv('SMALL_IS_SMALL_FIGURE_DIR', oldEnv{3});

fid = fopen(fullfile(outDir, 'render_status.txt'), 'w');
fprintf(fid, 'input root: %s\n', altRoot);
for i = 1:size(status, 1)
    fprintf('%-46s %-9s %s\n', status{i, :});
    fprintf(fid, '%-46s %-9s %s\n', status{i, :});
end
fclose(fid);
