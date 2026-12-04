function run_higher_order_figures()

runnerDir = fileparts(mfilename('fullpath'));
codeRoot  = fileparts(fileparts(runnerDir));
workRoot  = codeRoot;
if ~isempty(getenv('SMALL_IS_SMALL_WORK')), workRoot = getenv('SMALL_IS_SMALL_WORK'); end
addpath(genpath(fullfile(codeRoot, 'matlab', 'final-figures-hank')));
dataDir = fullfile(workRoot, 'results', 'paper_figdata');
outDir  = fullfile(workRoot, 'plots', 'paper_pe');
assert(isfolder(dataDir), 'Run prepare_higher_order_figures.py first: %s', dataDir);
if ~isfolder(outDir), mkdir(outDir); end

FigureCommon.setCloseBehavior(false);
ctx = FigureCommon.makeContext();
root = fullfile(workRoot, 'results', 'paper_matlab_root');
ctx.resultsDir    = root;
ctx.peMainDir     = fullfile(root, 'PE', 'outputs_pe_main');
ctx.peScenarioDir = fullfile(root, 'PE', 'outputs_pe_scenarios');
ctx.peXiDir       = '';
ctx.peAnalyticalXiDir = fullfile(dataDir, 'pe_orders');
ctx.figOutDir     = outDir;
ctx.shockXLim     = [0 10];
ctx.shockXTicks   = [0 1 2 5 10];
ctx.markerTargets = [5 10];
ctx.robustnessLegend = FigureCommon.robustnessLegendConfig();

fig_pe_scenarios_orders_smooth(ctx, 'double', struct( ...
    'root', fullfile(dataDir, 'pe_smooth_scenarios'), 'ylim2', [-3 3], 'ylim3', [-3 3], ...
    'exclude', {{'ndl'}}));
fprintf('[run_higher_order_figures] wrote %s\n', outDir);
end
