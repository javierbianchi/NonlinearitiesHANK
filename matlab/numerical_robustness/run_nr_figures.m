function run_nr_figures()

here = fileparts(mfilename('fullpath'));
codeRoot = fileparts(fileparts(here));
work = codeRoot;
if ~isempty(getenv('SMALL_IS_SMALL_WORK')), work = getenv('SMALL_IS_SMALL_WORK'); end
addpath(fullfile(codeRoot, 'matlab', 'final-figures-hank'));
dataDir = fullfile(work, 'results_numerical_robustness', 'figdata');

ctx = FigureCommon.makeContext();
ctx = FigureCommon.applyFigureType(ctx, 'double');
ctx.figOutDir = fullfile(work, 'plots_numerical_robustness');
if ~isempty(getenv('NR_FIG_OUT')), ctx.figOutDir = getenv('NR_FIG_OUT'); end
if ~isfolder(ctx.figOutDir), mkdir(ctx.figOutDir); end

navy = [0.00 0.12 0.36]; orange = [0.90 0.55 0.00]; green = [0.00 0.60 0.45];

specs = {'r800', 'Baseline ($n_a=800$)', '-',  navy,          2.0; ...
         'r640', '$n_a=640$ ($-20\%$)',  '--', [orange 0.75], 4.0; ...
         'r960', '$n_a=960$ ($+20\%$)',  ':',  [green 0.75],  4.5};
plotSeries(ctx, readtable(fullfile(dataDir, 'grid_ge.csv')), specs, true, ...
    'L/N', [], 'nr_lnl_grid_ge', 'southeast');
end


function plotSeries(ctx, d, specs, addOrigin, ylab, yl, outName, legLoc)
fs = ctx.fontMinipage;
fig = FigureCommon.newFigure();
ax = axes(fig); hold(ax, 'on');
yline(ax, 1, ':', 'Color', [0.45 0.45 0.45], 'HandleVisibility', 'off');
x = d.x(:);
h = gobjects(0); labs = {};
for j = size(specs, 1):-1:1
    col = specs{j, 1};
    if ~ismember(col, d.Properties.VariableNames), continue; end
    y = d.(col)(:);
    ok = isfinite(y) & x <= 10 + 1e-9;
    xs = x(ok); ys = y(ok);
    if addOrigin && xs(1) > 0, xs = [0; xs]; ys = [1; ys]; end
    hj = plot(ax, xs, ys, specs{j, 3}, 'Color', specs{j, 4}, 'LineWidth', specs{j, 5});
    h(end + 1) = hj; labs{end + 1} = specs{j, 2};
end
h = fliplr(h); labs = fliplr(labs);
FigureCommon.formatAxes(ax, '', FigureCommon.standardShockSizeLabel(), ylab);
ax.FontSize = fs.fsAxes; ax.XLabel.FontSize = fs.fsLabel; ax.YLabel.FontSize = fs.fsLabel;
FigureCommon.applyStandardShockXAxis(ax, [0 10]);
if ~isempty(yl), ylim(ax, yl); yticks(ax, ceil(yl(1)):1:floor(yl(2))); end
lg = legend(ax, h, labs, 'Location', legLoc, 'Box', 'off', 'Interpreter', 'latex', ...
    'FontSize', fs.fsLegend);
FigureCommon.styleLegend(lg, fs.fsLegend);
FigureCommon.saveFigure(fig, fullfile(ctx.figOutDir, outName));
FigureCommon.maybeClose(fig);
end
