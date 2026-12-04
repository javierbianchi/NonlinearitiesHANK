function run_nr_sigma_figures()

here = fileparts(mfilename('fullpath'));
codeRoot = fileparts(fileparts(here));
work = codeRoot;
if ~isempty(getenv('SMALL_IS_SMALL_WORK')), work = getenv('SMALL_IS_SMALL_WORK'); end
addpath(fullfile(codeRoot, 'matlab', 'final-figures-hank'));
dataDir = fullfile(work, 'results', 'na800');

ctx = FigureCommon.makeContext();
ctx = FigureCommon.applyFigureType(ctx, 'double');
ctx.figOutDir = fullfile(work, 'plots_numerical_robustness');
if ~isempty(getenv('NR_FIG_OUT')), ctx.figOutDir = getenv('NR_FIG_OUT'); end
if ~isfolder(ctx.figOutDir), mkdir(ctx.figOutDir); end

navy = [0.00 0.12 0.36]; orange = [0.90 0.55 0.00]; green = [0.00 0.60 0.45];
purple = [0.80 0.47 0.65]; sky = [0.30 0.67 0.90]; grey = [0.45 0.45 0.45];
sig = struct('sd',    {0.005, 0.001, 0.0025, 0.01, 0.02, 0.05}, ...
             'label', {'Baseline ($\sigma_\xi=0.005$)', '$\sigma_\xi=0.001$', ...
                       '$\sigma_\xi=0.0025$', '$\sigma_\xi=0.01$', '$\sigma_\xi=0.02$', ...
                       '$\sigma_\xi=0.05$'}, ...
             'style', {'-', '--', '--', '-.', ':', '-'}, ...
             'color', {navy, grey, orange, green, purple, sky}, ...
             'width', {2.4, 1.6, 2.4, 2.4, 3.0, 1.4});

resp = readtable(fullfile(dataDir, 'impact_responses.csv'));
runs = splitBySigma(resp, [sig.sd]);
for i = 1:numel(runs)
    r = runs(i).rows;
    ratio = ones(height(r), 1);
    pos = r.shock_pct > 0;
    ratio(pos) = r.linear(pos) ./ r.nonlinear(pos);
    runs(i).y = ratio;
end
plotBySigma(ctx, runs, sig, 10, [1 2.25], 'L/N', 'nr_sigma_lnl_full', '', true);
saveSigmaLegend(ctx, sig, 'nr_sigma_legend');

sds = sort([sig.sd]).';
lnlDeltas = [0.25 0.5 1];
ysL = cell(1, numel(lnlDeltas)); labsL = cell(1, numel(lnlDeltas));
for j = 1:numel(lnlDeltas)
    rj = sortrows(resp(abs(resp.shock_pct - lnlDeltas(j)) < 1e-12, :), 'sd_xi');
    assert(height(rj) == numel(sig) && all(abs(rj.sd_xi - sds) < 1e-12), ...
        'Missing impact responses at transfer %g', lnlDeltas(j));
    ysL{j} = rj.linear ./ rj.nonlinear;
    labsL{j} = sprintf('$\\Delta=%g\\%%$ of GDP', lnlDeltas(j));
end
plotNoiseAxis(ctx, sds, ysL, labsL, {orange, green, purple}, ...
    {'--', ':', '-.'}, {'^', 's', 'd'}, 'L/N', [1 1.6], 'nr_sigma_lnl_sel', 'northeast');
end

function runs = splitBySigma(t, sds)
runs = struct('sd', {}, 'rows', {}, 'y', {});
for i = 1:numel(sds)
    r = t(abs(t.sd_xi - sds(i)) < 1e-10 & t.shock_pct >= 0, :);
    assert(~isempty(r), 'No rows for sigma_xi = %g', sds(i));
    r = sortrows(r, 'shock_pct');
    [~, last] = unique(r.shock_pct, 'last');
    r = r(last, :);
    if r.shock_pct(1) > 1e-12
        origin = r(1, :);
        vars = origin.Properties.VariableNames;
        for v = 1:numel(vars)
            if isnumeric(origin.(vars{v})), origin.(vars{v}) = 0; end
        end
        origin.sd_xi = sds(i);
        r = [origin; r];
    end
    runs(i).sd = sds(i);
    runs(i).rows = r;
end
end


function [fig, ax] = newPanel()
fig = FigureCommon.newFigure();
ax = axes(fig); hold(ax, 'on');
end


function finishPanel(ctx, fig, ax, xlab, ylab, stem, h, labs, legLoc)
fs = ctx.fontMinipage;
xlabel(ax, xlab, 'Interpreter', 'latex', 'FontSize', fs.fsLabel);
ylabel(ax, ylab, 'Interpreter', 'latex', 'FontSize', fs.fsLabel);
grid(ax, 'on'); box(ax, 'on');
ax.FontSize = fs.fsAxes; ax.XLabel.FontSize = fs.fsLabel; ax.YLabel.FontSize = fs.fsLabel;
ax.GridColor = [0.85 0.85 0.85]; ax.GridAlpha = 0.45; ax.Layer = 'top';
if ~isempty(legLoc)
    lg = legend(ax, h, labs, 'Location', legLoc, 'Box', 'off', 'Interpreter', 'latex', ...
        'FontSize', fs.fsLegend);
    FigureCommon.styleLegend(lg, fs.fsLegend);
end
if ~isempty(stem), saveAndClose(ctx, fig, stem); end
end


function plotBySigma(ctx, runs, sig, xmax, yl, ylab, stem, legLoc, refOne)
[fig, ax] = newPanel();
if refOne, yline(ax, 1, ':', 'Color', [0.45 0.45 0.45], 'HandleVisibility', 'off'); end
h = gobjects(1, numel(sig));
for j = numel(sig):-1:1
    run = runs([runs.sd] == sig(j).sd);
    x = run.rows.shock_pct;
    keep = x <= xmax + 1e-9;
    h(j) = plot(ax, x(keep), run.y(keep), sig(j).style, 'Color', sig(j).color, ...
        'LineWidth', sig(j).width);
end
xlim(ax, [0 xmax]);
if xmax <= 1, xticks(ax, 0:0.25:1); else, xticks(ax, FigureCommon.standardShockXTicks()); end
ylim(ax, yl);
finishPanel(ctx, fig, ax, FigureCommon.standardShockSizeLabelLatex(), ylab, stem, h, ...
    {sig.label}, legLoc);
end


function plotNoiseAxis(ctx, sd, ys, labs, colors, styles, markers, ylab, yl, stem, legLoc)
[fig, ax] = newPanel();
h = gobjects(1, numel(ys));
for j = 1:numel(ys)
    h(j) = plot(ax, sd, ys{j}, styles{j}, 'Color', colors{j}, 'LineWidth', 2.4, ...
        'Marker', markers{j}, 'MarkerSize', 8, 'MarkerFaceColor', colors{j}, ...
        'MarkerEdgeColor', colors{j});
end
ax.XScale = 'log';
xlim(ax, [min(sd) / 1.15, max(sd) * 1.15]);
xticks(ax, sd); xticklabels(ax, arrayfun(@(v) sprintf('%g', v), sd, 'UniformOutput', false));
ax.XMinorTick = 'off'; ax.XMinorGrid = 'off';
ylim(ax, yl);
finishPanel(ctx, fig, ax, 'Noise-shock s.d., $\sigma_\xi$', ylab, '', h, labs, legLoc);
ax.XAxis.FontSize = 0.8 * ctx.fontMinipage.fsAxes;
ax.XTickLabelRotation = 0;
ax.XLabel.FontSize = ctx.fontMinipage.fsLabel;
saveAndClose(ctx, fig, stem);
end


function saveSigmaLegend(ctx, sig, stem)
fs = ctx.fontMinipage;
paper = ctx.figureSize.mainPaper;
fig = FigureCommon.newPaperSizedFigure([2.04 * paper(1), 0.55]);
ax = axes(fig, 'Position', [0 0 1 1], 'Visible', 'off'); hold(ax, 'on');
h = gobjects(1, numel(sig));
for j = 1:numel(sig)
    h(j) = plot(ax, NaN, NaN, sig(j).style, 'Color', sig(j).color, 'LineWidth', sig(j).width);
end
labs = cellfun(@(s) [s ' $\quad$'], {sig.label}, 'UniformOutput', false);
lg = legend(ax, h, labs, 'Orientation', 'horizontal', 'NumColumns', 3, ...
    'Box', 'off', 'Interpreter', 'latex', 'FontSize', fs.fsLabel);
lg.ItemTokenSize = [40 18];
drawnow;
lg.Units = 'inches'; sz = lg.Position(3:4);
canvas = [2.04 * paper(1), sz(2) + 0.10];
assert(sz(1) <= 0.98 * canvas(1), 'nr_sigma_legend does not fit its canvas');
fig.Position(3:4) = canvas;
setappdata(fig, 'FigureCommonPaperSize', canvas);
lg.Position = [(canvas - sz) / 2, sz];
saveAndClose(ctx, fig, stem);
end


function saveAndClose(ctx, fig, stem)
FigureCommon.saveFigure(fig, fullfile(ctx.figOutDir, stem));
FigureCommon.maybeClose(fig);
end
