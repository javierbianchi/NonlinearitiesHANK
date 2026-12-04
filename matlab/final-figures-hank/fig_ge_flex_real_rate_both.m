function fig_ge_flex_real_rate_both(ctx, figType)

if nargin < 1 || isempty(ctx)
    ctx = FigureCommon.makeContext();
end
if nargin < 2 || isempty(figType), figType = 'standalone'; end
ctx = FigureCommon.applyFigureType(ctx, figType);
shockXLim = [0 10];
if isfield(ctx, 'shockXLim') && isnumeric(ctx.shockXLim) && numel(ctx.shockXLim) == 2
    shockXLim = double(ctx.shockXLim(:)).';
end
csv6 =fullfile(ctx.geScenarioDir, 'ge6_flex_union_real_rate_impact.csv');
csv7 = fullfile(ctx.geScenarioDir, 'ge7_flex_hh_real_rate_impact.csv');

if ~isfile(csv6)
    warning('ge6 flex real-rate CSV not found: %s', csv6);
    return;
end
df6 = FigureCommon.readCsv(csv6);

req = {'x_pct', 'r_ante_impact_lin', 'r_ante_impact_nl'};
if ~all(ismember(req, df6.Properties.VariableNames))
    warning('ge6 flex real-rate CSV missing columns -- skipping.');
    return;
end

have7 = isfile(csv7);
if ~have7
    warning('ge7_flex_hh_real_rate_impact.csv not found -- single-panel only. Run Python to generate.');
end
df7 = [];
if have7
    df7 = FigureCommon.readCsv(csv7);
    if ~all(ismember(req, df7.Properties.VariableNames))
        have7 = false; df7 = [];
        warning('ge7 flex real-rate CSV missing required columns -- right panel skipped.');
    end
end

COLOR_LIN = [0.8500 0.3250 0.0980];
COLOR_NL  = [0.00 0.12 0.36];
dfs       = {df6, df7};
stems     = {'ge_flex_real_rate_union', 'ge_flex_real_rate_hh'};
nPanels   = 1 + have7;
lineWidth = get(groot, 'defaultLineLineWidth');

for k = 1:nPanels
    if k == 2
        ctx = FigureCommon.applyFigureType(ctx, 'standalone');
        fig = FigureCommon.newFigure();
    else
        ctx = FigureCommon.applyFigureType(ctx, 'double');
        fig = FigureCommon.newBodyFigure();
    end
    fsAxes   = ctx.fontMinipage.fsAxes;
    fsLegend = ctx.fontMinipage.fsLegend;
    fsLabel  = ctx.fontMinipage.fsLabel;
    ax  = axes(fig); hold(ax, 'on');
    df  = dfs{k};
    x   = df.x_pct(:);
    visible = x >= shockXLim(1) - 1e-9 & x <= shockXLim(2) + 1e-9;
    x = x(visible);
    yNl = df.r_ante_impact_nl(visible);
    yLin = df.r_ante_impact_lin(visible);

    plot(ax, x, yNl,  '-',  'Color', COLOR_NL,  'LineWidth', lineWidth, 'DisplayName', 'Nonlinear');
    plot(ax, x, yLin, '--', 'Color', COLOR_LIN, 'LineWidth', lineWidth, 'DisplayName', 'Linear');
    yline(ax, 0, ':', 'Color', [0.45 0.45 0.45], 'HandleVisibility', 'off');

    xlabel(ax, FigureCommon.standardShockSizeLabelLatex(), 'Interpreter', 'latex');
    ylabel(ax, '\%', 'Interpreter', 'latex');
    title(ax, '', 'Interpreter', 'latex');
    grid(ax, 'on');
    box(ax, 'on');
    ax.FontSize = fsAxes;
    ax.XLabel.FontSize = fsLabel;
    ax.YLabel.FontSize = fsLabel;
    ax.LineWidth = 1.0;
    ax.Layer = 'top';
    FigureCommon.applyStandardShockXAxis(ax, shockXLim);
    FigureCommon.applyRoundedYTicks(ax, 4);
    lg = legend(ax, 'Location', 'northwest', 'Box', 'off');
    FigureCommon.styleLegend(lg, fsLegend);

    FigureCommon.saveFigure(fig, fullfile(ctx.figOutDir, stems{k}));
    FigureCommon.maybeClose(fig);
end
end
