function fig_pe_scenarios_avg1y_ratio(ctx, figType, dfs, labels)
if nargin < 1 || isempty(ctx), ctx = FigureCommon.makeContext(); end
if nargin < 2 || isempty(figType), figType = 'standalone'; end
ctx = FigureCommon.applyFigureType(ctx, figType);
fontMinipage = ctx.fontMinipage;
if nargin < 3 || isempty(dfs)
    [dfs, labels] = FigureCommon.loadPeScenarioDataWithKV(ctx);
end
if isempty(dfs)
    return;
end

fig = FigureCommon.newFigure();
ax = axes(fig);
hold(ax, 'on');
FigureCommon.plotRatioComparisonSeries(ax, dfs, labels, 'year_avg_pct_lin', 'year_avg_pct_nl', ctx.markerTargets);
FigureCommon.formatAxes(ax, '', 'Transfer size (% of annual GDP)', '');
FigureCommon.applyPeScenarioRatioAxes(ax);
ax.YLim(2) = 1.3;
yticks(ax, 1.0:0.1:1.3);
FigureCommon.saveFigure(fig, fullfile(ctx.figOutDir, 'lnl_ratio_avg1y_body'));
FigureCommon.maybeClose(fig);
end
