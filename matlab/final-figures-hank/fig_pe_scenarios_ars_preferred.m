function fig_pe_scenarios_ars_preferred(ctx, figType, dfs, labels)

if nargin < 1 || isempty(ctx)
    ctx = FigureCommon.makeContext();
end
if nargin < 2 || isempty(figType), figType = 'standalone'; end
ctx = FigureCommon.applyFigureType(ctx, figType);
fontMinipage = ctx.fontMinipage;
fsAxes   = fontMinipage.fsAxes;
fsLegend = fontMinipage.fsLegend;
FS_plot  = fontMinipage.FS_plot;
fsLabel  = fontMinipage.fsLabel;
if isfield(ctx, 'robustnessLegend')
    legendCfg = ctx.robustnessLegend;
else
    legendCfg = FigureCommon.robustnessLegendConfig();
end
markerScale = legendCfg.peMarkerScale;
nonBaselineMarkerScale = legendCfg.peAltMarkerScale;
if nargin < 3 || isempty(dfs)
    [dfs, labels] = FigureCommon.loadPeScenarioDataWithKV(ctx);
end
if isempty(dfs)
    return;
end

for i = 1:numel(dfs)
    df = dfs{i};
    originRow = df(1, :);
    originRow.x_pct = 0;
    if ismember('size_pct', df.Properties.VariableNames), originRow.size_pct = 0; end
    originRow.impact_c0_lin = 1;
    originRow.impact_c0_nl  = 1;
    dfs{i} = [originRow; df];
end

fig = FigureCommon.newFigure();
ax = axes(fig);
hold(ax, 'on');
FigureCommon.plotRatioComparisonSeries(ax, dfs, labels, 'impact_c0_lin', ...
    'impact_c0_nl', [1 ctx.markerTargets], ...
    get(groot, 'defaultLineLineWidth'), markerScale, nonBaselineMarkerScale);
FigureCommon.formatAxes(ax, '', FigureCommon.standardShockSizeLabel(), '');
ylim(ax, [0.95 2.5]);
yticks(ax, [1.0 1.5 2.0 2.5]);
ax.FontSize = fsAxes;
ax.XLabel.FontSize = fsLabel;
ax.YLabel.FontSize = fsLabel;
ax.LineWidth = 1.0;
FigureCommon.drawAxesFrame(ax, legendCfg.axesFrameLineWidth);

FigureCommon.saveFigure(fig, fullfile(ctx.figOutDir, 'lnl_ratio_impact_KV_body_preferred'));
FigureCommon.maybeClose(fig);

styleSet = struct();
styleSet.colors = FigureCommon.comparisonColors(max(numel(labels), 1));
styleSet.styles = FigureCommon.comparisonLinestyles(max(numel(labels), 1));
styleSet.markers = FigureCommon.comparisonMarkersFor(labels);
styleSet.markerScales = nonBaselineMarkerScale .* ones(1, numel(labels));
styleSet.markerScales(strcmpi(strtrim(labels), 'Baseline')) = 1.0;
for j = 1:numel(labels)
    [styleSet.colors(j, :), styleSet.styles{j}] = ...
        FigureCommon.applyLabelStyleOverrides( ...
            labels{j}, styleSet.colors(j, :), styleSet.styles{j});
end
FigureCommon.saveComparisonLegend(labels, ...
    fullfile(ctx.figOutDir, 'lnl_ratio_ars_legend'), ...
    1, legendCfg.canvasScale, [], legendCfg.fontScale, ...
    legendCfg.lineSpacing, [], legendCfg.extraRowCm, styleSet, markerScale);
end
