function fig_ge_scenarios_legend(ctx, figType, labels)
if nargin < 1 || isempty(ctx), ctx = FigureCommon.makeContext(); end
if nargin < 2 || isempty(figType), figType = 'standalone'; end
ctx = FigureCommon.applyFigureType(ctx, figType);
if nargin < 3 || isempty(labels)
    [~, labels] = FigureCommon.loadGeScenarioData(ctx);
end
if isempty(labels)
    return;
end
if isfield(ctx, 'robustnessLegend')
    legendCfg = ctx.robustnessLegend;
else
    legendCfg = FigureCommon.robustnessLegendConfig();
end

styleSet = struct();
styleSet.colors  = FigureCommon.comparisonColors(max(numel(labels), 1));
styleSet.styles  = FigureCommon.comparisonLinestyles(max(numel(labels), 1));
styleSet.markers = FigureCommon.comparisonMarkers(max(numel(labels), 1));
styleSet.markerScales = ones(1, numel(labels));
styleSet.lineWidths = zeros(1, numel(labels));
for j = 1:numel(labels)
    styleSet.lineWidths(j) = 0.45 * FigureCommon.comparisonLinewidth(j);
    [styleSet.colors(j, :), styleSet.styles{j}, ~, semanticMarkerScale] = ...
        FigureCommon.applyLabelStyleOverrides( ...
        labels{j}, styleSet.colors(j, :), styleSet.styles{j});
    styleSet.markerScales(j) = 1.0 / semanticMarkerScale;
    if strcmpi(strtrim(labels{j}), 'Baseline')
        styleSet.markerScales(j) = styleSet.markerScales(j) * ...
            legendCfg.geBaselineMarkerScale / legendCfg.geMarkerScale;
    end
end

order = [find(~contains(labels, 'FTPL')); find(contains(labels, 'FTPL'))];
labels = labels(order);
styleSet.colors = styleSet.colors(order, :);
styleSet.styles = styleSet.styles(order);
styleSet.markers = styleSet.markers(order);
styleSet.markerScales = styleSet.markerScales(order);
styleSet.lineWidths = styleSet.lineWidths(order);

FigureCommon.saveComparisonLegend(labels, ...
    fullfile(ctx.figOutDir, 'lnl_ratio_shock_current_legend'), ...
    1, legendCfg.canvasScale, [], legendCfg.fontScale, ...
    legendCfg.lineSpacing, [], legendCfg.extraRowCm, ...
    styleSet, legendCfg.geMarkerScale);
end
