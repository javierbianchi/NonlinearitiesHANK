function fig_ars_legend(ctx, figType, dfs, labels)

if nargin < 1 || isempty(ctx)
    ctx = FigureCommon.makeContext();
end
if nargin < 2 || isempty(figType), figType = 'standalone'; end
ctx = FigureCommon.applyFigureType(ctx, figType);
if nargin < 3 || isempty(dfs)
    [dfs, labels] = FigureCommon.loadPeScenarioDataWithKV(ctx);
end
if isempty(dfs)
    return;
end
if isfield(ctx, 'robustnessLegend')
    legendCfg = ctx.robustnessLegend;
else
    legendCfg = FigureCommon.robustnessLegendConfig();
end

outBase    = fullfile(ctx.figOutDir, 'lnl_ratio_ars_legend');
outCropped = fullfile(ctx.figOutDir, 'lnl_ratio_ars_legend_cropped');

styleSet = struct();
styleSet.colors  = FigureCommon.comparisonColors(max(numel(labels), 1));
styleSet.styles  = FigureCommon.comparisonLinestyles(max(numel(labels), 1));
styleSet.markers = FigureCommon.comparisonMarkersFor(labels);
styleSet.markerScales = legendCfg.peAltMarkerScale .* ones(1, numel(labels));
styleSet.markerScales(strcmpi(strtrim(labels), 'Baseline')) = 1.0;
for j = 1:numel(labels)
    [styleSet.colors(j, :), styleSet.styles{j}] = ...
        FigureCommon.applyLabelStyleOverrides( ...
            labels{j}, styleSet.colors(j, :), styleSet.styles{j});
end

printRatio = (1.05 * 0.68 / 648) / (1.2 * 0.28 / 210);
FigureCommon.saveComparisonLegend(labels, outBase, ...
    1, legendCfg.canvasScale, [], legendCfg.fontScale, ...
    legendCfg.lineSpacing, [], legendCfg.extraRowCm, ...
    styleSet, legendCfg.peMarkerScale * printRatio);
pdfcrop_gs([outBase '.pdf'], [outCropped '.pdf']);
delete([outBase '.pdf']);
end
