function fig_ge_scenarios_body(ctx, figType, dfs, labels)

if nargin < 1 || isempty(ctx)
    ctx = FigureCommon.makeContext();
end
if nargin < 2 || isempty(figType), figType = 'standalone'; end
ctx = FigureCommon.applyFigureType(ctx, figType);
fn = ctx.fontMinipage;
if nargin < 3 || isempty(dfs)
    [dfs, labels] = FigureCommon.loadGeScenarioData(ctx);
end
if isempty(dfs)
    return;
end
if isfield(ctx, 'robustnessLegend')
    legendCfg = ctx.robustnessLegend;
else
    legendCfg = FigureCommon.robustnessLegendConfig();
end

for i = 1:numel(dfs)
    df = dfs{i};
    df = df(df.x_pct >= 0.5, :);
    if ~isempty(df)
        originRow = df(1, :);
        originRow.x_pct        = 0;
        if ismember('size_pct', df.Properties.VariableNames)
            originRow.size_pct = 0;
        end
        originRow.impact_c0_lin = 1;
        originRow.impact_c0_nl  = 1;
        dfs{i} = [originRow; df];
    end
end

fig = FigureCommon.newFigure();
ax  = axes(fig);
hold(ax, 'on');
colors  = FigureCommon.comparisonColors(max(numel(dfs), 1));
styles  = FigureCommon.comparisonLinestyles(max(numel(dfs), 1));
markers = FigureCommon.comparisonMarkers(max(numel(dfs), 1));
baselineIdx = find(cellfun(@(l) strcmpi(strtrim(l), 'Baseline'), labels), 1);
if isempty(baselineIdx)
    drawOrder = 1:numel(dfs);
else
    drawOrder = [setdiff(1:numel(dfs), baselineIdx), baselineIdx];
end
for ii = 1:numel(drawOrder)
    i = drawOrder(ii);
    df = dfs{i};
    y = FigureCommon.safeRatio(df.impact_c0_lin, df.impact_c0_nl);
    if contains(labels{i}, 'FTPL', 'IgnoreCase', true)
        y(isfinite(y) & y < 1.0) = 1.0;
    end
    col = colors(i, :);
    ls  = styles{i};
    [col, ls, ~, ~, markerFaceWeight] = ...
        FigureCommon.applyLabelStyleOverrides(labels{i}, col, ls);
    thisMarkerScale = legendCfg.geMarkerScale;
    if strcmpi(strtrim(labels{i}), 'Baseline')
        thisMarkerScale = legendCfg.geBaselineMarkerScale;
    end
    markerTargets = FigureCommon.robustnessGeMarkerTargets( ...
        labels{i}, legendCfg);
    FigureCommon.plotWithFixedMarkers(ax, df.x_pct, y, markerTargets, ...
        ls, col, markers{i}, labels{i}, ...
        get(groot, 'defaultLineLineWidth'), thisMarkerScale, ...
        markerFaceWeight);
end
FigureCommon.formatAxes(ax, '', FigureCommon.standardShockSizeLabel(), 'L/N');
ylim(ax, [0.9 2.85]);
yticks(ax, [1.0 1.5 2.0 2.5]);
ax.FontSize        = fn.fsAxes;
ax.XLabel.FontSize = fn.fsLabel;
ax.YLabel.FontSize = fn.fsLabel;
FigureCommon.drawAxesFrame(ax, legendCfg.axesFrameLineWidth);

FigureCommon.saveFigure(fig, fullfile(ctx.figOutDir, 'lnl_ratio_shock_current_impact_ratio_body'));
FigureCommon.maybeClose(fig);
end
