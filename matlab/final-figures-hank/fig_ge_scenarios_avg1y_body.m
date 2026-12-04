function fig_ge_scenarios_avg1y_body(ctx, figType, dfs, labels)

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

linCol = 'annual_c4_share_annual_gdp_lin';
nlCol  = 'annual_c4_share_annual_gdp_nl';
if ~ismember(linCol, dfs{1}.Properties.VariableNames)
    linCol = 'annual_c4_lin';
    nlCol  = 'annual_c4_nl';
end

for i = 1:numel(dfs)
    df = dfs{i};
    df = df(df.x_pct >= 0.5, :);
    if ~isempty(df)
        originRow = df(1, :);
        originRow.x_pct = 0;
        if ismember('size_pct', df.Properties.VariableNames)
            originRow.size_pct = 0;
        end
        originRow.(linCol) = 1;
        originRow.(nlCol)  = 1;
        dfs{i} = [originRow; df];
    end
end

fig = FigureCommon.newFigure();
ax  = axes(fig);
hold(ax, 'on');
FigureCommon.plotRatioComparisonSeries(ax, dfs, labels, linCol, nlCol, ...
    [2 ctx.markerTargets], get(groot, 'defaultLineLineWidth'), 0.75);
FigureCommon.formatAxes(ax, '', FigureCommon.standardShockSizeLabel(), 'L/N');
ylim(ax, [0.9 1.5]);
yticks(ax, 1.0:0.1:1.5);
ax.FontSize        = fn.fsAxes;
ax.XLabel.FontSize = fn.fsLabel;
ax.YLabel.FontSize = fn.fsLabel;

outBase = fullfile(ctx.figOutDir, 'lnl_ratio_shock_current_avg1y_ratio_body');
FigureCommon.saveFigure(fig, outBase);
FigureCommon.maybeClose(fig);
end
