function fig_ge_baseline_impact_c0(ctx, figType)
if nargin < 1 || isempty(ctx)
    ctx = FigureCommon.makeContext();
end
if nargin < 2 || isempty(figType), figType = 'double'; end
ctx = FigureCommon.applyFigureType(ctx, figType);
shockXLim = [0 10];
if isfield(ctx, 'shockXLim') && isnumeric(ctx.shockXLim) && numel(ctx.shockXLim) == 2
    shockXLim = double(ctx.shockXLim(:)).';
end
fontMinipage = ctx.fontMinipage;
fsAxes   = fontMinipage.fsAxes;
fsLegend = fontMinipage.fsLegend;
FS_plot  = fontMinipage.FS_plot;
fsLabel  = fontMinipage.fsLabel;
csvPath = fullfile(ctx.geScenarioDir, 'ge1_baseline__experiment_summary.csv');
if ~isfile(csvPath)
    warning('Missing GE baseline summary CSV: %s', csvPath);
    return;
end

df = FigureCommon.cleanRows(FigureCommon.readCsv(csvPath));
if isempty(df)
    warning('GE baseline summary CSV is empty: %s', csvPath);
    return;
end

if all(ismember({'impact_c0_share_annual_gdp_lin', 'impact_c0_share_annual_gdp_nl'}, df.Properties.VariableNames))
    lin = 100 .* df.impact_c0_share_annual_gdp_lin(:);
    nl  = 100 .* df.impact_c0_share_annual_gdp_nl(:);
else
    req = {'impact_c0_lin', 'impact_c0_nl', 'annual_output_model'};
    missing = req(~ismember(req, df.Properties.VariableNames));
    if ~isempty(missing)
        warning(['GE baseline summary CSV cannot be expressed in percent of annual GDP; ' ...
            'missing required columns: %s'], strjoin(missing, ', '));
        return;
    end
    annualOutput = df.annual_output_model(:);
    lin = 100 .* df.impact_c0_lin(:) ./ annualOutput;
    nl  = 100 .* df.impact_c0_nl(:) ./ annualOutput;
end

if ismember('x_pct', df.Properties.VariableNames)
    x = df.x_pct(:);
else
    x = 100 .* df.size_pct(:);
end
visible = x >= shockXLim(1) - 1e-9 & x <= shockXLim(2) + 1e-9;
x   = x(visible);
lin = lin(visible);
nl  = nl(visible);
x   = [0; x];
lin = [0; lin];
nl  = [0; nl];
lineWidth = get(groot, 'defaultLineLineWidth');

fig = FigureCommon.newBodyFigure();
ax = axes(fig);
hold(ax, 'on');

plot(ax, x, nl,  '-',  'Color', [0.00 0.12 0.36],       'LineWidth', lineWidth, 'DisplayName', 'Nonlinear');
plot(ax, x, lin, '--', 'Color', [0.8500 0.3250 0.0980], 'LineWidth', lineWidth, 'DisplayName', 'Linear');
yline(ax, 0, ':', 'Color', [0.45 0.45 0.45], 'HandleVisibility', 'off');

title(ax, '', 'Interpreter', 'latex');
xlabel(ax, FigureCommon.standardShockSizeLabelLatex(), 'Interpreter', 'latex');
ylabel(ax, '\% of annual GDP', 'Interpreter', 'latex');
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

FigureCommon.saveFigure(fig, fullfile(ctx.figOutDir, 'ge_baseline_panel_impact_c0'));
FigureCommon.maybeClose(fig);
end
