function Figure_2a_new(ctx, figType, seq)

if nargin < 1 || isempty(ctx), ctx = FigureCommon.makeContext(); end
if nargin < 2 || isempty(figType), figType = 'standalone'; end
if nargin < 3, seq = []; end
ctx = FigureCommon.applyFigureType(ctx, figType);
if ~isfield(ctx, 'fsLabel') || isempty(ctx.fsLabel), ctx.fsLabel = ctx.fsAxes; end
shockXLim = [0 10];
if isfield(ctx, 'shockXLim') && isnumeric(ctx.shockXLim) && numel(ctx.shockXLim) == 2
    shockXLim = double(ctx.shockXLim(:)).';
end

csvPath = fullfile(ctx.peMainDir, 'transfer_K_U_total_resolved_consumption_AD.csv');
if ~isfile(csvPath)
    warning('Figure_2a_new: missing input file %s', csvPath);
    return;
end
df = FigureCommon.cleanRows(FigureCommon.readCsv(csvPath));
df = df(df.x_pct >= 0.2 & df.x_pct <= shockXLim(2) + 1e-9, :);

summaryPath = fullfile(ctx.peMainDir, 'transfer_experiment_summary.csv');
if ~isfile(summaryPath)
    warning('Figure_2a_new: missing summary file %s', summaryPath);
    return;
end
summaryDf = FigureCommon.cleanRows(FigureCommon.readCsv(summaryPath));
annualGdp = summaryDf.annual_gdp_model(find(isfinite(summaryDf.annual_gdp_model), 1, 'first'));
if isempty(annualGdp) || annualGdp <= 0, return; end

scale   = 100 / annualGdp;

x       = [0; df.x_pct];
yNl     = [0; scale .* df.total_nonlinear];
yLinear = [0; scale .* df.total_resolved_AD_first];

ymax = max([yLinear; yNl], [], 'omitnan');

series = {
    '--', [0.70 0.00 0.00], 's', 'Linear',      yLinear;
    '-',  [0.00 0.12 0.36], 'o', 'Nonlinear',  yNl;
};

fig = FigureCommon.newFigure();
ax  = axes(fig);
hold(ax, 'on');

nShow = size(series, 1);
name  = 'Fig2a_new';
if ~isempty(seq)
    nShow = seq;
    name  = sprintf('Fig2a_new_seq%d', seq);
end
for j = 1:nShow
    FigureCommon.plotWithFixedMarkers(ax, x, series{j,5}, [], ...
        series{j,1}, series{j,2}, series{j,3}, series{j,4}, [], 1.0368, 1.0);
end

xlabel(ax, FigureCommon.standardShockSizeLabelLatex(), 'Interpreter', 'Latex');
ylabel(ax, '$\mathcal{C}_0(\Delta)-\mathcal{C}_0(0)$ (\% of annual GDP)', 'Interpreter', 'Latex');
grid(ax, 'on');
box(ax, 'on');
FigureCommon.applyStandardShockXAxis(ax, shockXLim);
ax.XTickLabelRotation = 0;
ylim(ax, [0, 1.08 * ymax]);
yticks(ax, [0 1 2 3 4]);
ax.FontSize        = ctx.fsAxes;
ax.XLabel.FontSize = ctx.fsLabel;
ax.YLabel.FontSize = ctx.fsLabel;
ax.LineWidth = 1.0;

FigureCommon.saveFigure(fig, fullfile(ctx.figOutDir, name));
FigureCommon.maybeClose(fig);
end
