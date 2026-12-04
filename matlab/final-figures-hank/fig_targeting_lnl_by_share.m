function fig_targeting_lnl_by_share(ctx, figType, sizeTag, opts)
if nargin < 1 || isempty(ctx), ctx = FigureCommon.makeContext(); end
if nargin < 2 || isempty(figType), figType = 'double'; end
if nargin < 3 || isempty(sizeTag), sizeTag = '10'; end
if nargin < 4 || isempty(opts), opts = struct(); end
if ~isfield(opts, 'ylabel') || isempty(opts.ylabel), opts.ylabel = 'L/N'; end
if ~isfield(opts, 'suffix'), opts.suffix = ''; end
ctx = FigureCommon.applyFigureType(ctx, figType);

csvPath = fullfile(targetingShareComparisonRoot(), 'targeting_lnl_by_recipient_share.csv');
if ~isfile(csvPath)
    warning('Missing targeting-by-share CSV: %s', csvPath);
    return;
end
df = sortrows(FigureCommon.readCsv(csvPath), 'recipient_share_pct');
x = df.recipient_share_pct(:);
pe = df.(['pe_lnl_' sizeTag])(:);
gev = df.(['ge_lnl_' sizeTag])(:);

navy = [0.00 0.12 0.36];
orange = [0.8500 0.3250 0.0980];
lineWidth = get(groot, 'defaultLineLineWidth');

fig = FigureCommon.newBodyFigure();
ax = axes(fig);
hold(ax, 'on');
plot(ax, x, pe, '-o', 'Color', navy, 'MarkerFaceColor', navy, 'MarkerSize', 5, ...
    'LineWidth', lineWidth, 'DisplayName', 'Partial equilibrium');
plot(ax, x, gev, '--s', 'Color', orange, 'MarkerFaceColor', orange, 'MarkerSize', 5, ...
    'LineWidth', lineWidth, 'DisplayName', 'General equilibrium');
yline(ax, 1, ':', 'Color', [0.45 0.45 0.45], 'HandleVisibility', 'off');

xlabel(ax, 'Share of households (\%)', 'Interpreter', 'latex');
ylabel(ax, opts.ylabel, 'Interpreter', 'latex');
grid(ax, 'on');
box(ax, 'on');
ax.FontSize = ctx.fontMinipage.fsAxes;
ax.XLabel.FontSize = ctx.fontMinipage.fsLabel;
ax.YLabel.FontSize = ctx.fontMinipage.fsLabel;
ax.LineWidth = 1.0;
ax.Layer = 'top';
xlim(ax, [10 100]);
xticks(ax, [10 25 50 75 100]);
ax.XTickLabelRotation = 0;
allY = [pe; gev];
pad = max(0.05, 0.08 * (max(allY) - min(allY)));
ylim(ax, [1, max(allY) + pad]);
FigureCommon.applyRoundedYTicks(ax, 4);
lg = legend(ax, 'Location', 'northeast', 'Box', 'off', 'Interpreter', 'latex');
FigureCommon.styleLegend(lg, ctx.fontMinipage.fsAxes);

if strcmp(sizeTag, '10'), stem = 'targeting_lnl_by_share_1pct'; else, stem = 'targeting_lnl_by_share_0p5pct'; end
FigureCommon.saveFigure(fig, fullfile(ctx.figOutDir, [stem opts.suffix]));
FigureCommon.maybeClose(fig);
end
