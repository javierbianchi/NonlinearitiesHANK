function fig_targeting_pe_lnl_ratio_bygroup(ctx, figType, shares, opts)
if nargin < 1 || isempty(ctx), ctx = FigureCommon.makeContext(); end
if nargin < 2 || isempty(figType), figType = 'standalone'; end
ctx = FigureCommon.applyFigureType(ctx, figType);
if nargin < 3 || isempty(shares), shares = [1.0 0.5 0.2]; end
if nargin < 4 || isempty(opts), opts = struct(); end
root    = getOptField(opts, 'root',    targetingShareComparisonRoot());
xMaxPct = getOptField(opts, 'xMaxPct', 10);
suffix  = getOptField(opts, 'suffix',  '');
xTicks  = getOptField(opts, 'xTicks',  []);

csvPath = fullfile(root, 'pe_targeting_share_comparison.csv');
if ~isfile(csvPath)
    warning('Missing PE targeting CSV: %s', csvPath);
    return;
end

df = FigureCommon.readCsv(csvPath);
req = {'size_pct', 'recipient_share', ...
    'impact_c0_share_annual_gdp_lin', 'impact_c0_share_annual_gdp_nl'};
missing = req(~ismember(req, df.Properties.VariableNames));
if ~isempty(missing)
    warning('PE targeting CSV missing columns: %s', strjoin(missing, ', '));
    return;
end

lineWidth = get(groot, 'defaultLineLineWidth');
palette = [0.580 0.404 0.741; 0.90 0.55 0.00; 0.00 0.60 0.45];
styles = {'-', '--', '-.'};

fig = FigureCommon.newBodyFigure();
ax = axes(fig);
hold(ax, 'on');

allFinite = [];
drew = false;
for k = 1:numel(shares)
    share = shares(k);
    rows = df(abs(df.recipient_share - share) < 1e-9, :);
    if isempty(rows)
        warning('No PE targeting rows for recipient_share = %g', share);
        continue;
    end
    [~, ord] = sort(rows.size_pct);
    rows = rows(ord, :);
    rows = rows(100 .* rows.size_pct <= xMaxPct + 1e-9, :);

    x = [0; 100 .* rows.size_pct(:)];
    ratio = [1; FigureCommon.safeRatio( ...
        rows.impact_c0_share_annual_gdp_lin(:), ...
        rows.impact_c0_share_annual_gdp_nl(:))];
    allFinite = [allFinite; ratio(isfinite(ratio))];

    color = palette(min(k, size(palette, 1)), :);
    style = styles{min(k, numel(styles))};
    plot(ax, x, ratio, style, 'Color', color, 'LineWidth', lineWidth, ...
        'DisplayName', shareLabelLatex(share));
    drew = true;
end
if ~drew
    warning('No PE targeting rows drawn.');
    FigureCommon.maybeClose(fig);
    return;
end
yline(ax, 1, ':', 'Color', [0.45 0.45 0.45], 'HandleVisibility', 'off');

xlabel(ax, FigureCommon.standardShockSizeLabelLatex(), 'Interpreter', 'latex');
ylabel(ax, 'L/N', 'Interpreter', 'latex');
grid(ax, 'on');
box(ax, 'on');
ax.FontSize = ctx.fontMinipage.fsAxes;
ax.XLabel.FontSize = ctx.fontMinipage.fsLabel;
ax.YLabel.FontSize = ctx.fontMinipage.fsLabel;
ax.LineWidth = 1.0;
ax.Layer = 'top';
FigureCommon.applyStandardShockXAxis(ax, [0 xMaxPct]);
if ~isempty(xTicks), xticks(ax, xTicks); end
if ~isempty(allFinite)
    pad = max(0.05, 0.08 * (max(allFinite) - min(allFinite)));
    ylim(ax, [max(0.95, min(allFinite) - pad), max(allFinite) + pad]);
end
FigureCommon.applyRoundedYTicks(ax, 4);
ylForTicks = ylim(ax);
ytAll = unique(round([1, get(ax, 'YTick')], 10));
yticks(ax, ytAll(ytAll >= ylForTicks(1) - 1e-9 & ytAll <= ylForTicks(2) + 1e-9));
lg = legend(ax, 'Location', 'northwest', 'Box', 'off', 'Interpreter', 'latex');
FigureCommon.styleLegend(lg, ctx.fontMinipage.fsLegend);

FigureCommon.saveFigure(fig, fullfile(ctx.figOutDir, ...
    sprintf('targeting_pe_lnl_ratio_bygroup%s', suffix)));
FigureCommon.maybeClose(fig);
end

function lbl = shareLabelLatex(share)
if abs(share - 1.0) < 1e-9
    lbl = 'All households';
else
    lbl = sprintf('Bottom %d\\%%', round(100 * share));
end
end

function val = getOptField(opts, name, default)
if isstruct(opts) && isfield(opts, name) && ~isempty(opts.(name))
    val = opts.(name);
else
    val = default;
end
end
