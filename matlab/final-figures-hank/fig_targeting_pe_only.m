function fig_targeting_pe_only(ctx, figType, shares, opts)
if nargin < 1 || isempty(ctx), ctx = FigureCommon.makeContext(); end
if nargin < 2 || isempty(figType), figType = 'standalone'; end
ctx = FigureCommon.applyFigureType(ctx, figType);
if nargin < 3 || isempty(shares), shares = 0.2; end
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

for share = shares(:).'
    rows = df(abs(df.recipient_share - share) < 1e-9, :);
    if isempty(rows)
        warning('No PE targeting rows for recipient_share = %g', share);
        continue;
    end
    [~, ord] = sort(rows.size_pct);
    rows = rows(ord, :);
    rows = rows(100 .* rows.size_pct <= xMaxPct + 1e-9, :);

    x   = [0; 100 .* rows.size_pct(:)];
    nl  = [0; 100 .* rows.impact_c0_share_annual_gdp_nl(:)];
    lin = [0; 100 .* rows.impact_c0_share_annual_gdp_lin(:)];

    fig = FigureCommon.newBodyFigure();
    ax = axes(fig);
    hold(ax, 'on');

    plot(ax, x, nl,  '-',  'Color', [0.00 0.12 0.36],       'LineWidth', lineWidth, 'DisplayName', 'Nonlinear');
    plot(ax, x, lin, '--', 'Color', [0.8500 0.3250 0.0980], 'LineWidth', lineWidth, 'DisplayName', 'Linear');
    yline(ax, 0, ':', 'Color', [0.45 0.45 0.45], 'HandleVisibility', 'off');

    title(ax, '', 'Interpreter', 'latex');
    xlabel(ax, FigureCommon.standardShockSizeLabelLatex(), 'Interpreter', 'latex');
    ylabel(ax, '$\mathcal{C}_0(\Delta)-\mathcal{C}_0(0)$ (\% of annual GDP)', 'Interpreter', 'latex');
    grid(ax, 'on');
    box(ax, 'on');
    ax.FontSize = ctx.fontMinipage.fsAxes;
    ax.XLabel.FontSize = ctx.fontMinipage.fsLabel;
    ax.YLabel.FontSize = ctx.fontMinipage.fsLabel;
    ax.LineWidth = 1.0;
    ax.Layer = 'top';
    FigureCommon.applyStandardShockXAxis(ax, [0 xMaxPct]);
    if ~isempty(xTicks), xticks(ax, xTicks); end
    FigureCommon.applyRoundedYTicks(ax, 4);
    lg = legend(ax, 'Location', 'northwest', 'Box', 'off');
    FigureCommon.styleLegend(lg, ctx.fontMinipage.fsLegend);

    FigureCommon.saveFigure(fig, fullfile(ctx.figOutDir, ...
        sprintf('targeting_pe_only_%s%s', shareSlug(share), suffix)));
    FigureCommon.maybeClose(fig);
end
end

function lbl = shareLabelLatex(share)
if abs(share - 1.0) < 1e-9
    lbl = 'All households';
else
    lbl = sprintf('Bottom %d\\%%', round(100 * share));
end
end

function slug = shareSlug(share)
if abs(share - 1.0) < 1e-9
    slug = 'all';
else
    slug = sprintf('bottom%d', round(100 * share));
end
end

function val = getOptField(opts, name, default)
if isstruct(opts) && isfield(opts, name) && ~isempty(opts.(name))
    val = opts.(name);
else
    val = default;
end
end
