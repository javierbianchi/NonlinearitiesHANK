function fig_pe_extensive_intensive_matlab(ctx, figType, lam)
if nargin < 1 || isempty(ctx), ctx = FigureCommon.makeContext(); end
if nargin < 2 || isempty(figType), figType = 'standalone'; end
ctx = FigureCommon.applyFigureType(ctx, figType);
shockXLim = [0 10];
if isfield(ctx, 'shockXLim') && isnumeric(ctx.shockXLim) && numel(ctx.shockXLim) == 2
    shockXLim = double(ctx.shockXLim(:)).';
end
ctx.shockXLim = shockXLim;
if nargin < 3 || isempty(lam), lam = 4.0; end

csvPath = fullfile(ctx.peMainDir, 'transfer_second_order_share_approx.csv');
if ~isfile(csvPath)
    warning(['fig_pe_extensive_intensive_matlab: missing CSV %s ' ...
        '(run fig_pe_second_order_exports first).'], csvPath);
    return;
end
df = FigureCommon.readCsv(csvPath);
req = {'shock_pct', 'impact_nonlinear', 'impact_linear_ad2nd', 'impact_seminonlinear'};
missing = req(~ismember(req, df.Properties.VariableNames));
if ~isempty(missing)
    warning('fig_pe_extensive_intensive_matlab: CSV missing columns: %s', strjoin(missing, ', '));
    return;
end

[x, ord] = sort(df.shock_pct(:));
pc  = 100.0 / lam;
nl   = pc * df.impact_nonlinear(ord);
lin  = pc * df.impact_linear_ad2nd(ord);
semi = pc * df.impact_seminonlinear(ord);
visible = x >= shockXLim(1) - 1e-9 & x <= shockXLim(2) + 1e-9;
x    = x(visible);
nl   = nl(visible);
lin  = lin(visible);
semi = semi(visible);

cLin  = [0.70 0.00 0.00];
cSemi = [0.580 0.404 0.741];
cNL   = [0.00 0.12 0.36];
cCurv = [1.000 0.498 0.055];
cShare = [0.122 0.467 0.706];
lw    = 2.4;
fontCfg = ctx.fontMinipage;
fs = struct('ax', fontCfg.fsAxes, 'lab', fontCfg.fsLabel, ...
    'leg', fontCfg.fsLegend);

colorSpec = struct('lin', cLin, 'mid', cSemi, 'nl', cNL, ...
    'curv', cCurv, 'share', cShare);

semiLabel = 'Fixed constrained share $+$ nonlinear unconstrained';
if strcmpi(figType, 'double')
    upperSemi = struct('color', cCurv, 'alpha', 0.25, ...
        'text', {{'Gap due to', 'consumption curvature'}}, 'textColor', 0.72*cCurv, ...
        'bold', false, 'interp', 'latex', 'textPos', [5.0 3.85], ...
        'arrowStart', [6.0 3.35], 'arrowTargetX', 7.0);
    lowerSemi = struct('color', cShare, 'alpha', 0.22, ...
        'text', {{'Gap due to change in', 'constrained share'}}, 'textColor', 0.70*cShare, ...
        'bold', false, 'interp', 'latex', 'textPos', [7.2 0.3], 'inside', false, ...
        'arrowStart', [8.6 0.85], 'arrowTargetX', 9.1);
else
    upperSemi = struct('color', cCurv, 'alpha', 0.25, ...
        'text', {{'Gap due to', 'consumption curvature'}}, 'textColor', 0.72*cCurv, ...
        'bold', false, 'interp', 'latex', 'textPos', [5.07 3.62], ...
        'arrowStart', [5.73 3.35], 'arrowTargetX', 6.87);
    lowerSemi = struct('color', cShare, 'alpha', 0.22, ...
        'text', {{'Gap due to change in', 'constrained share'}}, 'textColor', 0.70*cShare, ...
        'bold', false, 'interp', 'latex', 'textPos', [8.3 NaN], 'inside', true, ...
        'arrowStart', [], 'arrowTargetX', []);
end
localSaveDecomp(ctx, 'extensive_vs_intensive_margin_fixedshare', x, lin, semi, nl, ...
    semiLabel, upperSemi, lowerSemi, colorSpec, fs, lw);
end


function localSaveDecomp(ctx, stem, x, lin, mid, nl, midLabel, upper, lower, c, fs, lw)
fig = FigureCommon.newFigure();
ax = axes(fig);
hold(ax, 'on');

fill(ax, [x; flipud(x)], [lin; flipud(mid)], upper.color, ...
    'FaceAlpha', upper.alpha, 'EdgeColor', 'none', 'HandleVisibility', 'off');
fill(ax, [x; flipud(x)], [mid; flipud(nl)], lower.color, ...
    'FaceAlpha', lower.alpha, 'EdgeColor', 'none', 'HandleVisibility', 'off');

plot(ax, x, lin, '--', 'Color', c.lin, 'LineWidth', lw,       'DisplayName', 'Linear');
plot(ax, x, mid, '-.', 'Color', c.mid, 'LineWidth', lw + 0.3, ...
     'HandleVisibility', 'off');
plot(ax, x, nl,  '-',  'Color', c.nl,  'LineWidth', lw + 0.6, 'DisplayName', 'Nonlinear');
yline(ax, 0, ':', 'Color', [0.6 0.6 0.6], 'HandleVisibility', 'off');

FigureCommon.applyStandardShockXAxis(ax, ctx.shockXLim);
ylim(ax, [-1.0 5.0]);
xlabel(ax, 'Transfer shock (\% of annual GDP)', 'Interpreter', 'latex', 'FontSize', fs.lab);
ylabel(ax, '\%', 'Interpreter', 'latex', 'FontSize', fs.lab);
grid(ax, 'on'); box(ax, 'on'); ax.Layer = 'top';
ax.FontSize = fs.ax;
lg = legend(ax, 'Location', 'northwest', 'Box', 'off', 'Interpreter', 'latex', 'FontSize', fs.leg);
FigureCommon.styleLegend(lg, fs.leg);

localAnnotate(ax, x, lin, mid, upper, fs);
localAnnotate(ax, x, mid, nl,  lower, fs);

FigureCommon.drawAxesFrame(ax, 0.75);

outBase = fullfile(ctx.figOutDir, stem);
FigureCommon.saveFigure(fig, outBase);
FigureCommon.maybeClose(fig);
end


function localAnnotate(ax, x, yTop, yBot, band, fs)
if band.bold, weight = 'bold'; else, weight = 'normal'; end
if isfield(band, 'inside') && band.inside
    x0 = band.textPos(1);
    y0 = 0.5 * (interp1(x, yTop, x0, 'linear') + interp1(x, yBot, x0, 'linear'));
    text(ax, x0, y0, band.text, 'Color', band.textColor, 'FontSize', fs.leg, 'FontWeight', weight, ...
        'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', 'Interpreter', band.interp);
    return;
end
text(ax, band.textPos(1), band.textPos(2), band.text, ...
    'Color', band.textColor, 'FontSize', fs.leg, 'FontWeight', weight, ...
    'HorizontalAlignment', 'center', 'Interpreter', band.interp);
xt = band.arrowTargetX;
frac = 0.5;
if isfield(band, 'arrowTargetFrac') && ~isempty(band.arrowTargetFrac)
    frac = band.arrowTargetFrac;
end
yt = frac * interp1(x, yTop, xt, 'linear') + (1 - frac) * interp1(x, yBot, xt, 'linear');
quiver(ax, band.arrowStart(1), band.arrowStart(2), ...
    xt - band.arrowStart(1), yt - band.arrowStart(2), 0, ...
    'Color', band.textColor, 'LineWidth', 1.5, 'MaxHeadSize', 0.35, ...
    'HandleVisibility', 'off');
end
