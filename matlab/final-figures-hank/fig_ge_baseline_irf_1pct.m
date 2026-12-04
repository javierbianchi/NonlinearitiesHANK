function fig_ge_baseline_irf_1pct(ctx, figType)
if nargin < 1 || isempty(ctx)
    ctx = FigureCommon.makeContext();
end
if nargin < 2 || isempty(figType), figType = 'double'; end
ctx = FigureCommon.applyFigureType(ctx, figType);
fontMinipage = ctx.fontMinipage;
fsAxes   = fontMinipage.fsAxes;
fsLegend = fontMinipage.fsLegend;
fsLabel  = fontMinipage.fsLabel;
csvPath = fullfile(ctx.geScenarioDir, 'ge1_baseline_irf_1pct.csv');
if ~isfile(csvPath)
    warning('Missing GE baseline 1%% IRF CSV: %s', csvPath);
    return;
end

df = readtable(csvPath);
req = { ...
    'quarter', 'Y_lin', 'Y_nl', ...
    'r_ante_lin', 'r_ante_nl', 'pi_lin', 'pi_nl', 'i_lin', 'i_nl'};
missing = req(~ismember(req, df.Properties.VariableNames));
if ~isempty(missing)
    warning('GE baseline 1%% IRF CSV is missing required columns: %s', strjoin(missing, ', '));
    return;
end

q = df.quarter(:);
maxQuarter = min(max(q), 20);

panels = { ...
    'ge_baseline_irf_1pct_output',       df.Y_nl,      df.Y_lin,      '%', 'Output ($\Delta Y_t$)',             100; ...
    'ge_baseline_irf_1pct_real_rate',    df.r_ante_nl, df.r_ante_lin, '%', 'Real Rate ($\Delta r^a_t$)',        400; ...
    'ge_baseline_irf_1pct_inflation',    df.pi_nl,     df.pi_lin,     '%', 'Inflation ($\Delta \pi_{t+1}$)',    400; ...
    'ge_baseline_irf_1pct_nominal_rate', df.i_nl,      df.i_lin,      '%', 'Nominal Rate ($\Delta i_{t,t+1}$)', 400; ...
    };

for i = 1:size(panels, 1)
    fig = FigureCommon.newFigure();
    ax = axes(fig);
    plotPanel(ax, q, panels{i, 2}, panels{i, 3}, panels{i, 4}, panels{i, 5}, ...
        panels{i, 6}, maxQuarter, fsAxes, fsLabel, fsLegend);
    FigureCommon.saveFigure(fig, fullfile(ctx.figOutDir, panels{i, 1}));
    FigureCommon.maybeClose(fig);
end
end

function plotPanel(ax, q, nlRaw, linRaw, ylab, ttl, scale, maxQuarter, fsAxes, fsLabel, fsLegend)
hold(ax, 'on');
lineWidth = get(groot, 'defaultLineLineWidth');
nl = scale .* nlRaw(:);
lin = scale .* linRaw(:);
plot(ax, q, nl, '-', 'Color', [0.00 0.12 0.36], 'LineWidth', lineWidth, 'DisplayName', 'Nonlinear');
if any(isfinite(lin))
    plot(ax, q, lin, '--', 'Color', [0.8500 0.3250 0.0980], 'LineWidth', lineWidth, 'DisplayName', 'Linear');
end
yline(ax, 0, ':', 'Color', [0.45 0.45 0.45], 'HandleVisibility', 'off');
xlim(ax, [0, maxQuarter]);
xlabelTicks = [4 8 12 16];
xticks(ax, xlabelTicks(xlabelTicks <= maxQuarter));
xlabel(ax, 'Quarters', 'FontSize', fsLabel, 'Interpreter', 'latex');
ylabel(ax, ylab, 'FontSize', fsLabel, 'Interpreter', 'none');
title(ax, '', 'Interpreter', 'latex');
grid(ax, 'on'); ax.GridAlpha = 0.18; ax.FontSize = fsAxes; ax.Box = 'on';
ax.LineWidth = 1.0; ax.Layer = 'top';
yl = ylim(ax); span = yl(2) - yl(1);
if isfinite(span) && span > 0
    ylim(ax, [yl(1) - 0.04 * span, yl(2) + 0.04 * span]);
end
limitYTicks(ax, 3);
lg = legend(ax, 'Location', 'best', 'Box', 'off', 'Interpreter', 'none');
FigureCommon.styleLegend(lg, fsLegend);
end

function limitYTicks(ax, nTicks)
if nargin < 2 || isempty(nTicks), nTicks = 3; end
yl = ylim(ax); lo = yl(1); hi = yl(2);
if ~(isfinite(lo) && isfinite(hi)) || hi <= lo, return; end
rawStep = (hi - lo) / nTicks;
mag  = 10^floor(log10(rawStep));
cand = [1, 2, 2.5, 5, 10] * mag;
[~, ix] = min(abs(cand - rawStep));
step = cand(ix);
t0 = ceil(lo / step - 1e-9) * step;
ticks = t0 : step : (hi + 1e-9 * step);
if lo <= 0 && hi >= 0 && ~any(abs(ticks) < step * 1e-6)
    ticks = unique([ticks, 0]);
end
if isempty(ticks), return; end
yticks(ax, ticks);
end
