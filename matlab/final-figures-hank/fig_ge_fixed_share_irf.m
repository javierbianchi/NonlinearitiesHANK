function fig_ge_fixed_share_irf(ctx, csvPath, outPrefix, fontScale)
if nargin < 1 || isempty(ctx)
    ctx = FigureCommon.makeContext();
end
if nargin < 2 || isempty(csvPath)
    csvPath = fullfile(ctx.root, 'results', 'ge_fixed_share', ...
        'ge1_baseline_fixed_share_irf_1pct.csv');
end
if nargin < 3 || isempty(outPrefix), outPrefix = 'GE_Fixed_share_irf'; end
if nargin < 4 || isempty(fontScale), fontScale = 1.5; end
ctx = FigureCommon.applyFigureType(ctx, 'double');
fsAxes   = fontScale * ctx.fontMinipage.fsAxes;
fsLabel  = fontScale * ctx.fontMinipage.fsLabel;
if ~isfile(csvPath)
    warning('Missing fixed-share GE IRF CSV: %s', csvPath);
    return;
end
df = readtable(csvPath);
req = {'quarter', 'Y_lin', 'Y_nl', 'Y_fix', 'r_ante_lin', 'r_ante_nl', 'r_ante_fix', ...
    'pi_lin', 'pi_nl', 'pi_fix'};
missing = req(~ismember(req, df.Properties.VariableNames));
if ~isempty(missing)
    warning('Fixed-share GE IRF CSV is missing columns: %s', strjoin(missing, ', '));
    return;
end

q = df.quarter(:);
maxQuarter = min(max(q), 16);
keepQ = q <= maxQuarter;
q = q(keepQ);
panels = { ...
    'output',    df.Y_nl,      df.Y_lin,      df.Y_fix,      100; ...
    'real_rate', df.r_ante_nl, df.r_ante_lin, df.r_ante_fix, 400; ...
    'inflation', df.pi_nl,     df.pi_lin,     df.pi_fix,     400};

cNL  = [0.00 0.12 0.36];
cLin = [0.8500 0.3250 0.0980];
cFix = [0.580 0.404 0.741];
lw = fontScale * get(groot, 'defaultLineLineWidth');

for i = 1:size(panels, 1)
    fig = FigureCommon.newFigure();
    ax = axes(fig);
    hold(ax, 'on');
    s = panels{i, 5};
    plot(ax, q, s*panels{i, 2}(keepQ), '-',  'Color', cNL,  'LineWidth', lw);
    plot(ax, q, s*panels{i, 4}(keepQ), '-.', 'Color', cFix, 'LineWidth', lw + 0.8*fontScale);
    plot(ax, q, s*panels{i, 3}(keepQ), '--', 'Color', cLin, 'LineWidth', lw);
    yline(ax, 0, ':', 'Color', [0.45 0.45 0.45], 'HandleVisibility', 'off');
    xlim(ax, [0, maxQuarter]);
    ticks = [4 8 12 16];
    xticks(ax, ticks(ticks <= maxQuarter));
    xlabel(ax, 'Quarters', 'FontSize', fsLabel, 'Interpreter', 'latex');
    ylabel(ax, '%', 'FontSize', fsLabel, 'Interpreter', 'none');
    grid(ax, 'on'); ax.GridAlpha = 0.18; ax.FontSize = fsAxes; ax.Box = 'on';
    ax.LineWidth = fontScale; ax.Layer = 'top';
    ax.XLabel.FontSize = 0.85*ax.XLabel.FontSize;
    yl = ylim(ax); span = yl(2) - yl(1);
    if isfinite(span) && span > 0
        ylim(ax, [yl(1) - 0.04*span, yl(2) + 0.04*span]);
    end
    limitYTicks(ax, 3);
    panelPaperSize = getappdata(fig, 'FigureCommonPaperSize');
    FigureCommon.saveFigure(fig, fullfile(ctx.figOutDir, [outPrefix '_' panels{i, 1}]));
    FigureCommon.maybeClose(fig);
end

fig = FigureCommon.newPaperSizedFigure([6.5 0.3]);
ax = axes(fig, 'Position', [0 0 1 1], 'Visible', 'off');
hold(ax, 'on');
legendPaperSize = getappdata(fig, 'FigureCommonPaperSize');
panelTextFraction = 0.32 * 1.1;
legendTextFraction = 1.0;
legendScale = (panelTextFraction / legendTextFraction) * ...
    (legendPaperSize(1) / panelPaperSize(1));
lwLegend = lw * legendScale;
lwFixedLegend = (lw + 0.8*fontScale) * legendScale;
hLin = plot(ax, NaN, NaN, '--', 'Color', cLin, 'LineWidth', lwLegend);
hNL  = plot(ax, NaN, NaN, '-',  'Color', cNL,  'LineWidth', lwLegend);
hFix = plot(ax, NaN, NaN, '-.', 'Color', cFix, 'LineWidth', lwFixedLegend);
lg = legend(ax, [hLin hNL hFix], {'Linear', 'Nonlinear', 'Nonlinear w/ fixed share'}, ...
    'Orientation', 'horizontal', 'Box', 'off', 'Interpreter', 'latex', 'FontSize', 10, ...
    'Units', 'normalized');
lg.ItemTokenSize = [24 18];
lg.Position(1:2) = [(1 - lg.Position(3))/2, (1 - lg.Position(4))/2];
FigureCommon.saveFigure(fig, fullfile(ctx.figOutDir, [outPrefix '_legend']));
scaling = struct('panel_pdf_width_pt', 72*panelPaperSize(1), ...
    'legend_pdf_width_pt', 72*legendPaperSize(1), ...
    'panel_fraction_of_text_width', panelTextFraction, ...
    'legend_fraction_of_text_width', legendTextFraction, ...
    'legend_to_panel_source_scale', legendScale, ...
    'panel_source_strokes_pt', [lw lw (lw + 0.8*fontScale)], ...
    'legend_source_strokes_pt', [lwLegend lwLegend lwFixedLegend]);
fid = fopen(fullfile(ctx.figOutDir, [outPrefix '_legend_scaling.json']), 'w');
assert(fid >= 0, 'Could not write GE legend scaling provenance.');
fprintf(fid, '%s', jsonencode(scaling)); fclose(fid);
FigureCommon.maybeClose(fig);
end

function limitYTicks(ax, nTicks)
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
