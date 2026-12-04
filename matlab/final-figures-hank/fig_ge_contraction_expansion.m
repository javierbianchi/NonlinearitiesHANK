function fig_ge_contraction_expansion(ctx, figType)
if nargin < 1 || isempty(ctx), ctx = FigureCommon.makeContext(); end
if nargin < 2 || isempty(figType), figType = 'double'; end
ctx = FigureCommon.applyFigureType(ctx, figType);
fs = ctx.fontMinipage;

csvPath = fullfile(ctx.resultsDir, 'GE', 'outputs_ge_other_shocks_final', 'final_transfer_hank.csv');
if ~isfile(csvPath)
    warning('Missing signed transfer CSV: %s', csvPath);
    return;
end
d = sortrows(FigureCommon.readCsv(csvPath), 'size_pct');
d = d(abs(d.size_pct) <= 0.035 + 1e-12, :);
x = 100 * d.size_pct(:);
ynl = 100 * d.impact_y_nl(:) ./ d.annual_output_model(:);
ylin = 100 * d.impact_y_lin(:) ./ d.annual_output_model(:);

navy = [0.00 0.12 0.36]; orange = [0.8500 0.3250 0.0980]; grey = [0.45 0.45 0.45];
lw = get(groot, 'defaultLineLineWidth');

fig = FigureCommon.newFigure(); ax = axes(fig); hold(ax, 'on');
xline(ax, 0, '-', 'Color', [0.7 0.7 0.7], 'LineWidth', 0.5, 'HandleVisibility', 'off');
yline(ax, 0, '-', 'Color', [0.7 0.7 0.7], 'LineWidth', 0.5, 'HandleVisibility', 'off');
hN = plot(ax, x, ynl, '-', 'Color', navy, 'LineWidth', lw);
hL = plot(ax, x, ylin, '--', 'Color', orange, 'LineWidth', lw);
localStyle(ax, fs, 'Transfer size $\Delta$ (\% of annual GDP)', 'Output response (in \% of annual GDP)');
xlim(ax, [-3 3]); xticks(ax, -3:1:3);
ylim(ax, [-2 2]); yticks(ax, -2:1:2);
lg = legend(ax, [hN hL], {'Nonlinear', 'Linear'}, 'Location', 'southeast', 'Box', 'off', 'Interpreter', 'latex');
FigureCommon.styleLegend(lg, fs.fsLegend);
FigureCommon.saveFigure(fig, fullfile(ctx.figOutDir, 'ge_contraction_expansion_output'));
FigureCommon.maybeClose(fig);

end

function localStyle(ax, fs, xlab, ylab)
xlabel(ax, xlab, 'Interpreter', 'latex');
ylabel(ax, ylab, 'Interpreter', 'latex');
grid(ax, 'on'); box(ax, 'on');
ax.GridColor = [0.85 0.85 0.85]; ax.GridAlpha = 0.45; ax.Layer = 'top';
ax.TickLabelInterpreter = 'latex';
ax.FontSize = fs.fsAxes; ax.XLabel.FontSize = fs.fsLabel; ax.YLabel.FontSize = fs.fsLabel;
end
