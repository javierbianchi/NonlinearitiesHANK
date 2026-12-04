function make_fd_exact_figure(show)

if nargin < 1, show = false; end
here = fileparts(mfilename('fullpath'));
work = fileparts(fileparts(here));
addpath(fullfile(work, 'matlab', 'final-figures-hank'));
dataDir = fullfile(work, 'output', 'fd_exact');
outDir = fullfile(dataDir, 'pdf');
if ~isfolder(outDir), mkdir(outDir); end

ctx = FigureCommon.makeContext();
ctx = FigureCommon.applyFigureType(ctx, 'double');
fd = readtable(fullfile(dataDir, 'derivatives_by_step_kv.csv'));
fd = sortrows(fd(strcmp(fd.object, 'C0'), :), 'h_annual_gdp');
pub = jsondecode(fileread(fullfile(work, 'inputs', 'figure_layout', 'fd_exact_axes.json')));

plotFd(ctx, fd, 'fd2_richardson', 'analytic2', 'knot2', '$\mathcal{C}_0''''(0)$', ...
    [-5.5 -2.5], fullfile(outDir, 'nr_fd_second'), 'southwest', pub.nr_fd_second.axes_pt, show);
plotFd(ctx, fd, 'fd3', 'analytic3', 'knot3', '$\mathcal{C}_0''''''(0)$', ...
    [-2000 0], fullfile(outDir, 'nr_fd_third'), 'northwest', pub.nr_fd_third.axes_pt, show);
end


function plotFd(ctx, fd, fdCol, recCol, knotCol, ylab, yl, outBase, legLoc, axesPt, show)
fig = FigureCommon.newFigure();
if ~show, fig.Visible = 'off'; end
ax = axes(fig); hold(ax, 'on');
h(1) = plot(ax, fd.h_annual_gdp, fd.(fdCol), '-', 'Color', [0.00 0.12 0.36], ...
    'LineWidth', 2.4, 'Marker', 'o', 'MarkerSize', 8, 'MarkerFaceColor', [0.00 0.12 0.36]);
h(3) = yline(ax, fd.(recCol)(1), '--', 'Color', [0.85 0.325 0.098], 'LineWidth', 2.4);
h(2) = yline(ax, fd.(knotCol)(1), ':', 'Color', [0.00 0.55 0.25], 'LineWidth', 2.8);
ax.XScale = 'log';
xlim(ax, [8e-6 1.2e-2]); xticks(ax, [1e-5 1e-4 1e-3 1e-2]);
ax.XMinorTick = 'off'; ax.XMinorGrid = 'off';
ylim(ax, yl);

fs = ctx.fontMinipage;
xlabel(ax, 'Step $h$ (fraction of annual GDP)', 'Interpreter', 'latex', 'FontSize', fs.fsLabel);
ylabel(ax, ylab, 'Interpreter', 'latex', 'FontSize', fs.fsLabel);
grid(ax, 'on'); box(ax, 'on');
ax.FontSize = fs.fsAxes; ax.XLabel.FontSize = fs.fsLabel; ax.YLabel.FontSize = fs.fsLabel;
ax.GridColor = [0.85 0.85 0.85]; ax.GridAlpha = 0.45; ax.Layer = 'top';
lg = legend(ax, h, {'Finite difference', 'Exact', 'Recursion'}, ...
    'Location', legLoc, 'Box', 'off', 'Interpreter', 'latex', 'FontSize', fs.fsLegend);
FigureCommon.styleLegend(lg, fs.fsLegend);

set(fig, 'Renderer', 'painters');
set(ax, 'LineWidth', 0.75, 'TickDir', 'out', 'Box', 'on', 'Layer', 'top', ...
    'XColor', [0.15 0.15 0.15], 'YColor', [0.15 0.15 0.15]);
drawnow;
ax.PositionConstraint = 'innerposition';
ax.Units = 'points'; ax.Position = axesPt(:)'; posPt = ax.Position; ax.Units = 'normalized';
fprintf('%s: axes [%.2f %.2f %.2f %.2f] pt (published [%.2f %.2f %.2f %.2f])\n', outBase, posPt, axesPt);
before = ax.Position;
FigureCommon.saveFigure(fig, outBase);
if max(abs(ax.Position - before)) > 1e-9
    warning('make_fd_exact_figure: axes moved during export (%s)', outBase);
end
if ~show, close(fig); end
end
