function make_shocks_legend_2x3(show)

if nargin < 1, show = false; end
here = fileparts(mfilename('fullpath'));
work = fileparts(fileparts(here));
addpath(fullfile(work, 'matlab', 'final-figures-hank'));
outDir = fullfile(work, 'output', 'nonlinearities_fig');
if ~isfolder(outDir), mkdir(outDir); end
ctx = FigureCommon.makeContext();
ctx = FigureCommon.applyFigureType(ctx, 'double');

fig = FigureCommon.newPaperSizedFigure([12 3]);
if ~show, fig.Visible = 'off'; end
ax = axes(fig, 'Position', [0 0 1 1], 'Visible', 'off'); hold(ax, 'on');
h = gobjects(1, 6);
h(1) = plot(ax, NaN, NaN, '-', 'Color', [0 .12 .36], 'LineWidth', 3.2, 'DisplayName', 'Transfer');
h(2) = plot(ax, NaN, NaN, '--^', 'Color', [.85 .325 .098], 'LineWidth', 2.2, 'MarkerFaceColor', 'white', ...
    'MarkerSize', 6, 'DisplayName', 'Announcement');
h(3) = plot(ax, NaN, NaN, ':', 'Color', [.494 .184 .556], 'LineWidth', 2.2, 'DisplayName', 'Labor-tax cut');
h(4) = plot(ax, NaN, NaN, '--', 'Color', [.929 .694 .125], 'LineWidth', 2.2, 'DisplayName', 'TFP');
h(5) = plot(ax, NaN, NaN, '--', 'Color', [.33 .33 .33], 'LineWidth', 2.2, 'DisplayName', 'Monetary');
h(6) = plot(ax, NaN, NaN, '-.', 'Color', [0 .60 .80], 'LineWidth', 2.2, 'DisplayName', 'Discount factor');

lg = legend(ax, h, 'NumColumns', 3, 'Orientation', 'horizontal', 'Interpreter', 'latex', ...
    'Box', 'off', 'FontSize', ctx.fsAxes);
lg.ItemTokenSize = [36 18];
drawnow;
lg.Units = 'inches';
sz = lg.Position(3:4);
margin = 0.05;
canvas = [696 64] / 72;
fig.Position(3:4) = canvas;
setappdata(fig, 'FigureCommonPaperSize', canvas);
lg.Position = [(canvas-sz)/2 sz];
fprintf('legend %.3f x %.3f in (published 2-column legend: 6.75 x 1.444 in)\n', canvas);
FigureCommon.saveFigure(fig, fullfile(outDir, 'ge_shocks_combined_double_legend_2x3'));
if ~show, close(fig); end
end
