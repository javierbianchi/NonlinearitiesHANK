function make_fig4_legend(outBase, fontSize, includeFourth)

here = fileparts(mfilename('fullpath'));
work = fileparts(fileparts(here));
addpath(fullfile(work, 'matlab', 'final-figures-hank'));
if nargin < 1 || isempty(outBase), outBase = fullfile(work, 'output', 'fig4_orders', 'pdf', 'pe_orders_legend'); end
if nargin < 2 || isempty(fontSize), fontSize = 10; end
if nargin < 3, includeFourth = true; end

labels = {'Nonlinear', 'Linear', 'Second-order', 'Third-order', 'Fourth-order', 'Fifth-order'};
colors = {[0.000 0.122 0.361], [0.851 0.325 0.098], [0.000 0.502 0.000], ...
          [0.902 0.624 0.000], [0.000 0.447 0.741], [0.635 0.635 0.635]};
dashes = {[], [5 3], [1 1.2], [6 2 1.5 2], [3 1.5], [8 2 1.5 2 1.5 2]};
widths = [1.8 1.6 2.0 1.8 1.5 1.5]*(376.5/217.2)*(0.49*468/486);
nLines = 4 + logical(includeFourth);
labels = labels(1:nLines); colors = colors(1:nLines); dashes = dashes(1:nLines); widths = widths(1:nLines);
Wpt = 468; Hpt = 21.6;
sampleLen = 20; gap = 3;

fig = FigureCommon.newPaperSizedFigure([6.5 0.3]);
fig.Visible = 'off';
ax = axes(fig, 'Units', 'points', 'Position', [0 0 Wpt Hpt], 'Visible', 'off');
hold(ax, 'on'); xlim(ax, [0 Wpt]); ylim(ax, [0 Hpt]);
y = Hpt/2;
t = gobjects(1, numel(labels)); tw = zeros(1, numel(labels));
for k = 1:numel(labels)
    t(k) = text(ax, 0, y, labels{k}, 'Interpreter', 'latex', 'FontSize', fontSize, ...
        'VerticalAlignment', 'middle', 'HorizontalAlignment', 'left');
    e = t(k).Extent; tw(k) = e(3);
end
entries = sampleLen + gap + tw;
sep = min(18, (Wpt - 8 - sum(entries))/(numel(labels) - 1));
assert(sep >= 6, 'make_fig4_legend: labels do not fit on one line at %g pt', fontSize);
x = (Wpt - sum(entries) - sep*(numel(labels) - 1))/2;
for k = 1:numel(labels)
    patternline(ax, [x; x + sampleLen], [y; y], dashes{k}, colors{k}, widths(k));
    t(k).Position = [x + sampleLen + gap, y, 0];
    x = x + entries(k) + sep;
end
FigureCommon.saveFigure(fig, outBase);
fprintf('%s: font %g pt, separation %.1f pt\n', outBase, fontSize, sep);
close(fig);
end
