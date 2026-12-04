function make_orders5_appendix(cases, show, panels, dataDir, outDir, stemPrefix)

if nargin < 1 || isempty(cases), cases = {'sd0.075', 'na3200'}; end
if nargin < 2, show = false; end
if nargin < 3 || isempty(panels), panels = {'full', 'narrow1'}; end
here = fileparts(mfilename('fullpath'));
work = fileparts(fileparts(here));
addpath(fullfile(work, 'matlab', 'final-figures-hank'));
if nargin < 4 || isempty(dataDir), dataDir = fullfile(work, 'output', 'fig4_variants'); end
pubDir = fullfile(work, 'inputs', 'figure_layout', 'taylor_panels');
if nargin < 5 || isempty(outDir), outDir = fullfile(dataDir, 'pdf'); end
if nargin < 6 || isempty(stemPrefix), stemPrefix = 'orders5'; end
if ~isfolder(outDir), mkdir(outDir); end
ctx = FigureCommon.makeContext();
ctx = FigureCommon.applyFigureType(ctx, 'double');
for c = 1:numel(cases)
    for panel = panels
        p = panel{1};
        C = jsondecode(fileread(fullfile(dataDir, cases{c}, ['curves_' p '.json'])));
        J = jsondecode(fileread(fullfile(pubDir, ['pe_orders_second_third_' p '.json'])));
        stem = strrep([stemPrefix '_' cases{c} '_' strrep(p, 'narrow1', 'narrow')], '.', 'p');
        drawPanel(ctx, C, J, strcmp(p, 'full'), fullfile(outDir, stem), show);
    end
end
end


function drawPanel(ctx, C, J, withLegend, outBase, show)
REF_AXES_W = 217.2;
names  = {'nonlinear', 'linear', 'second', 'third', 'fourth', 'fifth'};
labels = {'Nonlinear', 'Linear', 'Second-order', 'Third-order', 'Fourth-order', 'Fifth-order'};
colors = {[0.000 0.122 0.361], [0.851 0.325 0.098], [0.000 0.502 0.000], ...
          [0.902 0.624 0.000], [0.000 0.447 0.741], [0.635 0.635 0.635]};
dashes = {[], [5 3], [1 1.2], [6 2 1.5 2], [3 1.5], [8 2 1.5 2 1.5 2]};
widths = [1.8 1.6 2.0 1.8 1.5 1.5];
nLines = 5;
names = names(1:nLines); labels = labels(1:nLines); colors = colors(1:nLines);
dashes = dashes(1:nLines); widths = widths(1:nLines);

fig = FigureCommon.newFigure();
if ~show, fig.Visible = 'off'; end
ax = axes(fig); hold(ax, 'on');
hDummy = gobjects(1, nLines);
for k = 1:nLines
    hDummy(k) = plot(ax, NaN, NaN, 'LineStyle', 'none', 'Marker', 'none', 'DisplayName', labels{k});
end
yline(ax, 0, ':', 'Color', [0.6 0.6 0.6], 'HandleVisibility', 'off');
xmax = J.xmax;
xlim(ax, [0 xmax]); ylim(ax, J.ylim(:)');
fsAx = ctx.fsAxes; fsLab = ctx.fsLabel; fsLeg = ctx.fsLegend;
xlabel(ax, 'Transfer shock (\% of annual GDP)', 'Interpreter', 'latex', 'FontSize', fsLab);
ylabel(ax, '$\mathcal{C}_0(\Delta)-\mathcal{C}_0(0)$ (\% of annual GDP)', 'Interpreter', 'latex', ...
    'FontSize', 0.85*fsLab);
grid(ax, 'on'); box(ax, 'on'); ax.Layer = 'top';
ax.FontSize = fsAx;
ax.YLabel.FontSize = 0.85*fsLab;
if withLegend
    lg = legend(ax, hDummy, labels, 'Location', 'northwest', 'Box', 'off', 'FontSize', fsLeg);
    FigureCommon.styleLegend(lg, fsLeg);
end
set(fig, 'Renderer', 'painters');
set(ax, 'LineWidth', 0.75, 'TickDir', 'out', 'Box', 'on', 'Layer', 'top', ...
    'XColor', [0.15 0.15 0.15], 'YColor', [0.15 0.15 0.15]);
drawnow;
ax.PositionConstraint = 'innerposition';
ax.Units = 'points'; ax.Position = J.axes_pt(:)'; posPt = ax.Position; ax.Units = 'normalized';
scale = posPt(3)/REF_AXES_W;
for k = nLines:-1:1
    S = C.series.(names{k});
    patternline(ax, S.x, S.y, dashes{k}, colors{k}, widths(k)*scale, 'HandleVisibility', 'off');
end
if withLegend
    pub = {'nonlinear', 'linear', 'second', 'third'};
    ic = cell(1, nLines);
    for k = 1:4, ic{k} = J.series.(pub{k}).icon_pt; end
    step = ic{1}(1, 2) - ic{2}(1, 2);
    for k = 5:nLines, ic{k} = ic{4} - [0 (k-4)*step; 0 (k-4)*step]; end
    for k = 1:nLines
        xd = (ic{k}(:, 1) - posPt(1))/posPt(3)*xmax;
        yd = J.ylim(1) + (ic{k}(:, 2) - posPt(2))/posPt(4)*diff(J.ylim);
        patternline(ax, xd, yd, dashes{k}, colors{k}, widths(k)*scale, 'HandleVisibility', 'off');
    end
end
before = ax.Position;
FigureCommon.saveFigure(fig, outBase);
if max(abs(ax.Position - before)) > 1e-9
    warning('make_orders5_appendix: axes moved during export (%s)', outBase);
end
if ~show, close(fig); end
end
