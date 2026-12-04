function make_fig4_orders(show, dataDir, outDir, ylimFull, yticksFull, showYLabel, legendInPanel, fourthOrderDataDir, panels)

if nargin < 1, show = false; end
if nargin < 4 || isempty(ylimFull), ylimFull = [-0.5 3.555945558539686]; end
if nargin < 5 || isempty(yticksFull), yticksFull = 0:3; end
if nargin < 6, showYLabel = false; end
if nargin < 7, legendInPanel = true; end
if nargin < 9 || isempty(panels), panels = {'full', 'narrow1'}; end
if ischar(panels) || isstring(panels), panels = cellstr(panels); end
assert(iscell(panels) && all(ismember(panels, {'full', 'narrow1'})), 'Unknown Figure4 panel.');
panels = panels(:)';
here = fileparts(mfilename('fullpath'));
work = fileparts(fileparts(here));
addpath(fullfile(work, 'matlab', 'final-figures-hank'));
if nargin < 2 || isempty(dataDir), dataDir = fullfile(work, 'output', 'fig4_orders'); end
if nargin < 8 || isempty(fourthOrderDataDir), fourthOrderDataDir = fullfile(dataDir, 'fourth_na10000'); end
pubDir = fullfile(work, 'inputs', 'figure_layout', 'taylor_panels');
if nargin < 3 || isempty(outDir), outDir = fullfile(dataDir, 'pdf'); end
if ~isfolder(outDir), mkdir(outDir); end

ctx = FigureCommon.makeContext();
ctx = FigureCommon.applyFigureType(ctx, 'double');
for panel = panels
    p = panel{1};
    C = jsondecode(fileread(fullfile(dataDir, ['curves_' p '.json'])));
    assert(isfield(C, 'meta') && C.meta.n_a == 800, ...
        'Figure baseline must use 800-node exports from prepare_mixed_grid_orders.py.');
    C.series_sources = struct('nonlinear', C.meta, 'linear', C.meta, 'second', C.meta, 'third', C.meta);
    fourthFile = fullfile(fourthOrderDataDir, ['curves_' p '.json']);
    C.fourth_order_pending = ~isfile(fourthFile);
    if ~C.fourth_order_pending
        F = jsondecode(fileread(fourthFile));
        assert(F.meta.n_a == 10000, 'Fourth-order source must use exactly 10000 nodes.');
        assert(abs(F.meta.sigma - C.meta.sigma) < 1e-14, 'Fourth-order noise differs from baseline.');
        assert(strcmp(F.meta.economic_inputs_sha256, C.meta.economic_inputs_sha256), ...
            'Fourth-order calibration differs from the frozen baseline.');
        assert(strcmp(F.meta.derivative_method, 'knot'), 'Fourth-order derivatives must be knot derivatives.');
        C.series.fourth = F.series.fourth;
        C.series_sources.fourth = F.meta;
        fprintf('[mixed-grid] %s: nonlinear/linear/second/third n_a=800; fourth n_a=10000\n', p);
    else
        if isfield(C.series, 'fourth'), C.series = rmfield(C.series, 'fourth'); end
        fprintf('[mixed-grid] %s: n_a=800 curves; matched fourth-order n_a=10000 PENDING\n', p);
    end
    J = jsondecode(fileread(fullfile(pubDir, ['pe_orders_second_third_' p '.json'])));
    yl = J.ylim(:)'; yt = [];
    if strcmp(p, 'full') && ~isempty(ylimFull)
        yl = ylimFull; yt = yticksFull;
    elseif strcmp(p, 'narrow1')
        yl = [-0.5 0.4]; yt = [0 0.2 0.4];
    end
    fid = fopen(fullfile(outDir, ['pe_orders_second_third_' p '_sources.json']), 'w');
    assert(fid >= 0, 'Cannot write figure source audit.');
    fprintf(fid, '%s', jsonencode(struct('series_sources', C.series_sources, ...
        'fourth_order_pending', C.fourth_order_pending, 'panel', p, ...
        'axes', struct('xlim', [0 J.xmax], 'ylim', yl, 'explicit_yticks', yt, 'axes_pt', J.axes_pt), ...
        'show_y_label', showYLabel, 'legend_in_panel', strcmp(p, 'full') && legendInPanel)));
    fclose(fid);
    drawPanel(ctx, C, J, strcmp(p, 'full') && legendInPanel, fullfile(outDir, ['pe_orders_second_third_' p]), ...
        show, yl, yt, showYLabel);
end
end


function drawPanel(ctx, C, J, withLegend, outBase, show, yl, yt, showYLabel)
REF_AXES_W = 217.2;
names  = {'nonlinear', 'linear', 'second', 'third', 'fourth', 'fifth'};
labels = {'Nonlinear', 'Linear', 'Second-order', 'Third-order', 'Fourth-order', 'Fifth-order'};
colors = {[0.000 0.122 0.361], [0.851 0.325 0.098], [0.000 0.502 0.000], ...
          [0.902 0.624 0.000], [0.000 0.447 0.741], [0.635 0.635 0.635]};
dashes = {[], [5 3], [1 1.2], [6 2 1.5 2], [3 1.5], [8 2 1.5 2 1.5 2]};
widths = [1.8 1.6 2.0 1.8 1.5 1.5];
keep = cellfun(@(name) isfield(C.series, name), names(1:5));
names = names(keep); labels = labels(keep); colors = colors(keep);
dashes = dashes(keep); widths = widths(keep);
nLines = numel(names);
names = names(1:nLines); labels = labels(1:nLines); colors = colors(1:nLines);
dashes = dashes(1:nLines); widths = widths(1:nLines);
order  = 1:nLines;
drawOrder = nLines:-1:1;

fig = FigureCommon.newFigure();
if ~show, fig.Visible = 'off'; end
ax = axes(fig); hold(ax, 'on');
hDummy = gobjects(1, numel(order));
for k = order
    hDummy(k) = plot(ax, NaN, NaN, 'LineStyle', 'none', 'Marker', 'none', 'DisplayName', labels{k});
end
yline(ax, 0, ':', 'Color', [0.6 0.6 0.6], 'HandleVisibility', 'off');
xmax = J.xmax;
xlim(ax, [0 xmax]); ylim(ax, yl);
if ~isempty(yt), yticks(ax, yt); end
fsAx = ctx.fsAxes; fsLab = ctx.fsLabel; fsLeg = ctx.fsLegend;
xlabel(ax, 'Transfer shock (\% of annual GDP)', 'Interpreter', 'latex', 'FontSize', fsLab);
ylabel(ax, '$\Delta C_0$ (\% of avg.\ annual income)', 'Interpreter', 'latex', 'FontSize', fsLab);
ax.YLabel.Visible = 'off';
grid(ax, 'on'); box(ax, 'on'); ax.Layer = 'top';
ax.FontSize = fsAx;
if showYLabel
    ylabel(ax, '$\mathcal{C}_0(\Delta)-\mathcal{C}_0(0)$ (\% of annual GDP)', 'Interpreter', 'latex', ...
        'FontSize', 0.85*fsLab);
    ax.YLabel.Visible = 'on';
end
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
fprintf('%s: axes [%.1f %.1f %.1f %.1f] pt (published [%.1f %.1f %.1f %.1f])\n', outBase, posPt, J.axes_pt);

for k = drawOrder
    S = C.series.(names{k});
    patternline(ax, S.x, S.y, dashes{k}, colors{k}, widths(k)*scale, 'HandleVisibility', 'off');
end
if C.fourth_order_pending
    text(ax, 0.98, 0.98, 'Fourth-order pending (n_a=10,000)', ...
        'Units', 'normalized', 'HorizontalAlignment', 'right', 'VerticalAlignment', 'top', ...
        'FontSize', 0.7*fsLeg, 'Color', [0.4 0.4 0.4], 'Interpreter', 'none');
end
if withLegend
    pub = {'nonlinear', 'linear', 'second', 'third'};
    ic = cell(1, nLines);
    for k = 1:4, ic{k} = J.series.(pub{k}).icon_pt; end
    step = ic{1}(1, 2) - ic{2}(1, 2);
    for k = 5:nLines, ic{k} = ic{4} - [0 (k-4)*step; 0 (k-4)*step]; end
    for k = 1:nLines
        xd = (ic{k}(:, 1) - posPt(1))/posPt(3)*xmax;
        yd = yl(1) + (ic{k}(:, 2) - posPt(2))/posPt(4)*diff(yl);
        patternline(ax, xd, yd, dashes{k}, colors{k}, widths(k)*scale, 'HandleVisibility', 'off');
    end
end
before = ax.Position;
FigureCommon.saveFigure(fig, outBase);
if max(abs(ax.Position - before)) > 1e-9
    warning('make_fig4_orders: axes moved during export (%s)', outBase);
end
if ~show, close(fig); end
end
