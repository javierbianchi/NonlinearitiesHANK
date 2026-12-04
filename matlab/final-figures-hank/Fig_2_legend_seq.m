function Fig_2_legend_seq(ctx, figType, seqs)

if nargin < 1 || isempty(ctx)
    addpath(genpath(fileparts(mfilename('fullpath'))));
    ctx = FigureCommon.makeContext();
end
if nargin < 2 || isempty(figType), figType = 'standalone'; end
ctx = FigureCommon.applyFigureType(ctx, figType);
fontMinipage = ctx.fontMinipage;
ctx.fsLegend = fontMinipage.fsLegend;
if ~isfield(ctx, 'fsLegend') || isempty(ctx.fsLegend)
    ctx.fsLegend = 10.5;
end
markerSizeScale = 1.2;
if isfield(ctx, 'markerSizeScale') && isnumeric(ctx.markerSizeScale) && isscalar(ctx.markerSizeScale) ...
        && isfinite(ctx.markerSizeScale) && ctx.markerSizeScale > 0
    markerSizeScale = double(ctx.markerSizeScale);
end

entries = {
    '--', [0.70 0.00 0.00], 'none', 'Linear';
    '-',  [0.00 0.12 0.36], 'none', 'Nonlinear';
    '-.', [0.00 0.55 0.28], 'none', 'Second-order';
    ':',  [0.45 0.45 0.45], 'none', 'Third-order';
};
nEntries = size(entries, 1);
if nargin < 3 || isempty(seqs), seqs = 1:nEntries; end

lineSpacingScale = 1.15 * 1.1;
paperSize = [2.35, lineSpacingScale * 0.30 * nEntries + 0.30];

for k = 1:nEntries
    if ~ismember(k, seqs), continue; end
    fig = figure('Color', 'w');
    setappdata(fig, 'FigureCommonPaperSize', paperSize);
    ax  = axes(fig);
    hold(ax, 'on');
    ax.Visible = 'off';

    handles = gobjects(k, 1);
    for j = 1:k
        handles(j) = plot(ax, NaN, NaN, ...
            entries{j,1}, ...
            'Color', entries{j,2}, ...
            'Marker', entries{j,3}, ...
            'MarkerFaceColor', entries{j,2}, ...
            'MarkerEdgeColor', entries{j,2}, ...
            'LineWidth', 1.2, ...
            'MarkerSize', 3.6 * markerSizeScale);
    end

    leg = legend(ax, handles, entries(1:k,4), ...
        'Location', 'northwest', ...
        'Orientation', 'vertical', ...
        'Box', 'off', ...
        'FontSize', ctx.fsLegend, ...
        'NumColumns', 1, ...
        'Interpreter', 'latex');
    if isprop(leg, 'ItemTokenSize')
        leg.ItemTokenSize = [26 12];
    end
    FigureCommon.styleLegend(leg, ctx.fsLegend);

    axis(ax, 'off');

    FigureCommon.saveFigure(fig, fullfile(ctx.figOutDir, sprintf('Fig_2_legend_seq%d', k)));
    FigureCommon.maybeClose(fig);
end
end
