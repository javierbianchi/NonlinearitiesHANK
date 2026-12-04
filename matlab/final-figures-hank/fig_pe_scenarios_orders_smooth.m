function fig_pe_scenarios_orders_smooth(ctx, figType, opts)
if nargin < 1 || isempty(ctx), ctx = FigureCommon.makeContext(); end
if nargin < 2 || isempty(figType), figType = 'standalone'; end
if nargin < 3 || isempty(opts), opts = struct(); end
ctx = FigureCommon.applyFigureType(ctx, figType);
run = 'smooth_sd0.005_na800';
if isfield(opts, 'run'), run = opts.run; end
ylim2 = [-2 2]; ylim3 = [-2 2];
if isfield(opts, 'ylim2'), ylim2 = opts.ylim2; end
if isfield(opts, 'ylim3'), ylim3 = opts.ylim3; end
xMax = 10;
if isfield(opts, 'xMax'), xMax = opts.xMax; end
suffix = '';
if isfield(opts, 'suffix'), suffix = opts.suffix; end
prefix = 'C0';
if isfield(opts, 'prefix'), prefix = opts.prefix; end
stem = 'lnl_ratio_2b';
if isfield(opts, 'stem'), stem = opts.stem; end
yt2 = []; yt3 = [];
if isfield(opts, 'yticks2'), yt2 = opts.yticks2; end
if isfield(opts, 'yticks3'), yt3 = opts.yticks3; end
exclude = {};
if isfield(opts, 'exclude'), exclude = cellstr(opts.exclude); end
ylab2 = 'Approximation / nonlinear'; ylab3 = ylab2;
if isfield(opts, 'ylab2'), ylab2 = opts.ylab2; end
if isfield(opts, 'ylab3'), ylab3 = opts.ylab3; end

legendCfg = FigureCommon.robustnessLegendConfig();
[~, labels] = FigureCommon.loadPeScenarioDataWithKV(ctx);
keyOf = containers.Map( ...
    {'Baseline', 'No $\beta$ heterog., A/Y=1', 'No $\beta$ heterog., A/Y=4', 'Stochastic $\beta$', ...
     'Finite lives', 'Lower transfers', 'Natural debt limit', 'ARS'}, ...
    {'baseline', 'repA1', 'repA4', 'stochbeta', 'mort', 'halftr', 'ndl', 'ars'});
root = fullfile(ctx.resultsDir, 'PE', 'outputs_pe_smooth_scenarios');
if isfield(opts, 'root'), root = opts.root; end
dfs = cell(1, numel(labels));
have = false(1, numel(labels));
for i = 1:numel(labels)
    lab = FigureCommon.legacyLabelKey(labels{i});
    dfs{i} = table();
    if ~isKey(keyOf, lab) || ismember(keyOf(lab), exclude), continue; end
    p = fullfile(root, keyOf(lab), run, 'responses_by_size.csv');
    if ~isfile(p), warning('missing %s', p); continue; end
    methodFile = fullfile(fileparts(p), 'derivative_method.json');
    assert(isfile(methodFile), 'Export exact-knot E.6 inputs before plotting: %s', p);
    method = jsondecode(fileread(methodFile));
    assert(strcmp(method.derivative_method, 'exact_knot'), ...
        'E.6 requires exact-knot derivatives: %s', p);
    d = FigureCommon.readCsv(p);
    d = d(100 * d.size_pct <= xMax + 1e-9, :);
    x = [0; 100 * d.size_pct(:)];
    need = strcat(prefix, {'_nl', '_2nd', '_3rd'});
    if ~all(ismember(need, d.Properties.VariableNames))
        warning('%s lacks the %s_* columns (rerun pe_smooth_scenarios.py).', p, prefix);
        continue;
    end
    dfs{i} = table(x, [1; d.(need{1})(:)], [1; d.(need{2})(:)], [1; d.(need{3})(:)], ...
        'VariableNames', {'x_pct', 'nl', 'num2', 'num3'});
    have(i) = true;
end

panels = {'num2', [stem '_2nd' suffix], ylim2, yt2, ylab2; 'num3', [stem '_3rd' suffix], ylim3, yt3, ylab3};
for k = 1:size(panels, 1)
    fig = FigureCommon.newFigure();
    ax = axes(fig); hold(ax, 'on');
    yline(ax, 1, ':', 'Color', [0.45 0.45 0.45], 'HandleVisibility', 'off');
    FigureCommon.plotRatioComparisonSeries(ax, dfs, labels, panels{k, 1}, 'nl', ...
        [2 ctx.markerTargets], get(groot, 'defaultLineLineWidth'), ...
        legendCfg.peMarkerScale, legendCfg.peAltMarkerScale);
    FigureCommon.formatAxes(ax, '', FigureCommon.standardShockSizeLabel(), panels{k, 5});
    xlim(ax, [0 xMax]);
    if isfield(ctx, 'shockXTicks') && xMax == 10, xticks(ax, ctx.shockXTicks); end
    yl = panels{k, 3};
    ylim(ax, yl);
    if isempty(panels{k, 4})
        yticks(ax, ceil(yl(1)):1:floor(yl(2)));
    else
        yticks(ax, panels{k, 4});
    end
    ax.FontSize = ctx.fsAxes; ax.XLabel.FontSize = ctx.fsLabel; ax.YLabel.FontSize = ctx.fsLabel;
    FigureCommon.drawAxesFrame(ax, legendCfg.axesFrameLineWidth);
    FigureCommon.saveFigure(fig, fullfile(ctx.figOutDir, panels{k, 2}));
    FigureCommon.maybeClose(fig);
end

styleSet = struct();
styleSet.colors  = FigureCommon.comparisonColors(numel(labels));
styleSet.styles  = FigureCommon.comparisonLinestyles(numel(labels));
styleSet.markers = FigureCommon.comparisonMarkersFor(labels);
styleSet.markerScales = legendCfg.peAltMarkerScale .* ones(1, numel(labels));
styleSet.markerScales(strcmpi(strtrim(labels), 'Baseline')) = 1.0;
for j = 1:numel(labels)
    [styleSet.colors(j, :), styleSet.styles{j}] = FigureCommon.applyLabelStyleOverrides( ...
        labels{j}, styleSet.colors(j, :), styleSet.styles{j});
end
styleSet.colors = styleSet.colors(have, :);
styleSet.styles = styleSet.styles(have);
styleSet.markers = styleSet.markers(have);
styleSet.markerScales = styleSet.markerScales(have);
legendH = fullfile(ctx.figOutDir, [stem '_legend_h' suffix]);
FigureCommon.saveComparisonLegend(labels(have), legendH, ...
    4, legendCfg.canvasScale, [], legendCfg.fontScale, legendCfg.lineSpacing, [], ...
    legendCfg.extraRowCm, styleSet, legendCfg.peMarkerScale);
pdfcrop_gs([legendH '.pdf'], [legendH '_cropped.pdf'], [30 15 30 15]);
delete([legendH '.pdf']);
end
