function Figure_1a_coh(ctx, figType, gdp_usd, distWho, groups, binUsd, nShow, showTail, showDist, probCap, xMaxUsd)
if nargin < 10, probCap = []; end
if nargin < 11 || isempty(xMaxUsd), xMaxUsd = 125e3; end
if nargin < 1 || isempty(ctx)
    ctx = FigureCommon.makeContext();
end
if nargin < 2 || isempty(figType), figType = 'double'; end
if nargin < 3 || isempty(gdp_usd), gdp_usd = 21.54e12 / 128.579e6; end
if nargin < 4 || isempty(distWho), distWho = 'median_beta'; end
if nargin < 5 || isempty(groups), groups = 'median_top25'; end
if nargin < 6 || isempty(binUsd), binUsd = 5e3; end
if nargin < 7 || isempty(nShow), nShow = Inf; end
if nargin < 8 || isempty(showTail), showTail = true; end
if nargin < 9 || isempty(showDist), showDist = true; end
if ~showDist, showTail = false; end
ctx = FigureCommon.applyFigureType(ctx, figType);
fsAxes   = ctx.fontMinipage.fsAxes;
fsLegend = ctx.fontMinipage.fsLegend;
fsLabel  = ctx.fontMinipage.fsLabel;

dollars_per_unit = gdp_usd / 4;

panelPath = fullfile(ctx.peMainDir, 'figure1a_coh_mpc_panel_data.csv');
distPath  = fullfile(ctx.peMainDir, 'figure1a_coh_distribution.csv');
if ~isfile(panelPath) || ~isfile(distPath)
    warning('Missing cash-on-hand panel data in %s (run export_figure1a_coh_panel_data.py).', ...
        ctx.peMainDir);
    return;
end
panel = FigureCommon.readCsv(panelPath);
dist  = FigureCommon.readCsv(distPath);
massCol = ['mass_' distWho];
if ~ismember(massCol, dist.Properties.VariableNames)
    warning('Distribution column %s not found in %s.', massCol, distPath);
    return;
end

seriesSpecs = struct( ...
    'median',   {{1, [0.00 0.45 0.70], '-',  4.0, 'Median persistent income'}}, ...
    'top25',    {{2, [1.00 0.50 0.00], '--', 4.0, 'Top-25\% persistent income'}}, ...
    'bottom25', {{3, [0.00 0.62 0.45], '-',  4.0, 'Bottom-25\% persistent income'}}, ...
    'bottom10', {{4, [0.00 0.62 0.45], '-',  4.0, 'Bottom-10\% persistent income'}}, ...
    'top10',    {{5, [1.00 0.50 0.00], '--', 4.0, 'Top-10\% persistent income'}});
names = strsplit(groups, '_');
unknown = names(~isfield(seriesSpecs, names));
if ~isempty(unknown)
    error('Figure_1a_coh: unknown series ''%s'' in groups ''%s''.', unknown{1}, groups);
end
specs = cellfun(@(n) seriesSpecs.(n), names, 'UniformOutput', false);
specs = vertcat(specs{:});
[~, order] = sort(strcmp(specs(:, 3), '--'));
specs = specs(order, :);
if ~all(ismember([specs{:, 1}], panel.series))
    warning('Series for groups ''%s'' missing from %s (rerun export_figure1a_coh_panel_data.py).', ...
        groups, panelPath);
    return;
end
allSpecs = specs;
specs = specs(1:min(nShow, size(specs, 1)), :);

outName = 'Figure_1a_coh';
if ~strcmp(groups, 'median_top25'), outName = [outName '_' groups]; end
if ~strcmp(distWho, 'median_beta'), outName = [outName '_' distWho]; end
if xMaxUsd ~= 125e3, outName = sprintf('%s_x%gk', outName, xMaxUsd / 1e3); end
if binUsd ~= 5e3
    outName = sprintf('%s_bin%sk', outName, strrep(sprintf('%g', binUsd / 1e3), '.', 'p'));
end
if isfinite(nShow), outName = sprintf('%s_seq%d', outName, nShow + 1); end
if ~showDist
    outName = [outName '_nodist'];
elseif ~showTail
    outName = [outName '_notail'];
end

xMax    = xMaxUsd;
mpcYMax = 1.03;

assert(mod(xMax, binUsd) == 0, 'xMax must be a multiple of binUsd.');
fineLo = round(dist.bin_lo * dollars_per_unit);
assert(mod(binUsd, fineLo(2) - fineLo(1)) == 0, ...
    'binUsd must be a multiple of the exported $%g bins.', fineLo(2) - fineLo(1));
[grp, ~, idx] = unique(floor(fineLo / binUsd));
mass    = accumarray(idx, dist.(massCol));
binLo   = grp * binUsd;
binHi   = binLo + binUsd;
inRange = binHi <= xMax + 1e-6;
massTail = sum(mass(~inRange));
probYMax = max(0.10, ceil(1.05 * max([mass(inRange); massTail]) / 0.05) * 0.05);
if ~isempty(probCap), probYMax = probCap; end

fig = FigureCommon.newBodyFigure();
ax  = axes(fig);
hold(ax, 'on');

yyaxis(ax, 'right');
ylim(ax, [0, probYMax]);
yticks(ax, 0:0.05:probYMax);
ax.YColor = [0.15 0.15 0.15];
if ~showDist
    ax.YAxis(2).TickLabelInterpreter = 'tex';
    ax.YAxis(2).TickLabels = strcat('\color{white}', ax.YAxis(2).TickLabels);
end

yyaxis(ax, 'left');
pScale = mpcYMax / probYMax;
cMass  = [0.72 0.72 0.72];
if showDist
    bar(ax, 0.5 * (binLo(inRange) + binHi(inRange)), pScale * mass(inRange), 1.0, ...
        'FaceColor', cMass, 'EdgeColor', [1 1 1], 'LineWidth', 0.6);
end
barW  = 0.025 * xMax;
xTail = xMax + binUsd * [0.5 1.5];
if showTail
    tailBar = min(massTail, probYMax);
    patch(ax, xTail([1 2 2 1]), pScale .* [0 0 tailBar tailBar], cMass, ...
        'EdgeColor', [1 1 1], 'LineWidth', 0.6);

    cNote = [0.40 0.40 0.40];
    text(ax, xTail(1) - 0.3 * barW, 0.12, ...
        sprintf('Prob$(x>$\\$%.0fK$)=%.2f$', xMax / 1e3, massTail), ...
        'Interpreter', 'latex', 'FontSize', 0.85 * fsLegend, 'Color', cNote, ...
        'Rotation', 90, 'HorizontalAlignment', 'left', 'VerticalAlignment', 'bottom');
end

ylim(ax, [0, mpcYMax]);
yticks(ax, [0 0.25 0.50 0.75 1.00]);
ax.YColor = [0.00 0.45 0.70];
ylabel(ax, 'MPC', 'Interpreter', 'latex');

ax.FontSize  = fsAxes;
ax.Box       = 'off';
ax.LineWidth = 1.0;
ax.GridAlpha = 0.18;
grid(ax, 'on');
xlim(ax, [0, xTail(2) + 0.005 * xMax]);
xTickStep = 25e3;
if xMax > 125e3, xTickStep = 50e3; end
xTickVals = 0:xTickStep:xMax;
xticks(ax, xTickVals);
xticklabels(ax, arrayfun(@(v) sprintf('\\$%gK', v/1000), xTickVals, 'UniformOutput', false));
ax.XTickLabelRotation = 0;
xlabel(ax, 'Cash-on-hand $x$', 'Interpreter', 'latex');
ax.YLabel.FontSize = fsLabel;
ax.XLabel.FontSize = fsLabel;
paperLayout = isfield(ctx, 'figure1PaperLayout') && ctx.figure1PaperLayout;
if ~paperLayout
    yyaxis(ax, 'right');
    ylabel(ax, 'Share of households', 'Interpreter', 'latex');
    ax.YLabel.FontSize = fsLabel;
    if ~showDist, ax.YLabel.Color = [1 1 1]; end
    yyaxis(ax, 'left');
end
if paperLayout
    FigureCommon.applyFigure1PaperLayout(fig, ax, 'a');
else
    ax.Position = FigureCommon.figure1PlotBox(fsAxes, fsLabel);
end

for i = 1:size(specs, 1)
    rows = panel.series == specs{i, 1};
    x  = panel.coh(rows) * dollars_per_unit;
    m  = panel.mpc(rows);
    con = panel.constrained(rows) == 1;
    keep = x <= xMax;
    xc = x(con & keep);  mc = m(con & keep);
    xu = x(~con & keep); mu = m(~con & keep);
    if strcmp(specs{i, 3}, '--')
        [xc, mc] = dashedLine(ax, xc, mc, 'end');
        [xu, mu] = dashedLine(ax, xu, mu, 'start');
    end
    plot(ax, [xc; NaN; xu], [mc; NaN; mu], 'Color', specs{i, 2}, ...
        'LineStyle', '-', 'LineWidth', specs{i, 4}, 'DisplayName', specs{i, 5});
end

drawLegend(ax, allSpecs, size(specs, 1), fsLegend, xMax, mpcYMax, cMass, xTail(1), showDist);

FigureCommon.saveFigure(fig, fullfile(ctx.figOutDir, outName));
FigureCommon.maybeClose(fig);
end

function drawLegend(ax, specs, nShown, fsLegend, xMax, yMax, cMass, xRight, showDist)
if nargin < 9, showDist = true; end
units = ax.Units;
ax.Units = 'centimeters';
dx = 1.0 * diff(xlim(ax)) / ax.Position(3);
ax.Units = units;
labels = [{'Distribution'}; specs(:, 5)];
yRows = yMax .* [0.856 0.782 0.708];
xText = 0.332 .* xMax + dx;
hText = gobjects(numel(labels), 1);
for k = 1:numel(labels)
    hText(k) = text(ax, xText, yRows(k), labels{k}, 'Interpreter', 'latex', ...
        'FontSize', fsLegend, 'HorizontalAlignment', 'left', 'VerticalAlignment', 'middle');
end
ext = vertcat(hText.Extent);
shift = max(0, xText + 1.10 * max(ext(:, 3)) - xRight);
for k = 1:numel(hText)
    hText(k).Position(1) = xText - shift;
end
set(hText(nShown + 2:end), 'Visible', 'off');
if ~showDist, set(hText(1), 'Visible', 'off'); end
xLine = xMax .* [0.200 0.320] + dx - shift;
h = 0.027 .* yMax;
if showDist
    patch(ax, xLine([1 2 2 1]), [yRows(1)-h yRows(1)-h yRows(1)+h yRows(1)+h], ...
        cMass, 'EdgeColor', 'none', 'HandleVisibility', 'off');
end
for i = 1:nShown
    xl = xLine(:);  yl = yRows(i+1) * [1; 1];
    if strcmp(specs{i, 3}, '--')
        [xl, yl] = dashedLine(ax, xl, yl, 'start');
    end
    plot(ax, xl, yl, '-', 'Color', specs{i, 2}, ...
        'LineWidth', specs{i, 4}, 'HandleVisibility', 'off');
end
end

function [xd, yd] = dashedLine(ax, x, y, anchor)
dashCm = 0.30;
gapCm  = 0.15;
xd = zeros(0, 1);  yd = zeros(0, 1);
x = x(:);  y = y(:);
if numel(x) < 2, return; end
if strcmp(anchor, 'end'), x = flipud(x); y = flipud(y); end
units = ax.Units;
ax.Units = 'centimeters';
pos = ax.Position;
ax.Units = units;
xl = xlim(ax);  yl = ylim(ax);
s = [0; cumsum(hypot(diff(x) / diff(xl) * pos(3), diff(y) / diff(yl) * pos(4)))];
[s, iu] = unique(s);
x = x(iu);  y = y(iu);
if numel(s) < 2, return; end
for s0 = 0:(dashCm + gapCm):s(end)
    s1 = min(s0 + dashCm, s(end));
    in = s > s0 & s < s1;
    xd = [xd; interp1(s, x, s0); x(in); interp1(s, x, s1); NaN];
    yd = [yd; interp1(s, y, s0); y(in); interp1(s, y, s1); NaN];
end
end
