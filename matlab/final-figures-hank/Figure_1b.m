function Figure_1b(ctx, figType, nLines)
if nargin < 1 || isempty(ctx)
    ctx = FigureCommon.makeContext();
end
if nargin < 2 || isempty(figType), figType = 'double'; end
if nargin < 3 || isempty(nLines), nLines = Inf; end
ctx = FigureCommon.applyFigureType(ctx, figType);
fontMinipage = ctx.fontMinipage;
fsAxes   = fontMinipage.fsAxes;
fsLegend = fontMinipage.fsLegend;
FS_plot  = fontMinipage.FS_plot;
fsLabel  = fontMinipage.fsLabel;

req = {'bin_left', 'bin_right', 'share'};

margPath = fullfile(ctx.peMainDir, 'mpc_hist_marginal_bins.csv');
thouPath = fullfile(ctx.peMainDir, 'mpc_hist_thousand_bins.csv');
fallback = fullfile(ctx.peMainDir, 'baseline_pe_mpc_histogram_bins.csv');

barPath = margPath;
xlab    = 'Local MPC';
if ~isfile(barPath)
    warning(['Figure_1b: %s not found -- falling back to the $1,000 histogram. ' ...
             'Run make_mpc_two_panel.py for the marginal version.'], margPath);
    barPath = fallback;
    xlab    = 'MPC out of \$1{,}000';
end
if ~isfile(barPath)
    warning('Figure_1b: no MPC histogram bins CSV under %s', ctx.peMainDir);
    return;
end

df = FigureCommon.readCsv(barPath);
if ~all(ismember(req, df.Properties.VariableNames))
    warning('Figure_1b: %s is missing bin_left/bin_right/share.', barPath);
    return;
end
binLeft  = df.bin_left(:);
binRight = df.bin_right(:);
shareVal = df.share(:);
centers  = 0.5 * (binLeft + binRight);
binW     = median(binRight - binLeft);

meanDrawn = sum(centers .* shareVal);

meanThousand = NaN;
combinedPath = fullfile(ctx.peMainDir, 'mpc_marginal_vs_1k_summary.json');
if isfile(combinedPath)
    try
        sJson = jsondecode(fileread(combinedPath));
        if isfield(sJson, 'thousand') && isfield(sJson.thousand, 'mean')
            meanThousand = double(sJson.thousand.mean);
        end
    catch err
        warning(err.identifier, '%s', err.message);
    end
end
sPath = fullfile(ctx.peMainDir, 'baseline_pe_mpc_histogram_summary.json');
if ~isfinite(meanThousand) && isfile(sPath)
    try
        sJson = jsondecode(fileread(sPath));
        if isfield(sJson, 'mean_mpc'), meanThousand = double(sJson.mean_mpc); end
    catch err
        warning(err.identifier, '%s', err.message);
    end
end
if ~isfinite(meanThousand) && isfile(thouPath)
    dt = FigureCommon.readCsv(thouPath);
    if all(ismember(req, dt.Properties.VariableNames))
        meanThousand = sum(0.5 * (dt.bin_left(:) + dt.bin_right(:)) .* dt.share(:));
    end
end

cBar    = [0.72 0.72 0.72];
cAccent = [0.84 0.37 0.00];

yTop = figure1_prob_limit(ctx.peMainDir);

fig = FigureCommon.newBodyFigure();
ax  = axes(fig);
hold(ax, 'on');

bar(ax, centers, shareVal, 1.0, ...
    'FaceColor', cBar, ...
    'EdgeColor', [1.0 1.0 1.0], ...
    'LineWidth', 0.6);

meanLineTop = yTop;
if nLines >= 1
    plot(ax, [meanDrawn meanDrawn], [0 meanLineTop], '--', ...
        'Color', cAccent, 'LineWidth', 2.0, 'HandleVisibility', 'off');
end
if isfinite(meanThousand) && nLines >= 2
    plot(ax, [meanThousand meanThousand], [0 meanLineTop], '-.', ...
        'Color', cAccent, 'LineWidth', 2.0, 'HandleVisibility', 'off');
end

hMargLeg = plot(ax, NaN, NaN, '--', 'Color', cAccent, 'LineWidth', 2.0);
legH   = hMargLeg;
legTxt = {sprintf('Avg. local MPC $= %.2f$', meanDrawn)};
if isfinite(meanThousand)
    hThouLeg = plot(ax, NaN, NaN, '-.', 'Color', cAccent, 'LineWidth', 2.0);
    legH(end+1)   = hThouLeg;
    legTxt{end+1} = sprintf('Avg. MPC (\\$1K) $= %.2f$', meanThousand);
    if nLines < 2
        hThouLeg.Color = 'none';
        legTxt{end} = ['\phantom{' legTxt{end} '}'];
    end
end
lg = legend(ax, legH, legTxt, 'Interpreter', 'latex', ...
            'Location', 'north', 'Box', 'off');
lg.TextColor = [0 0 0];
FigureCommon.styleLegend(lg, 0.85 * fsLegend);

fs = fsAxes;
xlabel(ax, xlab, 'Interpreter', 'latex');
ax.XLabel.FontSize = fsLabel;
paperLayout = isfield(ctx, 'figure1PaperLayout') && ctx.figure1PaperLayout;
if ~paperLayout
    ylabel(ax, 'Share of households', 'Interpreter', 'latex');
    ax.YLabel.FontSize = fsLabel;
end
xlim(ax, [min(binLeft), max(binRight)]);
ylim(ax, [0, yTop]);
yticks(ax, 0:0.05:yTop);
grid(ax, 'on');
ax.GridAlpha = 0.18;
ax.FontSize  = fs;
ax.TitleFontSizeMultiplier = 1.0;
ax.Box = 'on';
ax.LineWidth = 1.0;
ax.Layer = 'top';
if paperLayout
    FigureCommon.applyFigure1PaperLayout(fig, ax, 'b');
else
    ax.Position = FigureCommon.figure1PlotBox(fsAxes, fsLabel);
end

drawnow;
lg.Position(2) = ax.Position(2) + ax.Position(4) - lg.Position(4) - 0.005;
yl = ylim(ax);
legBottomData = yl(1) + (lg.Position(2) - ax.Position(2)) / ax.Position(4) * (yl(2) - yl(1));
xl = xlim(ax);
toNorm = @(xd) ax.Position(1) + (xd - xl(1)) / (xl(2) - xl(1)) * ax.Position(3);
leftEdge = max([meanDrawn, meanThousand(isfinite(meanThousand))]);
tallBars = binLeft(shareVal > legBottomData & binLeft > leftEdge);
if isempty(tallBars), rightEdge = xl(2); else, rightEdge = min(tallBars); end
xFreeL = toNorm(leftEdge) + 0.012;
xFreeR = toNorm(rightEdge) - 0.012;
lg.Position(1) = min(max(0.5 * (xFreeL + xFreeR) - 0.5 * lg.Position(3), xFreeL), ...
                     xFreeR - lg.Position(3));
if nLines < 1, lg.Visible = 'off'; end

fprintf('[Figure_1b] bars = %s   mean drawn = %.6f   $1,000 mean = %.6f\n', ...
        barPath, meanDrawn, meanThousand);

outName = 'Figure_1b';
if isfinite(nLines), outName = sprintf('%s_seq%d', outName, nLines + 1); end
FigureCommon.saveFigure(fig, fullfile(ctx.figOutDir, outName));
FigureCommon.maybeClose(fig);
end
