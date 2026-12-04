function fig_pe_constrained_share_level(ctx, figType)

if nargin < 1 || isempty(ctx)
    ctx = FigureCommon.makeContext();
end
if nargin < 2 || isempty(figType), figType = 'standalone'; end
ctx = FigureCommon.applyFigureType(ctx, figType);
shockXLim = [0 10];
if isfield(ctx, 'shockXLim') && isnumeric(ctx.shockXLim) && numel(ctx.shockXLim) == 2
    shockXLim = double(ctx.shockXLim(:)).';
end
fontMinipage = ctx.fontMinipage;
fsAxes   = fontMinipage.fsAxes;
fsLabel  = fontMinipage.fsLabel;

csvBase = fullfile(ctx.peMainDir, 'transfer_second_order_share_approx.csv');
if ~isfile(csvBase)
    warning(['Baseline constrained-share CSV not found (%s) -- skipping. ' ...
             'Run compute_pe_second_order_share.py --data-dir <peMainDir>.'], csvBase);
    return;
end

    function [x, lam] = readShare(p)
        d = FigureCommon.readCsv(p);
        req = {'shock_pct', 'constrained_share'};
        if ~all(ismember(req, d.Properties.VariableNames))
            error('%s is missing shock_pct/constrained_share', p);
        end
        x = d.shock_pct(:);
        lam = 100 * d.constrained_share(:);
        [x, ord] = sort(x);
        lam = lam(ord);
        visible = x >= shockXLim(1) - 1e-9 & x <= shockXLim(2) + 1e-9;
        x = x(visible);
        lam = lam(visible);
    end

navy   = [0.00 0.12 0.36];
grey   = [0.45 0.45 0.45];

[xB, lamB] = readShare(csvBase);

yMax = max([lamB(:); 0]) * 1.08;

figBase = FigureCommon.newFigure();
axBase  = axes(figBase);
hold(axBase, 'on');
stairs(axBase, xB, lamB, '-', 'Color', navy, 'LineWidth', 2.1);
yline(axBase, 0, ':', 'Color', grey, 'HandleVisibility', 'off');
FigureCommon.formatAxes(axBase, '', FigureCommon.standardShockSizeLabel(), '%');
axBase.FontSize = fsAxes;
axBase.XLabel.FontSize = fsLabel;
axBase.YLabel.FontSize = fsLabel;
xlim(axBase, shockXLim);
if isfield(ctx, 'shockXTicks'), xticks(axBase, ctx.shockXTicks); end
ylim(axBase, [0, yMax]);
FigureCommon.saveFigure(figBase, ...
    fullfile(ctx.figOutDir, 'pe_constrained_share_baseline_level'));
FigureCommon.maybeClose(figBase);
end
