function fig_pe_constrained_share_gap_share(ctx, figType)


if nargin < 1 || isempty(ctx), ctx = FigureCommon.makeContext(); end
if nargin < 2 || isempty(figType), figType = 'standalone'; end
ctx = FigureCommon.applyFigureType(ctx, figType);

csvPath = '';
if isfield(ctx, 'peXiDir') && ~isempty(ctx.peXiDir)
    candidate = fullfile(ctx.peXiDir, 'transfer_second_order_share_approx.csv');
    if isfile(candidate), csvPath = candidate; end
end
if isempty(csvPath)
    candidate = fullfile(ctx.resultsDir, 'PE', 'outputs_pe_xi', ...
        'transfer_second_order_share_approx.csv');
    if isfile(candidate), csvPath = candidate; end
end
if isempty(csvPath)
    candidate = fullfile(ctx.peMainDir, 'transfer_second_order_share_approx.csv');
    if isfile(candidate), csvPath = candidate; end
end
if isempty(csvPath)
    warning('fig_pe_constrained_share_gap_share: decomposition CSV not found.');
    return;
end

df = FigureCommon.readCsv(csvPath);
req = {'shock_pct', 'impact_nonlinear', 'impact_linear_ad2nd', ...
    'impact_hybrid', 'impact_seminonlinear'};
missing = req(~ismember(req, df.Properties.VariableNames));
if ~isempty(missing)
    warning('fig_pe_constrained_share_gap_share: CSV missing columns: %s', ...
        strjoin(missing, ', '));
    return;
end

[T, ord] = sort(double(df.shock_pct(:)));
ynl = double(df.impact_nonlinear(ord));
yl  = double(df.impact_linear_ad2nd(ord));
hyb1 = double(df.impact_seminonlinear(ord));
hyb2 = double(df.impact_hybrid(ord));

gap = yl - ynl;
dk1 = hyb1 - ynl;
dk2 = yl - hyb2;
identityError = max(abs(dk1 - dk2));
if identityError > 1e-10
    warning('Hybrid decomposition identity differs by %.3g.', identityError);
end

keep = isfinite(T) & isfinite(gap) & isfinite(dk1) & ...
    T >= 0.2 & T <= 10 & abs(gap) > 1e-12;
T = T(keep);
share = 100 .* dk1(keep) ./ gap(keep);

fig = FigureCommon.newFigure();
ax = axes(fig);
hold(ax, 'on');
constraintColor = [0.085 0.522 0.568];
plot(ax, T, share, '-', 'Color', constraintColor, 'LineWidth', 2.8);

FigureCommon.applyStandardShockXAxis(ax, [0 10]);
ylim(ax, [80 100]);
yticks(ax, 80:5:100);
xlabel(ax, '$T$ (\% of annual GDP)', 'Interpreter', 'latex');
ylabel(ax, '\%', 'Interpreter', 'latex');
grid(ax, 'on');
box(ax, 'on');
ax.Layer = 'top';

FigureCommon.saveFigure(fig, fullfile(ctx.figOutDir, ...
    'pe_constrained_share_gap_share'));
FigureCommon.maybeClose(fig);

fprintf(['[fig_pe_constrained_share_gap_share] %s\n' ...
    '  max hybrid-identity error: %.3e\n'], csvPath, identityError);
end
