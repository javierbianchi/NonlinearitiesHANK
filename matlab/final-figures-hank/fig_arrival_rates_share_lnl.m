function fig_arrival_rates_share_lnl(ctx, figType)
if nargin < 1 || isempty(ctx), ctx = FigureCommon.makeContext(); end
if nargin < 2 || isempty(figType), figType = 'double'; end
ctx = FigureCommon.applyFigureType(ctx, figType);
fs = ctx.fontMinipage;

csvPath = fullfile(FigureCommon.repoRoot(), 'reports', 'estimated_arrivals', 'lambda_lnl_grid.csv');
if isfield(ctx, 'lambdaGridCsv') && ~isempty(ctx.lambdaGridCsv)
    csvPath = ctx.lambdaGridCsv;
end
if ~isfile(csvPath)
    warning('Missing arrival-rate grid: %s', csvPath);
    return;
end
g = readtable(csvPath, 'TextType', 'string');
g = g(g.calibrated == "True" | g.calibrated == "true" | g.calibrated == "1", :);
est = g(g.sweep == "estimated", :);
dT = sortrows([g(g.sweep == "transitory", :); est], 'lambda_epsilon');
dP = sortrows([g(g.sweep == "persistent", :); est], 'lambda_eta');

panels = { ...
    'arrival_share_transitory', dT.lambda_epsilon, dT.constrained_share_pct, est.lambda_epsilon, est.constrained_share_pct, ...
        'Transitory arrival rate, $\lambda_\varepsilon$', '\%', [0 32], 0:10:30; ...
    'arrival_share_persistent', dP.lambda_eta, dP.constrained_share_pct, est.lambda_eta, est.constrained_share_pct, ...
        'Persistent arrival rate, $\lambda_\eta$', '\%', [0 32], 0:10:30; ...
    'arrival_lnl1_transitory', dT.lambda_epsilon, dT.lnl_1pct, est.lambda_epsilon, est.lnl_1pct, ...
        'Transitory arrival rate, $\lambda_\varepsilon$', 'L/N', [1 2], 1:0.2:2; ...
    'arrival_lnl1_persistent', dP.lambda_eta, dP.lnl_1pct, est.lambda_eta, est.lnl_1pct, ...
        'Persistent arrival rate, $\lambda_\eta$', 'L/N', [1 2], 1:0.2:2};
if ismember('ge_lnl_1pct', g.Properties.VariableNames)
    panels = [panels; { ...
        'arrival_ge_lnl1_transitory', dT.lambda_epsilon, dT.ge_lnl_1pct, est.lambda_epsilon, est.ge_lnl_1pct, ...
            'Transitory arrival rate, $\lambda_\varepsilon$', 'L/N', [1 2], 1:0.2:2; ...
        'arrival_ge_lnl1_persistent', dP.lambda_eta, dP.ge_lnl_1pct, est.lambda_eta, est.ge_lnl_1pct, ...
            'Persistent arrival rate, $\lambda_\eta$', 'L/N', [1 2], 1:0.2:2}];
end

navy = [0.00 0.12 0.36];
orange = [0.88 0.33 0.06];
for k = 1:size(panels, 1)
    [stem, x, y, xe, ye, xlab, ylab, yl, yt] = panels{k, :};
    fig = FigureCommon.newFigure();
    ax = axes(fig); hold(ax, 'on');
    plot(ax, x, y, '-o', 'Color', navy, 'MarkerFaceColor', 'w', 'MarkerSize', 6, 'LineWidth', 2.1);
    plot(ax, xe, ye, 'd', 'Color', orange, 'MarkerFaceColor', orange, 'MarkerSize', 10);
    xlabel(ax, xlab, 'Interpreter', 'latex');
    ylabel(ax, ylab, 'Interpreter', 'latex');
    grid(ax, 'on'); box(ax, 'on');
    ax.GridColor = [0.85 0.85 0.85]; ax.GridAlpha = 0.45; ax.Layer = 'top';
    ax.TickLabelInterpreter = 'latex';
    ax.FontSize = fs.fsAxes; ax.XLabel.FontSize = fs.fsLabel; ax.YLabel.FontSize = fs.fsLabel;
    xlim(ax, [0 0.52]); xticks(ax, 0:0.1:0.5);
    ylim(ax, yl); yticks(ax, yt);
    FigureCommon.saveFigure(fig, fullfile(ctx.figOutDir, stem));
    FigureCommon.maybeClose(fig);
end
end
