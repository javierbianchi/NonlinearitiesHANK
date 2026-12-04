function fig_other_shocks_hank_only_level(ctx, figType, shock, axisMode)

if nargin < 1 || isempty(ctx), ctx = FigureCommon.makeContext(); end
if nargin < 2 || isempty(figType), figType = 'double'; end
if nargin < 4 || isempty(axisMode), axisMode = 'level'; end
if ~any(strcmp(axisMode, {'level', 'change'}))
    error('fig_other_shocks_hank_only_level: unknown axisMode %s', axisMode);
end
ctx = FigureCommon.applyFigureType(ctx, figType);

fsAxes   = ctx.fsAxes;
fsLegend = ctx.fsLegend;
fsLabel  = ctx.fsLabel;

thisDir = fileparts(mfilename('fullpath'));
if isstruct(ctx) && isfield(ctx, 'resultsDir')
    resultsDir = ctx.resultsDir;
else
    resultsDir = fileparts(fileparts(thisDir));
end
dataDir = fullfile(resultsDir, 'GE', 'outputs_ge_other_shocks_final');
if isstruct(ctx) && isfield(ctx, 'figOutDir')
    outDir = ctx.figOutDir;
else
    outDir = fullfile(dataDir, 'matlab_figures_report_hank_tank_rank');
    if ~exist(outDir, 'dir'); mkdir(outDir); end
end

csvPath = fullfile(dataDir, sprintf('final_%s_hank_pos.csv', shock));
if ~isfile(csvPath)
    warning('Missing HANK CSV for %s shock figure: %s', shock, csvPath);
    return;
end
tbl = readtable(csvPath, 'Delimiter', ',', 'TextType', 'string');

if any(strcmp(shock, {'monetary', 'tfp', 'beta', 'tau'}))
    metaPath = fullfile(char(tbl.source_case(end)), 'metadata.json');
    if ~isfile(metaPath)
        warning('Missing case metadata for %s shock figure: %s', shock, metaPath);
        return;
    end
    meta = jsondecode(fileread(metaPath));
end

sTicks = (0:5)' / 100;
if strcmp(shock, 'anticipated')
    sTicks = (0:2:10)' / 100;
end
switch shock
    case 'monetary'
        iBar = 100 * ((1 + meta.steady_state.r)^4 - 1);
        level = @(e) iBar - 100 * e;
        tickLabels = compose('%g', round(level(sTicks), 6));
        xLabel = 'Policy-rate intercept, $\bar\imath-\varepsilon_i$ (annualized \%)';
    case 'tfp'
        level = @(e) 1 + e;
        tickLabels = compose('%.2f', level(sTicks));
        xLabel = 'TFP in quarter 0, $Z_0$';
    case 'beta'
        betaBar = meta.parameters.beta_pc;
        level = @(e) betaBar * (1 - e);
        bTicks = (0.97:-0.01:0.93)';
        sTicks = 1 - bTicks / betaBar;
        tickLabels = compose('%.2f', bTicks);
        xLabel = 'Mean discount factor in quarter 0, $\bar\beta_0$';
    case 'tau'
        tauSs = meta.parameters.tau;
        level = @(e) 100 * (tauSs - 4 * e);
        tickLabels = compose('%.1f', level(sTicks));
        xLabel = 'Labor-tax rate in quarter 0, $\tau_0$ (\%)';
    case 'anticipated'
        tSs = 100 * tbl.transfer_ss(1) / tbl.annual_output_model(1);
        level = @(e) tSs + 100 * e;
        tickLabels = compose('%g', round(level(sTicks), 6));
        xLabel = 'Transfer at $t=1$, $T_1$ (\% annual GDP)';
    case 'borrowing'
        level = @(e) 0 - 10 * e;
        tickLabels = compose('%g', round(level(sTicks), 6));
        xLabel = 'Borrowing limit, $\kappa_0$ (\% annual GDP)';
    otherwise
        error('fig_other_shocks_hank_only_level: unknown shock %s', shock);
end

if strcmp(axisMode, 'change')
    change = level(sTicks) - level(0) + 0;
    switch shock
        case 'monetary'
            tickLabels = compose('%g', round(change, 6));
            xLabel = 'Shock (annualized p.p.)';
        case 'tfp'
            tickLabels = compose('%g', round(100 * change, 6));
            xLabel = 'Change in TFP in quarter 0, $Z_0-1$ (\%)';
        case 'beta'
        case 'tau'
            tickLabels = compose('%g', round(100 * sTicks, 6));
            xLabel = 'Tax cut (\% of annual GDP)';
        case 'anticipated'
            tickLabels = compose('%g', round(change, 6));
            xLabel = '$\Delta$ (\% of annual GDP)';
        case 'borrowing'
            tickLabels = compose('%g', round(change, 6));
            xLabel = 'Borrowing limit, $\kappa_0$ (\% annual GDP)';
    end
end

lw       = get(groot, 'defaultLineLineWidth');
colorNL  = [0.00 0.12 0.36];
colorLin = [0.8500 0.3250 0.0980];

if any(strcmp(shock, {'monetary', 'tfp'}))
    fig = FigureCommon.newBodyFigure();
else
    fig = FigureCommon.newFigure();
end
ax  = axes(fig);
hold(ax, 'on');

x    = 100 * tbl.size_pct;
yNl  = 100 * tbl.impact_y_nl  / 4.0;
yLin = 100 * tbl.impact_y_lin / 4.0;

plot(ax, x, yNl,  '-',  'Color', colorNL,  'LineWidth', lw,     'DisplayName', 'Nonlinear');
plot(ax, x, yLin, '--', 'Color', colorLin, 'LineWidth', lw + 1, 'DisplayName', 'Linear');
yline(ax, 0, ':', 'Color', [0.45 0.45 0.45], 'LineWidth', 0.9, 'HandleVisibility', 'off');
if any(strcmp(shock, {'beta', 'tau', 'anticipated', 'borrowing'}))
    ylim(ax, [0, 1.08 * max([yNl(:); yLin(:)])]);
end

xlim(ax, [0, round(max(x), 6)]);
xticks(ax, 100 * sTicks);
xticklabels(ax, tickLabels);

xlabel(ax, xLabel,                      'FontSize', fsLabel, 'Interpreter', 'latex');
ylabel(ax, '$\Delta Y$ (\% annual GDP)', 'FontSize', fsLabel, 'Interpreter', 'latex');

ax.GridAlpha = 0.18;
ax.FontSize  = fsAxes;
ax.Box       = 'on';
ax.Layer     = 'top';
grid(ax, 'on');
if any(strcmp(shock, {'beta', 'tau', 'anticipated', 'borrowing'}))
    ax.LineWidth = 1.0;
    FigureCommon.applyRoundedYTicks(ax, 5);
elseif strcmp(shock, 'monetary')
    FigureCommon.applyRoundedYTicks(ax, 4);
end

lg = legend(ax, 'Location', 'northwest', 'Box', 'off', 'Interpreter', 'latex');
FigureCommon.styleLegend(lg, fsLegend);

FigureCommon.saveFigure(fig, fullfile(outDir, ['hank_only_' axisMode '_' shock]));
FigureCommon.maybeClose(fig);
end
