function fig_ge_shocks_combined(ctx, figType, opts)
if nargin < 1 || isempty(ctx), ctx = FigureCommon.makeContext(); end
if nargin < 2 || isempty(figType), figType = 'standalone'; end
if nargin < 3 || isempty(opts), opts = struct(); end
ctx = FigureCommon.applyFigureType(ctx, figType);
work = fileparts(fileparts(fileparts(mfilename('fullpath'))));
if isfield(ctx, 'workRoot'), work = ctx.workRoot; end
old = fullfile(work, 'results', 'paper_review', 'revised_results', 'GE');
root = fullfile(work, 'results', 'across_shocks');
if isfield(ctx, 'acrossShocksRoot'), root = ctx.acrossShocksRoot; end
fig = FigureCommon.newBodyFigure();
ax = axes(fig, 'Position', [.12 .32 .85 .64]); hold(ax, 'on');
spec = {
 'baseline', 'Baseline transfer, $t=0$', [0 .12 .36], '-';
 'monetary', 'Monetary (rate cut)', [.33 .33 .33], '--';
 'tfp', 'TFP', [.929 .694 .125], '--';
 'beta', 'Discount factor', [0 .60 .80], '-.';
 'tau', 'Labor-tax cut', [.494 .184 .556], ':'};
data = cell(6,1); largest = 1;
h = gobjects(6,1);
for i = 1:5
    if i == 1
        path = fullfile(old, 'outputs_ge_scenarios', 'ge1_baseline__experiment_summary.csv');
    else
        path = fullfile(old, 'outputs_ge_other_shocks_final', ['final_' spec{i,1} '_hank_pos.csv']);
    end
    t = checkedRead(path);
    t = t(t.size_pct > 0 & t.size_pct <= .05+1e-12,:);
    [x,y] = curve(t.x_pct, t.impact_y_lin ./ t.impact_y_nl);
    width = 2.2; if i == 1, width = 3.2; end
    label = spec{i,2};
    if strcmpi(figType,'double') && i==1, label='Transfer'; end
    if strcmpi(figType,'double') && i==2, label='Monetary'; end
    h(i) = plot(ax,x,y,'Color',spec{i,3},'LineStyle',spec{i,4}, ...
        'LineWidth',width,'DisplayName',label);
    data{i} = [x y]; largest = max(largest,max(y));
end
xs = []; ys = [];
for s = {'anticipated_ge', 'anticipated_ge_1pct', 'anticipated_ge_extended_annual5'}
    t = checkedRead(fullfile(root, s{1}, 'summary.csv'));
    xs = [xs; 100*t.delta/4]; ys = [ys; t.output_impact_L_over_NL];
end
[x,y] = curve(xs, ys);
h(6) = plot(ax,x,y,'--^','Color',[.85 .325 .098],'LineWidth',2.2, ...
    'MarkerFaceColor','white','MarkerSize',6,'DisplayName','Announcement');
data{6} = [x y]; largest = max(largest,max(y));
keep = ~cellfun(@isempty, data);
h = h(keep); data = data(keep);
yEnd = cellfun(@(d) d(end,2), data);
[~, legendOrder] = sort(yEnd, 'descend');
xlim(ax,[0 5]); xticks(ax,0:5); ylim(ax,[.9 largest+.08*(largest-.9)]);
if isfield(opts,'yticks'), yticks(ax,opts.yticks); end
yline(ax,1,':','Color',[.5 .5 .5],'HandleVisibility','off');
xlabel(ax,'Shock size (paper''s units)','Interpreter','latex','FontSize',ctx.fsLabel);
ylabel(ax,'L/N','Interpreter','latex','FontSize',ctx.fsLabel);
set(ax,'FontSize',ctx.fsAxes,'Box','on','Layer','top');
grid(ax,'on'); ax.GridAlpha = .18;
lg = legend(ax,h(legendOrder),'Location','southoutside','NumColumns',2, ...
    'Interpreter','latex','Box','off');
FigureCommon.styleLegend(lg,ctx.fsLegend);
lg.FontSize = min(ctx.fsLegend,11);
lg.ItemTokenSize = [20 16];
lg.Units = 'normalized'; lg.Position = [.12 .025 .85 .23];
ax.Position = [.12 .36 .85 .60];
stem='ge_shocks_combined';
if strcmpi(figType,'double')
    stem=[stem '_double'];
    xlabel(ax,'Shock size','Interpreter','latex','FontSize',ctx.fsLabel);
    ylabel(ax,'L/N','Interpreter','latex','FontSize',ctx.fsLabel);
    delete(lg);
    ax.OuterPosition=[0 0 1 1];
end
FigureCommon.saveFigure(fig,fullfile(ctx.figOutDir,stem));
FigureCommon.maybeClose(fig);
end

function t = checkedRead(path)
t = readtable(path);
assert(~isempty(t),'Empty GE table: %s',path);
assert(all(isfinite(t.maximum_target_residual)) && ...
    max(t.maximum_target_residual)<=1e-8,'Unconverged GE solves: %s',path);
end

function [x,y] = curve(x,y)
[x,order] = sort(x(:)); y = y(order); y = y(:);
assert(all(isfinite(x)) && all(isfinite(y)) && all(diff(x)>0) && ...
    x(1)>0 && abs(x(end)-5)<1e-9,'Invalid or incomplete GE curve');
x = [0;x]; y = [1;y];
end
