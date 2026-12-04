function format_figs(fsAxes, fsLegend, FS_plot, fsLabel, sizeSpec)

fontDefaults = FigureCommon.defaultFontSizeConfig();

if nargin < 1 || isempty(fsAxes),   fsAxes   = fontDefaults.fsAxes;   end
if nargin < 2 || isempty(fsLegend), fsLegend = fontDefaults.fsLegend; end
if nargin < 3 || isempty(FS_plot),  FS_plot  = fontDefaults.FS_plot;  end
if nargin < 4 || isempty(fsLabel),  fsLabel  = fontDefaults.fsLabel;  end
if nargin < 5, sizeSpec = []; end

labelMultiplier = fsLabel / fsAxes;
root = groot;

tab10 = [0.122 0.467 0.706; ...
         1.000 0.498 0.055; ...
         0.173 0.627 0.173; ...
         0.839 0.153 0.157; ...
         0.580 0.404 0.741; ...
         0.549 0.337 0.294; ...
         0.890 0.467 0.761; ...
         0.498 0.498 0.498; ...
         0.737 0.741 0.133; ...
         0.090 0.745 0.812];

set(root, 'defaultTextInterpreter',          'Latex')
set(root, 'defaultAxesTickLabelInterpreter', 'Latex')
set(root, 'defaultLegendInterpreter',        'Latex')
set(root, 'defaultAxesColorOrder',            tab10)
set(root, 'defaultLineLineWidth',            2.5)
set(root, 'defaultFigureColor',              'w')
set(root, 'defaultAxesFontSize',             fsAxes)
set(root, 'defaultAxesXGrid',                'on')
set(root, 'defaultAxesYGrid',                'on')
set(root, 'defaultAxesLineWidth',            0.75)
set(root, 'defaultAxesTickDir',              'out')
set(root, 'defaultAxesBox',                  'on')
set(root, 'defaultTextFontSize',             FS_plot)
set(root, 'defaultLegendFontSize',           fsLegend)
set(root, 'defaultAxesLabelFontSizeMultiplier', labelMultiplier)

FigureCommon.setFontSizeConfig( ...
    FigureCommon.makeFontSizeConfig(fsAxes, fsLegend, FS_plot, fsLabel));
FigureCommon.setFigureSizeConfig(sizeSpec);

end
