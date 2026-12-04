classdef FigureCommon
    methods(Static)
        function matlabDir = matlabFilesDir()
            here = fileparts(mfilename('fullpath'));
            [parentDir, folderName] = fileparts(here);
            if strcmpi(folderName, 'final-figures-hank')
                matlabDir = parentDir;
            else
                matlabDir = here;
            end
        end

        function root = repoRoot()
            matlabDir = FigureCommon.matlabFilesDir();
            root = fileparts(matlabDir);
        end

        function ctx = makeContext()
            ctx = struct();
            matlabDir = FigureCommon.matlabFilesDir();
            resultsDir = fileparts(matlabDir);
            ctx.root = fileparts(resultsDir);
            ctx.resultsDir = resultsDir;
            ctx.markerTargets = [];
            ctx.figOutDir = fullfile(matlabDir, 'matlab_files_figures');
            ctx.peMainDir = fullfile(resultsDir, 'PE', 'outputs_pe_main');
            ctx.peScenarioDir = fullfile(resultsDir, 'PE', 'outputs_pe_scenarios');
            ctx.geScenarioDir = fullfile(resultsDir, 'GE', 'outputs_ge_scenarios');
            ctx = FigureCommon.applyFontSizeConfig(ctx, FigureCommon.getFontSizeConfig());
            ctx.figureSize = FigureCommon.getFigureSizeConfig();
        end

        function setCloseBehavior(keepOpen)
            global MATLAB_EXPORT_CLOSE_FIGURES;
            MATLAB_EXPORT_CLOSE_FIGURES = ~logical(keepOpen);
        end

        function setFigureSizeConfig(sizeSpec)
            global MATLAB_EXPORT_FIGURE_SIZE_CONFIG;
            MATLAB_EXPORT_FIGURE_SIZE_CONFIG = FigureCommon.normalizeFigureSizeConfig(sizeSpec);
        end

        function setFontSizeConfig(fontCfg)
            global MATLAB_EXPORT_FONT_SIZE_CONFIG;
            if isnumeric(fontCfg) && isscalar(fontCfg)
                fontCfg = FigureCommon.scaleFontSizeConfig( ...
                    FigureCommon.singleFigureFontSizeConfig(), double(fontCfg));
            end
            MATLAB_EXPORT_FONT_SIZE_CONFIG = fontCfg;
        end

        function cfg = getFontSizeConfig()
            global MATLAB_EXPORT_FONT_SIZE_CONFIG;
            if isempty(MATLAB_EXPORT_FONT_SIZE_CONFIG)
                cfg = FigureCommon.defaultFontSizeConfig();
            else
                cfg = MATLAB_EXPORT_FONT_SIZE_CONFIG;
            end
        end

        function scale = defaultMinipageScale()
            scale = 0.75;
        end

        function cfg = makeFontSizeConfig(fsAxes, fsLegend, FS_plot, fsLabel)
            cfg = struct( ...
                'fsAxes', double(fsAxes), ...
                'fsLegend', double(fsLegend), ...
                'FS_plot', double(FS_plot), ...
                'fsLabel', double(fsLabel));
        end

        function cfg = singleFigureFontSizeConfig()
            cfg = FigureCommon.makeFontSizeConfig(34, 18, 22, 36);
        end

        function cfg = defaultFontSizeConfig()
            cfg = FigureCommon.scaleFontSizeConfig( ...
                FigureCommon.singleFigureFontSizeConfig(), ...
                FigureCommon.defaultMinipageScale());
        end

        function cfg = scaleFontSizeConfig(baseCfg, scale)
            validateattributes(scale, {'numeric'}, {'real', 'finite', 'scalar', 'positive'}, '', 'scale');
            cfg = FigureCommon.makeFontSizeConfig( ...
                scale * baseCfg.fsAxes, ...
                scale * baseCfg.fsLegend, ...
                scale * baseCfg.FS_plot, ...
                scale * baseCfg.fsLabel);
        end

        function ctx = applyFontSizeConfig(ctx, fontCfg)
            ctx.fontMinipage = fontCfg;
            ctx.fsAxes   = fontCfg.fsAxes;
            ctx.fsLegend = fontCfg.fsLegend;
            ctx.fsLabel  = fontCfg.fsLabel;
        end

        function pos = figure1PlotBox(fsAxes, fsLabel)
            fig = FigureCommon.newBodyFigure();
            set(fig, 'Visible', 'off');
            ax = axes(fig);
            ax.FontSize = fsAxes;
            yyaxis(ax, 'right');
            ylim(ax, [0 0.25]);
            yticks(ax, 0:0.05:0.25);
            ylabel(ax, 'Share of households', 'Interpreter', 'latex', 'FontSize', fsLabel);
            yyaxis(ax, 'left');
            ylim(ax, [0 1]);
            yticks(ax, 0:0.25:1);
            ylabel(ax, 'MPC', 'Interpreter', 'latex', 'FontSize', fsLabel);
            xlim(ax, [0 155e3]);
            xticks(ax, 0:50e3:150e3);
            xticklabels(ax, {'\$0K', '\$50K', '\$100K', '\$150K'});
            xlabel(ax, 'Cash-on-hand $x$', 'Interpreter', 'latex', 'FontSize', fsLabel);
            ax.LineWidth = 1.0;
            drawnow;
            pos = ax.Position;
            close(fig);
        end

        function lay = figure1PaperLayout(panel)
            boxW = 376.50; boxH = 280.64; top = 27.76; H = 373.68;
            switch lower(panel)
                case 'a', margin = [80 51.5];
                case 'b', margin = [52 9.5];
                otherwise, error('FigureCommon:figure1PaperLayout', 'panel must be ''a'' or ''b''');
            end
            lay.marginPt = margin;
            lay.canvasIn = [margin(1) + boxW + margin(2), H] / 72;
            lay.boxPt = [margin(1), H - top - boxH, boxW, boxH];
        end

        function applyFigure1PaperLayout(fig, ax, panel)
            lay = FigureCommon.figure1PaperLayout(panel);
            fig.Position(3:4) = lay.canvasIn;
            setappdata(fig, 'FigureCommonPaperSize', lay.canvasIn);
            ax.Units = 'points';
            ax.Position = lay.boxPt;
            drawnow;
            ti = ax.TightInset;
            assert(ti(1) <= lay.marginPt(1) && ti(3) <= lay.marginPt(2), ...
                'Figure 1 (%s): labels need [%.1f %.1f] pt, margins are [%g %g] pt', ...
                panel, ti(1), ti(3), lay.marginPt);
            ax.Units = 'normalized';
        end

        function font = figureTypeFont(typeName)
            name = lower(strtrim(char(typeName)));
            switch name
                case {'standalone', 'panel'}
                    font = FigureCommon.makeFontSizeConfig(14, 12, 12, 16);
                case 'double'
                    font = FigureCommon.makeFontSizeConfig(17*1.3, 10.5*1.6, ...
                        11*1.3, 18*1.3);
                otherwise
                    error('FigureCommon:unknownFigureType', ...
                        ['Unknown figure type "%s" (expected ''standalone'', ' ...
                         '''panel'' or ''double'').'], char(typeName));
            end
        end

        function cfg = figureTypeConfig(typeName)
            name = lower(strtrim(char(typeName)));
            switch name
                case 'standalone'
                    paper = [9.00 6.00];
                case 'panel'
                    paper = [6.50 6.50/1.5];
                case 'double'
                    paper = [6.75 5.19];
                otherwise
                    error('FigureCommon:unknownFigureType', ...
                        ['Unknown figure type "%s" (expected ''standalone'', ' ...
                         '''panel'' or ''double'').'], char(typeName));
            end
            cfg = struct('name', name, 'font', FigureCommon.figureTypeFont(name), 'paper', paper);
        end

        function cfg = robustnessLegendConfig()
            cfg = struct();
            cfg.fontScale = 1.15;
            cfg.lineSpacing = 1.15 * 1.1 * 1.1;
            cfg.extraRowCm = 0.0;
            cfg.canvasScale = 1.3 * 1.2 * 1.1;
            cfg.axesFrameLineWidth = 1.25;
            cfg.bodyPaperWidth = 9.0;
            cfg.peBodySlideWidth = 0.60 * 1.12;
            cfg.geBodySlideWidth = 0.56;
            cfg.peMarkerScale = 1.25;
            cfg.peAltMarkerScale = 1.05;
            baselineSizeScale = 0.65 * cfg.peAltMarkerScale;
            displayWidthRatio = cfg.peBodySlideWidth / cfg.geBodySlideWidth;
            cfg.geMarkerScale = cfg.peMarkerScale * ...
                cfg.peAltMarkerScale * displayWidthRatio;
            cfg.geBaselineMarkerScale = cfg.peMarkerScale * ...
                baselineSizeScale * displayWidthRatio;
            cfg.peSlideWidth = 0.38 * 1.45;
            cfg.geSlideWidth = 0.43;
            cfg.pePaperWidth = cfg.canvasScale * 3.6;
            cfg.gePaperWidth = cfg.pePaperWidth;
            cfg.geMarkerTargets = [2, 4, 6.5, 8.5];
            cfg.geFixedMarkerTargets = 1;
            cfg.geMarkerOffsets = struct( ...
                'baseline', 0.0, 'constantRealRate', -1.5, ...
                'fasterFiscal', 1.0, 'nominalBonds', -1.0, ...
                'unionLabor', 1.5, 'hhLabor', -0.5, 'ftpl', 0.5);
            cfg.peMarkerStep  = 0.2;
            cfg.peMarkerSlots = struct( ...
                'baseline', 0, 'lowerTransfers', -3, 'ars', -2, 'stochastic', -1, ...
                'naturalDebt', 1, 'ay4', 2, 'finiteLives', 3, 'ay1', 4, 'labor', 5, ...
                'arrival', 6);
        end

        function targets = robustnessPeMarkerTargets(label, markerTargets, cfg)
            if isstring(label), label = char(label); end
            slots = cfg.peMarkerSlots;
            k = 0;
            if strcmpi(strtrim(label), 'Baseline')
                k = slots.baseline;
            elseif FigureCommon.isArsLabel(label)
                k = slots.ars;
            elseif FigureCommon.isArrivalLabel(label)
                k = slots.arrival;
            elseif contains(label, 'A/Y=1', 'IgnoreCase', true)
                k = slots.ay1;
            elseif contains(label, 'A/Y=4', 'IgnoreCase', true)
                k = slots.ay4;
            elseif contains(label, 'Stochastic', 'IgnoreCase', true)
                k = slots.stochastic;
            elseif contains(label, 'Finite lives', 'IgnoreCase', true)
                k = slots.finiteLives;
            elseif contains(label, 'Lower transfers', 'IgnoreCase', true)
                k = slots.lowerTransfers;
            elseif contains(label, 'Natural debt', 'IgnoreCase', true)
                k = slots.naturalDebt;
            elseif contains(label, 'Labor supply', 'IgnoreCase', true)
                k = slots.labor;
            end
            step = cfg.peMarkerStep;
            targets = markerTargets + step * k;
            edge = markerTargets >= 10 - 1e-9;
            if k > 0
                targets(edge) = 10 - step * 2 * k;
            elseif k < 0
                targets(edge) = 10 - step * (2 * abs(k) - 1);
            end
        end

        function targets = robustnessGeMarkerTargets(label, cfg)
            if isstring(label), label = char(label); end
            offset = cfg.geMarkerOffsets.baseline;
            if contains(label, 'Constant real rate', 'IgnoreCase', true)
                offset = cfg.geMarkerOffsets.constantRealRate;
            elseif contains(label, 'Faster fiscal', 'IgnoreCase', true)
                offset = cfg.geMarkerOffsets.fasterFiscal;
            elseif contains(label, 'Nominal bonds', 'IgnoreCase', true)
                offset = cfg.geMarkerOffsets.nominalBonds;
            elseif contains(label, 'union labor', 'IgnoreCase', true)
                offset = cfg.geMarkerOffsets.unionLabor;
            elseif contains(label, 'HH labor', 'IgnoreCase', true)
                offset = cfg.geMarkerOffsets.hhLabor;
            elseif contains(label, 'FTPL', 'IgnoreCase', true)
                offset = cfg.geMarkerOffsets.ftpl;
            end
            targets = cfg.geMarkerTargets + offset;
            if isfield(cfg, 'geFixedMarkerTargets') && ~isempty(cfg.geFixedMarkerTargets)
                targets = sort([cfg.geFixedMarkerTargets(:).', targets]);
            end
        end

        function ctx = applyFigureType(ctx, typeName)
            if nargin < 1 || ~isstruct(ctx)
                ctx = FigureCommon.makeContext();
            end
            tc = FigureCommon.figureTypeConfig(typeName);
            sizeSpec = struct('mainPaper', tc.paper, 'bodyPaper', tc.paper);
            format_figs(tc.font.fsAxes, tc.font.fsLegend, tc.font.FS_plot, tc.font.fsLabel, sizeSpec);
            ctx = FigureCommon.applyFontSizeConfig(ctx, tc.font);
            ctx.figureType = tc.name;
            ctx.figureSize = FigureCommon.getFigureSizeConfig();
        end

        function cfg = getFigureSizeConfig()
            global MATLAB_EXPORT_FIGURE_SIZE_CONFIG;
            if isempty(MATLAB_EXPORT_FIGURE_SIZE_CONFIG)
                cfg = FigureCommon.defaultFigureSizeConfig();
            else
                cfg = MATLAB_EXPORT_FIGURE_SIZE_CONFIG;
            end
        end

        function cfg = defaultFigureSizeConfig()
            cfg = FigureCommon.makeFigureSizeConfig( ...
                [9.0 6.0], ...
                FigureCommon.defaultMinipageScale());
            cfg.bodyPaper = [6.75 5.19];
        end

        function cfg = normalizeFigureSizeConfig(sizeSpec)
            cfg = FigureCommon.defaultFigureSizeConfig();
            if nargin < 1 || isempty(sizeSpec)
                return;
            end

            if isnumeric(sizeSpec)
                validateattributes(sizeSpec, {'numeric'}, {'real', 'finite', 'positive', 'scalar'});
                scale = double(sizeSpec);
                cfg.mainPaper = scale .* cfg.mainPaper;
                cfg = FigureCommon.applyDerivedBodySize(cfg);
                return;
            end

            if ~isstruct(sizeSpec)
                error('Figure size override must be a positive scalar or a struct.');
            end

            if isfield(sizeSpec, 'singlePaper') && ~isfield(sizeSpec, 'mainPaper')
                sizeSpec.mainPaper = sizeSpec.singlePaper;
            end
            if isfield(sizeSpec, 'doublePaper') && ~isfield(sizeSpec, 'bodyPaper')
                sizeSpec.bodyPaper = sizeSpec.doublePaper;
            end

            if isfield(sizeSpec, 'minipageScale')
                cfg.minipageScale = FigureCommon.validateMinipageScale(sizeSpec.minipageScale);
            end
            if isfield(sizeSpec, 'mainPaper')
                cfg.mainPaper = FigureCommon.validatePaperSize(sizeSpec.mainPaper, 'mainPaper');
            end

            cfg = FigureCommon.applyDerivedBodySize(cfg);

            if isfield(sizeSpec, 'bodyPaper')
                cfg.bodyPaper = FigureCommon.validatePaperSize(sizeSpec.bodyPaper, 'bodyPaper');
            end
        end

        function cfg = makeFigureSizeConfig(mainPaper, minipageScale)
            cfg = struct();
            cfg.mainPaper = FigureCommon.validatePaperSize(mainPaper, 'mainPaper');
            cfg.minipageScale = FigureCommon.validateMinipageScale(minipageScale);
            cfg = FigureCommon.applyDerivedBodySize(cfg);
        end

        function cfg = applyDerivedBodySize(cfg)
            cfg.bodyPaper = cfg.minipageScale .* cfg.mainPaper;
        end

        function sz = validatePaperSize(sz, argName)
            validateattributes(sz, {'numeric'}, {'real', 'finite', 'vector', 'numel', 2}, '', argName);
            sz = double(sz(:).');
            if any(sz <= 0)
                error('%s values must be positive.', argName);
            end
        end

        function scale = validateMinipageScale(scale)
            validateattributes(scale, {'numeric'}, {'real', 'finite', 'scalar', 'positive'}, '', 'minipageScale');
            scale = double(scale);
        end

        function lbl = standardShockSizeLabel()
            lbl = 'Transfer size (% of annual GDP)';
        end

        function lbl = standardShockSizeLabelLatex()
            lbl = FigureCommon.latexEscapeText(FigureCommon.standardShockSizeLabel());
        end

        function ticks = standardShockXTicks()
            ticks = [0 1 2 5 10];
        end

        function applyStandardShockXAxis(ax, xLimits)
            if nargin < 2 || isempty(xLimits)
                xLimits = [0 10];
            end
            xlim(ax, xLimits);
            xticks(ax, FigureCommon.standardShockXTicks());
        end

        function scale = legendLineSpacingScale()
            scale = 1.15;
        end

        function [dfs, labels] = loadPeScenarioData(ctx)
            if ~isfolder(ctx.peScenarioDir)
                warning('PE scenario data directory not found: %s', ctx.peScenarioDir);
                dfs = {};
                labels = {};
                return;
            end

            specs = FigureCommon.peScenarioSpecs();
            dfs = {};
            labels = {};
            for i = 1:size(specs, 1)
                csvPath = fullfile(ctx.peScenarioDir, specs{i, 1});
                if isfile(csvPath)
                    df = FigureCommon.cleanRows(FigureCommon.readCsv(csvPath));
                    req = {'impact_c0_lin', 'impact_c0_nl', 'year_avg_pct_lin', 'year_avg_pct_nl'};
                    if all(ismember(req, df.Properties.VariableNames))
                        dfs{end + 1} = df;
                        labels{end + 1} = specs{i, 2};
                    end
                else
                    warning('Missing PE scenario summary: %s', csvPath);
                end
            end
        end

        function [dfs, labels] = loadPeScenarioDataWithKV(ctx)
            [dfs, labels] = FigureCommon.loadPeScenarioData(ctx);

            arrivalPath = fullfile(fileparts(ctx.peScenarioDir), 'lambda_sweep', ...
                'income_estarr_h237_e250_noise0', 'transfer_experiment_summary.csv');
            if isfile(arrivalPath)
                df = FigureCommon.cleanRows(FigureCommon.readCsv(arrivalPath));
                req = {'impact_c0_lin', 'impact_c0_nl', 'year_avg_pct_lin', 'year_avg_pct_nl'};
                if all(ismember(req, df.Properties.VariableNames))
                    dfs{end+1}    = df;
                    labels{end+1} = 'Arrival rate $\lambda_\varepsilon=0.25$';
                end
            else
                warning('Missing transitory-arrival scenario summary: %s', arrivalPath);
            end

            csvPath = fullfile(ctx.peScenarioDir, 'scen11_KV_experiment_summary.csv');
            if isfile(csvPath)
                df = FigureCommon.cleanRows(FigureCommon.readCsv(csvPath));
                req = {'impact_c0_lin', 'impact_c0_nl', 'year_avg_pct_lin', 'year_avg_pct_nl'};
                if all(ismember(req, df.Properties.VariableNames))
                    dfs{end+1}    = df;
                    labels{end+1} = 'ARS income shock';
                end
            else
                warning('Missing KV scenario summary: %s', csvPath);
            end
        end

        function [dfs, labels] = loadGeScenarioData(ctx)
            if ~isfolder(ctx.geScenarioDir)
                warning('GE data directory not found: %s', ctx.geScenarioDir);
                dfs = {};
                labels = {};
                return;
            end

            specs = FigureCommon.geSpecs();
            dfs = cell(size(specs, 1), 1);
            labels = cell(size(specs, 1), 1);
            for i = 1:size(specs, 1)
                csvPath = fullfile(ctx.geScenarioDir, specs{i, 1});
                if isfile(csvPath)
                    dfs{i} = FigureCommon.cleanRows(FigureCommon.readCsv(csvPath));
                    labels{i} = specs{i, 2};
                end
            end

            keep = ~cellfun(@isempty, dfs);
            dfs = dfs(keep);
            labels = labels(keep);
        end

        function specs = peScenarioSpecs()
            specs = {
                'scen0_baseline_experiment_summary.csv', 'Baseline';
                'scen1_repA1_experiment_summary.csv', 'No $\beta$ heterog., A/Y=1';
                'scen2_repA4_experiment_summary.csv', 'No $\beta$ heterog., A/Y=4';
                'scen6_rho99_experiment_summary.csv', 'Stochastic $\beta$';
                'scen7_mort_experiment_summary.csv', 'Finite lives';
                'scen8_halftr_experiment_summary.csv', 'Lower transfers';
                'scen9_ndl_experiment_summary.csv', 'Natural debt limit';
                'scen10_labor_experiment_summary.csv', 'Labor supply';
            };
        end

        function specs = geSpecs()
            specs = {
                'ge1_baseline__experiment_summary.csv',      'Baseline';
                'ge2_fixedr__experiment_summary.csv',        'Constant real rate rule';
                'ge3_tightrule__experiment_summary.csv',     'Faster fiscal adjustment';
                'ge4_nominal__experiment_summary.csv',       'Nominal bonds';
                'ge5_ftpl__experiment_summary.csv',          'FTPL';
                'ge8_stickyp_union__experiment_summary.csv', 'Sticky prices: union labor';
                'ge9_stickyp_hh__experiment_summary.csv',    'Sticky prices: household labor';
            };
        end

        function df = readCsv(filepath)
            fid = fopen(filepath, 'r');
            headers = strtrim(strsplit(strtrim(fgetl(fid)), ','));
            nCols = numel(headers);
            raw = textscan(fid, repmat('%q', 1, nCols), 'Delimiter', ',');
            fclose(fid);
            cols = {};
            names = {};
            for i = 1:nCols
                vals = raw{i};
                nonEmpty = vals(~cellfun(@isempty, vals));
                if isempty(nonEmpty) || ~any(isnan(str2double(nonEmpty)))
                    cols{end+1} = str2double(vals);
                    names{end+1} = headers{i};
                end
            end
            df = table(cols{:}, 'VariableNames', names);
        end

        function df = cleanRows(df)
            if any(strcmp(df.Properties.VariableNames, 'size_pct'))
                df.x_pct = 100 .* df.size_pct;
            end
            df = df(isfinite(df.x_pct), :);
            [~, ord] = sort(df.x_pct);
            df = df(ord, :);
        end

        function fig = newFigure()
            cfg = FigureCommon.getFigureSizeConfig();
            fig = FigureCommon.newPaperSizedFigure(cfg.mainPaper);
        end

        function fig = newBodyFigure()
            cfg = FigureCommon.getFigureSizeConfig();
            fig = FigureCommon.newPaperSizedFigure(cfg.bodyPaper);
        end

        function fig = newPaperSizedFigure(paperSize)
            paperSize = FigureCommon.validatePaperSize(paperSize, 'paperSize');
            fig = figure('Color', 'w', 'Units', 'inches', ...
                'Position', [1 1 paperSize]);
            setappdata(fig, 'FigureCommonPaperSize', paperSize);
        end

        function stem = outputStem(outBase)
            [~, stem, ~] = fileparts(outBase);
        end

        function setFigureExportName(fig, outBase)
            if isempty(fig) || ~isgraphics(fig, 'figure')
                return;
            end
            stem = FigureCommon.outputStem(outBase);
            if ~isempty(stem)
                set(fig, 'Name', stem, 'NumberTitle', 'off');
            end
        end

        function h = plotWithFixedMarkers(ax, x, y, markerTargets, lineStyle, color, marker, label, lineWidth, markerSizeScale, markerFaceWeight)
            x = x(:);
            y = y(:);
            ok = isfinite(x) & isfinite(y) & abs(x) <= 10 + 1e-9;
            x = x(ok);
            y = y(ok);
            [x, ord] = sort(x);
            y = y(ord);

            if nargin < 9 || isempty(lineWidth)
                lineWidth = get(groot, 'defaultLineLineWidth');
            end
            if nargin < 10 || isempty(markerSizeScale)
                markerSizeScale = 1.0;
            end
            if nargin < 11 || isempty(markerFaceWeight)
                markerFaceWeight = 0.55;
            end
            strokeWidth = FigureCommon.publicationPatternWidth(lineStyle, lineWidth);
            h = plot(ax, x, y, 'LineStyle', lineStyle, 'Color', color, ...
                'LineWidth', strokeWidth, 'DisplayName', label);

            targets = markerTargets(markerTargets >= min(x) & markerTargets <= max(x));
            if ~isempty(targets) && ~isempty(marker)
                ym = interp1(x, y, targets, 'linear');
                markerSize = FigureCommon.comparisonMarkerSize(marker) * markerSizeScale;
                if any(strcmp(marker, {'+', 'x', '*'}))
                    plot(ax, targets, ym, 'LineStyle', 'none', 'Marker', marker, ...
                        'MarkerSize', markerSize, 'MarkerEdgeColor', color, ...
                        'LineWidth', lineWidth, 'HandleVisibility', 'off');
                else
                    markerFaceColor = FigureCommon.blendWithWhite(color, markerFaceWeight);
                    markerEdgeColor = 'w';
                    if markerFaceWeight >= 0.999
                        markerEdgeColor = color;
                    end
                    plot(ax, targets, ym, 'LineStyle', 'none', 'Marker', marker, ...
                        'MarkerSize', markerSize, 'MarkerFaceColor', markerFaceColor, ...
                        'MarkerEdgeColor', markerEdgeColor, 'LineWidth', 0.8, ...
                        'HandleVisibility', 'off');
                end
            end
        end

        function width = publicationPatternWidth(lineStyle, requestedWidth)
            width = requestedWidth;
            switch char(lineStyle)
                case '--'
                    width = 0.78 * requestedWidth;
                case '-.'
                    width = 0.72 * requestedWidth;
                case ':'
                    width = 0.58 * requestedWidth;
            end
            width = max(width, 0.8);
        end

        function h = drawAxesFrame(ax, lineWidth)
            if nargin < 2 || isempty(lineWidth), lineWidth = 1.25; end
            xl = xlim(ax);
            yl = ylim(ax);
            ex = (xl(2) - xl(1)) * 1e-3;
            ey = (yl(2) - yl(1)) * 1e-3;
            xL = xl(1) + ex; xR = xl(2) - ex;
            yB = yl(1) + ey; yT = yl(2) - ey;
            h = line(ax, ...
                [xL, xR, xR, xL, xL], ...
                [yB, yB, yT, yT, yB], ...
                'Color', [0.15 0.15 0.15], ...
                'LineWidth', lineWidth, ...
                'Clipping', 'off', ...
                'HandleVisibility', 'off');
            uistack(h, 'top');
        end

        function plotRatioComparisonSeries(ax, dfs, labels, linCol, nlCol, markerTargets, lineWidthOverride, markerSizeScale, nonBaselineMarkerScale)
            if nargin < 8 || isempty(markerSizeScale), markerSizeScale = 1.0; end
            if nargin < 9 || isempty(nonBaselineMarkerScale), nonBaselineMarkerScale = 1.0; end
            colors = FigureCommon.comparisonColors(max(numel(dfs), 1));
            lineStyles = FigureCommon.comparisonLinestyles(max(numel(dfs), 1));
            markers = FigureCommon.comparisonMarkersFor(labels);

            baselineIdx = find(cellfun(@(l) strcmpi(strtrim(l), 'Baseline'), labels), 1);
            if isempty(baselineIdx)
                drawOrder = 1:numel(dfs);
            else
                drawOrder = [setdiff(1:numel(dfs), baselineIdx), baselineIdx];
            end

            for ii = 1:numel(drawOrder)
                i = drawOrder(ii);
                df = dfs{i};
                if ~all(ismember({linCol, nlCol}, df.Properties.VariableNames))
                    continue;
                end
                y = FigureCommon.safeRatio(df.(linCol), df.(nlCol));
                if contains(labels{i}, 'FTPL', 'IgnoreCase', true)
                    y(isfinite(y) & y < 1.0) = 1.0;
                end
                color = colors(i, :);
                lineStyle = lineStyles{i};
                [color, lineStyle, ~, markerSizeMult, markerFaceWeight] = FigureCommon.applyLabelStyleOverrides(labels{i}, color, lineStyle);
                if nargin >= 7 && ~isempty(lineWidthOverride)
                    lineWidth = lineWidthOverride;
                else
                    lineWidth = FigureCommon.comparisonLinewidth(i);
                end
                seriesMarkerScale = markerSizeScale;
                if ~strcmpi(strtrim(labels{i}), 'Baseline')
                    seriesMarkerScale = seriesMarkerScale * nonBaselineMarkerScale;
                end
                thisMarkerTargets = FigureCommon.robustnessPeMarkerTargets( ...
                    labels{i}, markerTargets, FigureCommon.robustnessLegendConfig());
                if FigureCommon.isArsLabel(labels{i})
                    thisMarkerTargets = thisMarkerTargets(1);
                end
                FigureCommon.plotWithFixedMarkers(ax, df.x_pct, y, thisMarkerTargets, lineStyle, color, ...
                    markers{i}, labels{i}, lineWidth, seriesMarkerScale * markerSizeMult, markerFaceWeight);
            end

        end

        function y = safeRatio(a, b)
            y = a ./ b;
            y(abs(b) < 1e-12) = NaN;
        end

        function formatAxes(ax, ttl, xlab, ylab)
            if ~isempty(ttl)
                title(ax, FigureCommon.latexEscapeText(ttl), 'FontWeight', 'normal', 'Interpreter', 'latex');
            else
                title(ax, '', 'Interpreter', 'latex');
            end

            xlabel(ax, FigureCommon.latexEscapeText(xlab), 'Interpreter', 'latex');
            ylabel(ax, FigureCommon.latexEscapeText(ylab), 'Interpreter', 'latex');
            grid(ax, 'on');
            box(ax, 'on');
            fs = get(groot, 'DefaultAxesFontSize');
            ax.FontName = 'Helvetica';
            ax.FontSize = fs;
            ax.XLabel.FontSize = fs;
            ax.YLabel.FontSize = fs;
            ax.LineWidth = 1.5;
            ax.Layer = 'top';
            ax.GridColor = [0.85 0.85 0.85];
            ax.GridAlpha = 0.45;
            FigureCommon.applyStandardShockXAxis(ax, [0 10]);
            FigureCommon.applyRoundedYTicks(ax, 4);
        end

        function applyRoundedYTicks(ax, maxTicks)
            if nargin < 2 || isempty(maxTicks)
                maxTicks = 4;
            end

            yl = ylim(ax);
            if numel(yl) ~= 2 || ~all(isfinite(yl)) || yl(2) <= yl(1)
                return;
            end

            span = yl(2) - yl(1);
            rawStep = span / max(maxTicks - 1, 1);
            tickStep = FigureCommon.chooseNiceStep(yl, rawStep, maxTicks);
            if ~isfinite(tickStep) || tickStep <= 0
                return;
            end

            tickMin = ceil((yl(1) - 1e-12) / tickStep) * tickStep;
            tickMax = floor((yl(2) + 1e-12) / tickStep) * tickStep;
            ticks = tickMin:tickStep:tickMax;
            ticks = ticks(isfinite(ticks));
            if isempty(ticks)
                return;
            end

            ticks = round(ticks ./ tickStep) .* tickStep;
            ticks = unique(round(ticks, 10));
            if numel(ticks) > maxTicks
                ticks = ticks(1:maxTicks);
            end
            yticks(ax, ticks);
        end

        function tickStep = chooseNiceStep(yl, rawStep, maxTicks)
            mantissas = [1 2 2.5 5 10];
            baseExp = floor(log10(max(rawStep, eps)));
            candidates = [];
            for e = (baseExp - 2):(baseExp + 3)
                candidates = [candidates, mantissas .* 10.^e];
            end
            candidates = unique(candidates(candidates > 0));

            bestStep = NaN;
            bestCount = -Inf;
            for i = 1:numel(candidates)
                step = candidates(i);
                tickMin = ceil((yl(1) - 1e-12) / step) * step;
                tickMax = floor((yl(2) + 1e-12) / step) * step;
                if tickMax < tickMin
                    count = 0;
                else
                    count = floor((tickMax - tickMin) / step) + 1;
                end
                if count >= 2 && count <= maxTicks && count > bestCount
                    bestCount = count;
                    bestStep = step;
                end
            end

            if isfinite(bestStep)
                tickStep = bestStep;
                return;
            end

            larger = candidates(candidates >= rawStep);
            if isempty(larger)
                tickStep = candidates(end);
            else
                tickStep = larger(1);
            end
        end

        function txt = latexEscapeText(txt)
            if isstring(txt)
                txt = char(txt);
            end
            txt = strrep(txt, '%', '\%');
        end

        function applyPeScenarioRatioAxes(ax)
            xlim(ax, [0 10]);
            xticks(ax, FigureCommon.standardShockXTicks());

            yl = ylim(ax);
            yTop = max(1.2, yl(2));
            yTop = ceil((yTop + 1e-12) / 0.2) * 0.2;
            ylim(ax, [0.96 yTop]);
            yticks(ax, 1.0:0.2:yTop);
        end

        function styleLegend(lg, fontSize)
            if ~isempty(lg) && isvalid(lg)
                if nargin < 2 || isempty(fontSize)
                    fontSize = get(groot, 'DefaultLegendFontSize');
                end
                set(lg, 'FontSize', fontSize);
            end
        end

        function saveComparisonLegend(labels, outBase, nCols, scale, lineWidthOverride, fontScale, lineSpacingOverride, fixedPaperSize, extraRowCm, styleSet, markerSizeScale)
            if nargin < 9 || isempty(extraRowCm)
                extraRowCm = 0;
            end
            if nargin < 10, styleSet = []; end
            if nargin < 11 || isempty(markerSizeScale)
                markerSizeScale = [];
            end
            if nargin < 3 || isempty(nCols)
                nCols = 1;
            end
            if nargin < 4 || isempty(scale)
                scale = 1.0;
            end
            if nargin < 6 || isempty(fontScale)
                fontScale = 1.0;
            end

            fs = fontScale * get(groot, 'DefaultLegendFontSize');
            if nargin >= 7 && ~isempty(lineSpacingOverride)
                lineSpacingScale = lineSpacingOverride;
            else
                lineSpacingScale = FigureCommon.legendLineSpacingScale();
            end
            if nargin >= 8 && ~isempty(fixedPaperSize)
                paperSize = fixedPaperSize;
            elseif nCols == 1
                paperSize = scale .* [3.6, max(1.4, lineSpacingScale * 0.42 * max(numel(labels), 1) + 0.35)];
            else
                nRows = max(1, ceil(numel(labels) / max(1, nCols)));
                paperSize = scale .* [8.0, max(1.3, lineSpacingScale * 0.52 * nRows + 0.35)];
            end
            fig = figure('Color', 'w');
            FigureCommon.setFigureExportName(fig, outBase);
            setappdata(fig, 'FigureCommonPaperSize', paperSize);

            ax = axes(fig, 'Visible', 'off');
            hold(ax, 'on');
            if ~isempty(styleSet)
                colors = styleSet.colors;
                lineStyles = styleSet.styles;
                markers = styleSet.markers;
            else
                colors = FigureCommon.comparisonColors(max(numel(labels), 1));
                lineStyles = FigureCommon.comparisonLinestyles(max(numel(labels), 1));
                markers = FigureCommon.comparisonMarkersFor(labels);
            end

            for i = 1:numel(labels)
                color = colors(i, :);
                lineStyle = lineStyles{i};
                [color, lineStyle, ~, mkSz, mkFW] = ...
                    FigureCommon.applyLabelStyleOverrides(labels{i}, color, lineStyle);
                if nargin >= 5 && ~isempty(lineWidthOverride)
                    lineWidth = lineWidthOverride;
                elseif ~isempty(styleSet) && isfield(styleSet, 'lineWidths')
                    lineWidth = styleSet.lineWidths(i);
                else
                    lineWidth = 0.45 * FigureCommon.comparisonLinewidth(i);
                end
                dn = labels{i};
                if extraRowCm > 0
                    dn = sprintf('\\rule[-%gcm]{0pt}{%gcm}%s', extraRowCm, extraRowCm, dn);
                end
                marker = markers{i};
                ms = FigureCommon.comparisonMarkerSize(marker);
                if ~isempty(markerSizeScale)
                    ms = ms * markerSizeScale * mkSz;
                end
                if ~isempty(styleSet) && isfield(styleSet, 'markerScales')
                    ms = ms * styleSet.markerScales(i);
                end
                if any(strcmp(marker, {'+', 'x', '*'}))
                    plot(ax, nan, nan, 'LineStyle', lineStyle, 'Color', color, ...
                        'LineWidth', lineWidth, 'Marker', marker, ...
                        'MarkerSize', ms, ...
                        'MarkerEdgeColor', color, 'DisplayName', dn);
                else
                    markerFaceColor = FigureCommon.blendWithWhite(color, mkFW);
                    markerEdgeColor = 'w';
                    if mkFW >= 0.999
                        markerEdgeColor = color;
                    end
                    plot(ax, nan, nan, 'LineStyle', lineStyle, 'Color', color, ...
                        'LineWidth', lineWidth, 'Marker', marker, ...
                        'MarkerSize', ms, ...
                        'MarkerFaceColor', markerFaceColor, ...
                        'MarkerEdgeColor', markerEdgeColor, ...
                        'DisplayName', dn);
                end
            end

            if nCols == 1
                lg = legend(ax, 'Location', 'northwest', 'Orientation', 'vertical', 'Box', 'off', 'NumColumns', 1);
                if isprop(lg, 'ItemTokenSize')
                    lg.ItemTokenSize = [60 14 * lineSpacingScale];
                end
                FigureCommon.styleLegend(lg, fs);
            else
                lg = legend(ax, 'Location', 'north', 'Orientation', 'horizontal', 'Box', 'off', 'NumColumns', nCols);
                if isprop(lg, 'ItemTokenSize')
                    lg.ItemTokenSize = [60 14 * lineSpacingScale];
                end
                FigureCommon.styleLegend(lg, fs);
            end

            axis(ax, 'off');
            FigureCommon.saveFigure(fig, outBase, fig);
            FigureCommon.maybeClose(fig);
        end

        function saveFigure(fig, outBase, exportTarget)
            [outDir, ~, ~] = fileparts(outBase);
            if ~isfolder(outDir)
                mkdir(outDir);
            end

            FigureCommon.setFigureExportName(fig, outBase);
            pdfPath = [outBase '.pdf'];
            set(fig, 'Renderer', 'painters');

            paperSize = getappdata(fig, 'FigureCommonPaperSize');
            if isempty(paperSize)
                paperSize = [9.0 6.75];
            end

            drawnow;
            axAll = findall(fig, 'Type', 'axes');
            if ~isempty(axAll)
                set(axAll, 'LineWidth', 0.75, 'TickDir', 'out', ...
                    'Box', 'on', 'Layer', 'top', ...
                    'XColor', [0.15 0.15 0.15], 'YColor', [0.15 0.15 0.15]);
            end
            set(fig, 'PaperUnits', 'inches');
            set(fig, 'PaperSize', paperSize);
            set(fig, 'PaperPosition', [0 0 paperSize]);
            print(fig, pdfPath, '-dpdf', '-vector');
        end

        function colors = comparisonColors(n)
            palette = [
                0.02 0.16 0.39;
                0.90 0.55 0.00;
                0.00 0.60 0.45;
                0.84 0.37 0.00;
                0.80 0.47 0.65;
                0.30 0.67 0.90;
                0.00 0.45 0.70;
                0.95 0.90 0.25;
                0.35 0.70 0.90;
                0.50 0.50 0.50;
            ];
            nPal = size(palette, 1);
            idx = mod((0:n-1)', nPal) + 1;
            colors = palette(idx, :);
        end

        function lineStyles = comparisonLinestyles(n)
            lineStyles = cell(n, 1);
            if n >= 1
                lineStyles{1} = '-';
            end
            other = {'--', '-.', '--', ':', '-'};
            for i = 2:n
                lineStyles{i} = other{mod(i-2, numel(other)) + 1};
            end
        end

        function lw = comparisonLinewidth(i)
            widths = [4.0, 3.2, 3.2, 3.0, 2.1, 3.2];
            if i <= numel(widths)
                lw = widths(i);
            else
                lw = 3.0;
            end
        end

        function markers = comparisonMarkers(n)
            base = {'o', '+', '^', 's', 'v', 'd', 'p', 'h', 'x', '*'};
            markers = cell(n, 1);
            for i = 1:n
                markers{i} = base{mod(i-1, numel(base)) + 1};
            end
        end

        function markers = comparisonMarkersFor(labels)
            markers = FigureCommon.comparisonMarkers(max(numel(labels), 1));
            for i = 1:numel(labels)
                if FigureCommon.isArsLabel(labels{i})
                    markers{i} = 'x';
                elseif FigureCommon.isArrivalLabel(labels{i})
                    markers{i} = '*';
                end
            end
        end

        function markerSize = comparisonMarkerSize(marker)
            switch marker
                case '+'
                    markerSize = 10;
                case {'o', '^', 'v', 'd', 'p'}
                    markerSize = 9;
                case 's'
                    markerSize = 8;
                case 'h'
                    markerSize = 12;
                case '*'
                    markerSize = 14;
                case 'x'
                    markerSize = 11;
                otherwise
                    markerSize = 8.5;
            end
            markerSize = 0.85 * markerSize;
        end

        function out = blendWithWhite(color, keepWeight)
            if nargin < 2 || isempty(keepWeight)
                keepWeight = 0.55;
            end
            keepWeight = max(0, min(1, keepWeight));
            out = keepWeight .* color + (1 - keepWeight) .* [1 1 1];
        end

        function tf = isArsLabel(label)
            if isstring(label)
                label = char(label);
            end
            label = strtrim(label);
            tf = any(strcmpi(label, {'ARS', 'KV'})) || ...
                 startsWith(label, 'ARS', 'IgnoreCase', true) || ...
                 startsWith(label, 'KV', 'IgnoreCase', true);
        end

        function tf = isArrivalLabel(label)
            if isstring(label)
                label = char(label);
            end
            tf = contains(strtrim(label), 'arrival', 'IgnoreCase', true);
        end

        function key = legacyLabelKey(label)
            if isstring(label)
                label = char(label);
            end
            key = strtrim(label);
            if FigureCommon.isArsLabel(key)
                key = 'ARS';
            end
        end

        function [color, lineStyle, markerOffset, markerSizeMult, markerFaceWeight] = applyLabelStyleOverrides(label, color, lineStyle)
            markerOffset     = 0;
            markerSizeMult   = 1.0;
            markerFaceWeight = 0.55;
            if isstring(label), label = char(label); end
            if strcmpi(strtrim(label), 'Baseline')
                color = [0.02 0.16 0.39];
                markerSizeMult   = 1.05;
                markerFaceWeight = 1.0;
            elseif contains(label, 'Finite lives', 'IgnoreCase', true)
                markerOffset = 2;
            elseif FigureCommon.isArsLabel(label)
                color     = [0.50 0.50 0.50];
                lineStyle = '--';
            elseif FigureCommon.isArrivalLabel(label)
                color          = [0.00 0.60 0.45];
                lineStyle      = ':';
                markerSizeMult = 0.5;
            elseif contains(label, 'Nominal bonds', 'IgnoreCase', true)
                color          = [0.55 0.00 0.75];
                lineStyle      = '--';
                markerOffset   = 2;
            elseif contains(label, 'A/Y=1', 'IgnoreCase', true)
                color     = [0.95 0.65 0.10];
                lineStyle = '--';
            elseif contains(label, 'A/Y=4', 'IgnoreCase', true)
                color     = [0.70 0.35 0.00];
                lineStyle = '-.';
            elseif contains(label, 'Stochastic', 'IgnoreCase', true)
                color     = [0.35 0.35 0.35];
                lineStyle = '-.';
            end
        end

        function maybeClose(fig)
            global MATLAB_EXPORT_CLOSE_FIGURES;
            if isempty(MATLAB_EXPORT_CLOSE_FIGURES) || MATLAB_EXPORT_CLOSE_FIGURES
                close(fig);
            end
        end
    end
end
