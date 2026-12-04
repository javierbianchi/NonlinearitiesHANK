function report = make_current_orders4_panels(show, strict, labels, includeGrid)
if nargin < 1, show = false; end
if nargin < 2, strict = true; end
allLabels = {'sd0.005', 'sd0.01', 'na400', 'na3200'};
if nargin < 3 || isempty(labels), labels = allLabels; end
if ischar(labels) || isstring(labels), labels = cellstr(labels); end
assert(iscell(labels) && all(ismember(labels, allLabels)) && numel(unique(labels)) == numel(labels), ...
    'Requested current-panel labels are invalid or duplicated.');
if nargin < 4, includeGrid = true; end
assert(isscalar(includeGrid), 'includeGrid must be scalar.');
here = fileparts(mfilename('fullpath'));
work = fileparts(fileparts(here));
addpath(fullfile(work, 'matlab', 'final-figures-hank'));
root = fullfile(work, 'output', 'current_paper_figures');
outDir = fullfile(root, 'pdf');
if ~isfolder(outDir), mkdir(outDir); end
prepFile = fullfile(root, 'preparation_status.json');
assert(isfile(prepFile), 'Run code/prepare_current_paper_figures.py first.');
prep = jsondecode(fileread(prepFile));
assert(strcmp(char(prep.run_root), work), 'Current-panel preparation is from another run.');
outputs = repmat(struct('name', '', 'file', '', 'status', '', 'message', '', 'source_manifest', ''), 1, numel(labels)+logical(includeGrid));
for i = 1:numel(labels)
    label = labels{i};
    stem = strrep(['orders4_' label '_narrow'], '.', 'p');
    outputs(i).name = label;
    outputs(i).file = fullfile(outDir, [stem '.pdf']);
    try
        items = prep.cases;
        if ~iscell(items), items = num2cell(items); end
        index = find(cellfun(@(entry) strcmp(entry.case, label), items), 1);
        assert(~isempty(index), 'Case absent from preparation status.');
        item = items{index};
        assert(strcmp(item.status, 'ready'), 'Current exact C1-C4/response input is unavailable.');
        data = jsondecode(fileread(fullfile(root, 'curves', label, 'curves_narrow1.json')));
        assert(data.meta.all_polynomial_terms_from_same_case, 'A mixed-case polynomial was rejected.');
        assert(all(isfield(data.series, {'nonlinear', 'linear', 'second', 'third', 'fourth'})), 'A genuine fourth-order curve is required.');
        assert(isfield(data.meta, 'series_grid_sizes') && isfield(data.meta, 'polynomial_coefficients'), ...
            'Per-series grid/coefficient provenance is required; rerun the curve exporter.');
        names = {'linear', 'second', 'third', 'fourth'};
        for order = 1:4
            series = data.series.(names{order});
            coefficients = data.meta.polynomial_coefficients.(names{order})(:);
            assert(numel(coefficients) == order && all(isfinite(coefficients)), 'Polynomial coefficient provenance is incomplete.');
            delta = data.meta.annual_gdp*series.x(:)/100;
            expected = zeros(size(delta));
            for k = 1:order, expected = expected + coefficients(k)*delta.^k/factorial(k); end
            expected = 100/data.meta.annual_gdp*expected;
            assert(max(abs(expected-series.y(:))) < 1e-12*max(1,max(abs(expected))), ...
                'Curve differs from its complete same-case polynomial.');
        end
        if strcmp(label, 'sd0.005')
            grids = data.meta.series_grid_sizes;
            assert(isequal([grids.nonlinear grids.linear grids.second grids.third grids.fourth], ...
                [800 800 800 800 10000]), 'Baseline series must use grids800/800/800/800/10000.');
            fine = data.meta.fourth_order_source;
            assert(fine.n_a == 10000 && abs(fine.sigma-0.005) < 1e-14 && fine.all_polynomial_terms_from_same_case, ...
                'Baseline fourth line requires the complete matched10000 model polynomial.');
            assert(isequal(fine.coefficients(:), data.meta.polynomial_coefficients.fourth(:)), ...
                'Baseline fourth line mixes fine and coarse coefficients.');
        else
            grids = cell2mat(struct2cell(data.meta.series_grid_sizes));
            assert(all(grids == data.meta.n_a), 'Nonbaseline robustness panels must use their own case for every series.');
        end
        make_orders5_appendix({label}, show, {'narrow1'}, fullfile(root, 'curves'), outDir, 'orders4');
        assert(isfile(outputs(i).file), 'Expected current figure was not written.');
        outputs(i).source_manifest = fullfile(outDir, [stem '.source.json']);
        source = struct('run_root', work, 'figure', stem, 'curve_file', ...
            fullfile(root, 'curves', label, 'curves_narrow1.json'), ...
            'series_grid_sizes', data.meta.series_grid_sizes, 'curve_provenance', data.meta);
        fid = fopen(outputs(i).source_manifest, 'w');
        assert(fid >= 0, 'Cannot write current-panel source provenance.');
        fprintf(fid, '%s', jsonencode(source)); fclose(fid);
        outputs(i).status = 'ready';
    catch err
        outputs(i).status = 'unavailable';
        outputs(i).message = err.message;
    end
end
if includeGrid
gridIndex = numel(labels)+1;
outputs(gridIndex).name = 'grid_pe';
outputs(gridIndex).file = fullfile(outDir, 'nr_lnl_grid_pe.pdf');
try
    assert(strcmp(prep.grid_pe.status, 'ready'), 'Fresh 640/800/960 grid input is unavailable.');
    gridCsv = fullfile(root, 'grid_pe.csv');
    grid = readtable(gridCsv);
    assert(isequal(grid.Properties.VariableNames, {'x', 'r640', 'r800', 'r960'}), 'Current caption requires exactly 640/800/960 grids.');
    run_nr_grid_pe_large(gridCsv, outDir);
    assert(isfile(outputs(gridIndex).file), 'Expected fresh grid panel was not written.');
    outputs(gridIndex).status = 'ready';
catch err
    outputs(gridIndex).status = 'unavailable';
    outputs(gridIndex).message = err.message;
end
end
report = struct('run_root', work, 'outputs', outputs, 'complete', all(strcmp({outputs.status}, 'ready')));
if includeGrid && isequal(labels, allLabels)
    reportName = 'render_status.json';
else
    reportName = ['render_subset_' strrep(strjoin(labels, '_'), '.', 'p') '.json'];
end
fid = fopen(fullfile(root, reportName), 'w');
assert(fid >= 0, 'Cannot write current-panel render status.');
fprintf(fid, '%s', jsonencode(report)); fclose(fid);
for i = 1:numel(outputs)
    fprintf('[current-paper] %s: %s %s\n', outputs(i).name, outputs(i).status, outputs(i).message);
end
if strict && ~report.complete
    error('currentPaper:incomplete', 'Current-panel coverage is incomplete; see output/current_paper_figures/render_status.json.');
end
end
