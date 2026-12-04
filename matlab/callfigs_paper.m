function report = callfigs_paper(mode, part)
if nargin < 1 || isempty(mode), mode = 'strict'; end
if nargin < 2 || isempty(part), part = 'all'; end
mode = validatestring(mode, {'strict', 'available', 'audit'});
part = char(part);
auditOnly = strcmp(mode, 'audit');
here = fileparts(mfilename('fullpath'));
work = fileparts(here);
assert(isfile(fullfile(work, 'code', 'run_paper.py')) && ...
    isfolder(fullfile(work, 'inputs', 'figure_layout')) && ...
    isfile(fullfile(work, 'inputs', 'current_paper_figure_map.csv')), ...
    'callfigs:wrongBundle', 'The figure driver requires this bundle''s code and supplied inputs.');
addpath(genpath(here), '-begin');
rootEnv = {'SMALL_IS_SMALL_WORK', 'SMALL_IS_SMALL_ARTIFACT_ROOT', ...
    'SMALL_IS_SMALL_INCOME_PROCESS', 'SMALL_IS_SMALL_FIGURE_DIR', 'NR_FIG_OUT'};
previous = cellfun(@getenv, rootEnv, 'UniformOutput', false);
oldVisible = get(groot, 'defaultFigureVisible');
cleanup = onCleanup(@() restoreState(rootEnv, previous, oldVisible));
if ~isempty(previous{1}) && ~strcmpi(previous{1}, work)
    fprintf('[callfigs] Overriding a different SMALL_IS_SMALL_WORK; numerical inputs are locked to %s.\n', work);
end
setenv(rootEnv{1}, work);
setenv(rootEnv{2}, fullfile(work, 'results', 'paper_matlab_root'));
setenv(rootEnv{3}, 'a2r3_estarr_tauchen');
setenv(rootEnv{4}, ''); setenv(rootEnv{5}, '');
set(groot, 'defaultFigureVisible', 'off');
for name = {'FigureCommon', 'make_fig4_orders', 'make_current_orders4_panels'}
    assert(insideRoot(which(name{1}), work), 'callfigs:shadowedCode', ...
        'A required function is shadowed by code outside this replication bundle: %s.', name{1});
end
mapFile = fullfile(work, 'inputs', 'current_paper_figure_map.csv');
map = readtable(mapFile, 'TextType', 'string', 'VariableNamingRule', 'preserve');
assert(height(map) == 62 && numel(unique(lower(map.paper_file))) == 62, ...
    'callfigs:badContract', 'The current-paper contract must contain exactly 62 unique assets.');
for i = 1:height(map)
    generated = char(map.generated(i));
    assert(isempty(regexp(generated, '(^|[\\/])\.\.([\\/]|$)|^[\\/]|:', 'once')), ...
        'callfigs:externalInput', 'Producer paths must be relative to this replication bundle.');
    assert(~startsWith(strrep(generated, '\', '/'), {'paper_figures/', 'figures/'}), ...
        'callfigs:collectedInput', 'Collected or placeholder PDFs cannot count as numerical producers.');
    assert(insideRoot(fullfile(work, generated), work), 'callfigs:externalInput', 'Producer path escapes this replication bundle.');
end
assert(ismember('layer', map.Properties.VariableNames), 'callfigs:badContract', ...
    'The figure map needs a layer column.');
layerOf = cellstr(map.layer);
switch part
    case 'all', selected = (1:height(map)).';
    case 'main', selected = find(~strcmp(layerOf, 'appendix'));
    otherwise
        assert(ismember(part, unique(layerOf)), 'callfigs:badLayer', 'Unknown layer: %s.', part);
        selected = find(strcmp(layerOf, part));
end
partAssets = struct('generated', cellstr(map.generated(selected)));
draws = @(name) ~isempty(groupAssets(name, partAssets));
started = now;
runId = datestr(started, 'yyyymmddTHHMMSSFFF');
logDir = fullfile(work, 'logs_run_paper', ['callfigs_' runId]);
if ~isfolder(logDir), mkdir(logDir); end
before = arrayfun(@(i) fileState(fullfile(work, char(map.generated(i)))), 1:height(map));
groups = repmat(emptyGroup(), 0, 1);
fprintf('[callfigs] Numerical run root: %s\n', work);
fprintf('[callfigs] Current contract: %d unique assets; part: %s (%d assets); mode: %s.\n', ...
    height(map), part, numel(selected), mode);
if ~auditOnly
    previewFlag = {};
    if strcmp(mode, 'available'), previewFlag = {'--allow-incomplete'}; end
    groups(end+1) = pythonGroup(work, 'prepare_paper_figure_inputs.py', [previewFlag {'--layer', part}], logDir);
    if draws('mixed_grid_figure4')
        mixedFlag = {};
        if strcmp(mode, 'available'), mixedFlag = {'--allow-pending-fourth'}; end
        groups(end+1) = pythonGroup(work, 'prepare_mixed_grid_orders.py', mixedFlag, logDir);
    end
    if draws('current_appendix_panels')
        groups(end+1) = pythonGroup(work, 'prepare_current_paper_figures.py', previewFlag, logDir);
    end
    plots = {
        'partial_equilibrium',        @() localScript(fullfile(here, 'runners', 'run_pe_figures.m'))
        'general_equilibrium',        @() run_ge_figures()
        'grid_and_difference_panels', @() run_nr_figures()
        'noise_panels',               @() run_nr_sigma_figures()
        'higher_order_robustness',    @() run_higher_order_figures()
        'mixed_grid_figure4',         @() mixedFigure(work, logDir)
        'current_appendix_panels',    @() make_current_orders4_panels(false, false)
        'finite_difference_panels',   @() make_fd_exact_figure()
        'shock_legend',               @() make_shocks_legend_2x3()};
    for k = 1:size(plots, 1)
        if draws(plots{k, 1}), groups(end+1) = plotGroup(plots{k, 1}, plots{k, 2}, logDir); end
    end
end
[fineReady, fineReason] = fourthReady(work);
assets = repmat(struct('figure', '', 'paper_file', '', 'generated', '', 'source', '', ...
    'exists', false, 'fresh', false, 'sha256', '', 'bytes', 0, 'status', '', 'reason', ''), numel(selected), 1);
for j = 1:numel(selected)
    i = selected(j); a = j;
    file = fullfile(work, char(map.generated(i))); state = fileState(file);
    fresh = state.exists && state.modified >= started-2/86400 && ...
        (~before(i).exists || state.modified > before(i).modified+1e-12 || ~strcmp(state.sha256, before(i).sha256));
    assets(a).figure = char(map.figure(i)); assets(a).paper_file = char(map.paper_file(i));
    assets(a).generated = char(map.generated(i)); assets(a).source = file;
    assets(a).exists = state.exists; assets(a).fresh = fresh;
    assets(a).sha256 = state.sha256; assets(a).bytes = state.bytes;
    generated = strrep(char(map.generated(i)), '\', '/');
    pending = '';
    if startsWith(generated, 'output/fig4_orders/pdf/') && ~fineReady
        pending = fineReason;
    elseif startsWith(generated, 'output/current_paper_figures/pdf/')
        pending = currentPending(file, work);
    end
    if ~state.exists
        assets(a).status = 'missing'; assets(a).reason = 'Required current-run producer output is missing.';
    elseif ~isempty(pending)
        assets(a).status = 'pending'; assets(a).reason = pending;
    elseif auditOnly
        assets(a).status = 'available_unverified'; assets(a).reason = 'Audit only; freshness was not established by this invocation.';
    elseif ~fresh
        assets(a).status = 'stale'; assets(a).reason = 'The required output was not freshly written by this invocation.';
    else
        assets(a).status = 'ready';
    end
end
for i = 1:numel(groups)
    if ~any(strcmp(groups(i).status, {'failed', 'reported_errors'})) || ~strcmp(groups(i).kind, 'plot'), continue; end
    owned = groupAssets(groups(i).name, assets);
    if ~isempty(owned) && all(strcmp({assets(owned).status}, 'ready'))
        groups(i).status = 'optional_tail_failed';
        groups(i).required_failure = false;
        groups(i).message = sprintf('All %d registered current outputs for this group are independently fresh and ready; the reported failure is outside the required current contract. Inspect reported_errors and the group log.', numel(owned));
    end
end
failedGroups = false;
if ~isempty(groups), failedGroups = any([groups.required_failure]); end
complete = ~auditOnly && all(strcmp({assets.status}, 'ready')) && ~failedGroups;
report = struct('run_root', work, 'mode', mode, 'part', part, 'map', mapFile, 'started_local', datestr(started, 31), ...
    'numerical_artifact_root', getenv('SMALL_IS_SMALL_ARTIFACT_ROOT'), 'expected_assets', numel(selected), ...
    'groups', groups, 'assets', assets, 'fine_fourth_ready', fineReady, 'fine_fourth_reason', fineReason, ...
    'complete', complete, 'strict_completion_verified', complete, 'log_directory', logDir);
coverageName = 'paper_figure_coverage';
if ~strcmp(part, 'all'), coverageName = [coverageName '_' part]; end
out = fullfile(work, 'output', [coverageName '.json']);
writeJson(out, report); writeJson(fullfile(logDir, 'coverage.json'), report);
if auditOnly
    fprintf('[callfigs] Audit: %d of %d producer files exist; no freshness claim is made.\n', sum([assets.exists]), numel(selected));
else
    fprintf('[callfigs] %d of %d %s assets are fresh and ready.\n', sum(strcmp({assets.status}, 'ready')), numel(selected), part);
end
fprintf('[callfigs] Full coverage report: %s\n', out);
if strcmp(mode, 'strict') && ~complete
    error('callfigs:incomplete', 'Current-paper figures are incomplete, stale, pending, or a required setup failed. See %s.', out);
end
end

function group = emptyGroup()
group = struct('name', '', 'kind', '', 'status', '', 'required_failure', false, 'exit_code', 0, 'message', '', 'log_file', '', 'reported_errors', {{}});
end
function group = pythonGroup(work, script, args, logDir)
group = emptyGroup(); group.name = script; group.kind = 'python';
python = getenv('SMALL_IS_SMALL_PYTHON'); if isempty(python), python = 'python'; end
file = fullfile(work, 'code', script); group.log_file = fullfile(logDir, [script '.txt']);
output = '';
try
    assert(isfile(file), 'Required pure-export preprocessor is missing: %s.', file);
    command = [quoted(python) ' ' quoted(file)];
    for i = 1:numel(args), command = [command ' ' quoted(args{i})]; end
    [code, output] = system(command); group.exit_code = code; writeText(group.log_file, output);
    fprintf('%s', output);
    if code ~= 0, error('callfigs:preprocessor', 'Preprocessor %s failed with exit code %d.', script, code); end
    group.status = 'ready';
catch err
    group.status = 'failed'; group.required_failure = true; group.message = getReport(err, 'extended', 'hyperlinks', 'off');
    writeText(group.log_file, [output newline group.message]);
end
fprintf('[callfigs] %s: %s.\n', group.name, group.status);
end
function group = plotGroup(name, action, logDir)
group = emptyGroup(); group.name = name; group.kind = 'plot'; group.log_file = fullfile(logDir, [name '.txt']);
try
    failure = [];
    output = evalc('try, action(); catch caught, failure = caught; end');
    if ~isempty(failure), output = [output newline getReport(failure, 'extended', 'hyperlinks', 'off')]; end
    writeText(group.log_file, output); fprintf('%s', output);
    group.reported_errors = regexp(output, '(?m)^[^\r\n]*(?:[ \t]ERROR(?:[ \t]|:)|[ \t]NO OUTPUT(?:[ \t]|:)|[ \t]FAILED:)[^\r\n]*', 'match');
    if ~isempty(failure)
        group.status = 'failed'; group.required_failure = true; group.message = failure.message;
    elseif ~isempty(group.reported_errors)
        group.status = 'reported_errors'; group.required_failure = true; group.message = 'The runner reported internal errors; required assets are checked individually.';
    else
        group.status = 'ready';
    end
catch err
    group.status = 'failed'; group.required_failure = true; group.message = getReport(err, 'extended', 'hyperlinks', 'off'); writeText(group.log_file, group.message);
end
fprintf('[callfigs] %s: %s.\n', group.name, group.status);
end
function mixedFigure(work, logDir)
root = fullfile(work, 'output', 'fig4_orders'); [ready, ~] = fourthReady(work);
fourth = fullfile(root, 'fourth_na10000');
if ~ready
    fourth = fullfile(logDir, 'unavailable_fourth'); mkdir(fourth);
end
make_fig4_orders(false, root, '', [-0.5 3.555945558539686], 0:3, false, false, fourth);
make_fig4_legend('', 10, ready);
end
function [ready, reason] = fourthReady(work)
ready = false; reason = 'The matched 10000-node fourth-order result is pending.';
try
    file = fullfile(work, 'output', 'fig4_orders', 'source_manifest.json');
    source = jsondecode(fileread(file));
    assert(~source.fourth_order_pending && isstruct(source.fourth), 'Fourth-order preparation is pending.');
    assert(source.fourth.n_a == 10000 && source.baseline.n_a == 800, 'Incorrect mixed-grid sizes.');
    assert(strcmp(source.fourth.economic_inputs_sha256, source.baseline.economic_inputs_sha256), 'Economic inputs differ across grids.');
    assert(insideRoot(source.fourth.source_case, work) && insideRoot(source.fourth.coefficient_source, work), 'Fourth-order data escapes this replication bundle.');
    cache = jsondecode(fileread(source.fourth.coefficient_source));
    assert(isfield(cache, 'model_sha256') && strcmp(cache.model_sha256, source.fourth.source_sha256), 'Fourth-order model hash has not been validated.');
    for name = {'curves_full.json', 'curves_narrow1.json'}
        panel = jsondecode(fileread(fullfile(work, 'output', 'fig4_orders', 'fourth_na10000', name{1})));
        assert(isfield(panel.series, 'fourth'), 'Fourth-order series is missing.');
    end
    ready = true; reason = '';
catch err
    reason = ['Matched 10000-node fourth order is not ready: ' err.message];
end
end
function reason = currentPending(file, work)
reason = '';
try
    state = jsondecode(fileread(fullfile(work, 'output', 'current_paper_figures', 'render_status.json')));
    entries = state.outputs; if iscell(entries), entries = [entries{:}]; end
    [~, name, ext] = fileparts(file); name = [name ext];
    index = find(arrayfun(@(e) sameBasename(e.file, name), entries), 1);
    assert(~isempty(index) && strcmp(entries(index).status, 'ready'), 'Current exact-case producer is incomplete.');
catch err
    reason = err.message;
end
end
function yes = sameBasename(file, name)
[~, base, ext] = fileparts(file); yes = strcmp([base ext], name);
end
function ids = groupAssets(name, assets)
generated = strrep({assets.generated}, '\', '/');
switch name
    case 'partial_equilibrium', mask = startsWith(generated, 'plots/paper_pe_main/');
    case 'general_equilibrium', mask = startsWith(generated, 'plots/paper_ge/');
    case 'grid_and_difference_panels', mask = endsWith(generated, '/nr_lnl_grid_ge.pdf');
    case 'noise_panels', mask = contains(generated, '/nr_sigma_');
    case 'higher_order_robustness', mask = contains(generated, '/lnl_ratio_2b_');
    case 'mixed_grid_figure4', mask = startsWith(generated, 'output/fig4_orders/pdf/');
    case 'current_appendix_panels', mask = startsWith(generated, 'output/current_paper_figures/pdf/');
    case 'finite_difference_panels', mask = startsWith(generated, 'output/fd_exact/');
    case 'shock_legend', mask = endsWith(generated, '/ge_shocks_combined_double_legend_2x3.pdf');
    otherwise, mask = false(size(generated));
end
ids = find(mask);
end
function state = fileState(file)
state = struct('exists', false, 'modified', -Inf, 'sha256', '', 'bytes', 0);
d = dir(file); if isempty(d) || d(1).isdir, return; end
state.exists = true; state.modified = d(1).datenum; state.bytes = d(1).bytes;
fid = fopen(file, 'rb'); assert(fid >= 0, 'Cannot read producer output: %s.', file); closeFile = onCleanup(@() fclose(fid));
data = fread(fid, Inf, '*uint8'); engine = java.security.MessageDigest.getInstance('SHA-256'); engine.update(data);
state.sha256 = lower(reshape(dec2hex(typecast(engine.digest(), 'uint8'), 2).', 1, []));
end
function yes = insideRoot(path, root)
if isempty(path), yes = false; return; end
path = char(java.io.File(char(path)).getCanonicalPath()); root = char(java.io.File(root).getCanonicalPath());
yes = strcmpi(path, root) || startsWith(lower(path), [lower(root) filesep]);
end
function result = quoted(text)
assert(~contains(text, '"') && ~contains(text, newline), 'Invalid executable or argument.'); result = ['"' char(text) '"'];
end
function writeText(file, text)
fid = fopen(file, 'w'); assert(fid >= 0, 'Cannot write status log: %s.', file); cleanup = onCleanup(@() fclose(fid));
fprintf(fid, '%s', text);
end
function writeJson(file, value)
folder = fileparts(file); if ~isfolder(folder), mkdir(folder); end
writeText(file, jsonencode(value));
end
function localScript(path)
run(path);
end
function restoreState(names, values, visible)
for i = 1:numel(names), setenv(names{i}, values{i}); end
set(groot, 'defaultFigureVisible', visible);
end
