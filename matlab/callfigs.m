function report = callfigs(mode, part)
if nargin < 1 || isempty(mode), mode = 'strict'; end
if nargin < 2 || isempty(part), part = 'all'; end
here = fileparts(mfilename('fullpath'));
addpath(here, '-begin');
expected = char(java.io.File(fullfile(here, 'callfigs_paper.m')).getCanonicalPath());
actual = which('callfigs_paper');
assert(~isempty(actual) && strcmpi(char(java.io.File(actual).getCanonicalPath()), expected), ...
    'callfigs:shadowedDriver', 'callfigs must resolve the driver from this same replication bundle.');
report = callfigs_paper(mode, part);
end
