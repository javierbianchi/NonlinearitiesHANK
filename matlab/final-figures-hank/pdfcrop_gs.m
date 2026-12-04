function pdfcrop_gs(src, dst, margin)

if nargin < 3 || isempty(margin), margin = 5; end

pdfcropExe = 'pdfcrop';

if isscalar(margin)
    marginStr = sprintf('%d', margin);
else
    marginStr = sprintf('"%d %d %d %d"', margin(1), margin(2), margin(3), margin(4));
end
perlBin = '';
perlCandidates = { ...
    'C:\Program Files\Git\usr\bin', ...
    fullfile(getenv('LOCALAPPDATA'), 'Programs', 'Git', 'usr', 'bin')};
for i = 1:numel(perlCandidates)
    if isfolder(perlCandidates{i})
        perlBin = perlCandidates{i};
        break;
    end
end

if isempty(perlBin)
    cmd = sprintf('"%s" --margins %s "%s" "%s"', ...
        pdfcropExe, marginStr, src, dst);
else
    cmd = sprintf('set PATH=%s;%%PATH%% && "%s" --margins %s "%s" "%s"', ...
        perlBin, pdfcropExe, marginStr, src, dst);
end
[status, out] = system(cmd);
if status ~= 0
    warning('pdfcrop_gs: pdfcrop failed for %s — copying unchanged.\n%s', src, out);
    copyfile(src, dst);
end
end
