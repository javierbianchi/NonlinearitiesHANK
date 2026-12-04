function root = targetingShareComparisonRoot()

repoRoot = FigureCommon.repoRoot();
artRoot = getenv('SMALL_IS_SMALL_ARTIFACT_ROOT');

if ~isempty(artRoot)
    candidates = {
        fullfile(artRoot, 'targeting_share_comparison', 'full_Range_shocks')
        fullfile(artRoot, 'targeting_share_comparison')
    };
    strict = true;
else
    candidates = {
        fullfile(repoRoot, 'targeting_share_comparison', 'full_Range_shocks')
        fullfile(repoRoot, 'targeting_share_comparison')
    };
    strict = false;
end

for i = 1:numel(candidates)
    cand = candidates{i};
    hasCsv = isfile(fullfile(cand, 'pe_targeting_share_comparison.csv')) || ...
        isfile(fullfile(cand, 'ge_targeting_share_comparison.csv'));
    hasFigDir = isfolder(fullfile(cand, 'figures'));
    if hasCsv || hasFigDir
        root = cand;
        return;
    end
end

if strict
    root = '';
    warning('targetingShareComparisonRoot:missingForRoot', ...
        ['No targeted-stimulus artifacts under %s -- the targeting figures are ' ...
         'SKIPPED rather than built from a different process''s data. Run the ' ...
         'targeted-stimulus experiment for this artifact root to produce them.'], ...
        artRoot);
else
    root = candidates{1};
    warning('targetingShareComparisonRoot:missing', ...
        'No targeted-stimulus artifacts found at %s or %s.', candidates{1}, candidates{2});
end
end
