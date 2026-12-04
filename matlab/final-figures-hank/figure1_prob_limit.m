function yTop = figure1_prob_limit(peMainDir)
xMaxModel = 2.5;
inputs = {'figure1a_wealth_mpc_panel_data.csv', 'wealth_distribution'; ...
          'mpc_hist_marginal_bins.csv',          'share'};
pMax = 0;
for i = 1:size(inputs, 1)
    f = fullfile(peMainDir, inputs{i, 1});
    if ~isfile(f), continue; end
    df = FigureCommon.readCsv(f);
    if ~ismember(inputs{i, 2}, df.Properties.VariableNames), continue; end
    v = df.(inputs{i, 2});
    ok = isfinite(v);
    if i == 1
        v = v / sum(v(ok));
        v = [v(ok); sum(v(ok & df.asset > xMaxModel))];
    else
        v = v(ok);
    end
    pMax = max([pMax; v(:)]);
end
yTop = max(0.20, ceil(1.05 * pMax / 0.05) * 0.05);
end
