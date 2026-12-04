# Writes the list of GE closures and the calibration each one uses.
from pathlib import Path
import json
import hashlib

CODE=Path(__file__).resolve().parent
WORK=CODE.parent
OUT=WORK/'results/paper_review'
MODEL=WORK/'results/na800/sd0.005'
CALIBRATION=WORK/'results/calibration'
LABOR=CALIBRATION/'labor/calibration.json'
SIZES=[1e-05,1.21682003624e-05,1.48065100059e-05,1.8016858042e-05,2.19232738556e-05,2.66766788875e-05,
       3.24607173706e-05,3.94988512873e-05,4.80629936548e-05,5.84840136808e-05,7.11645196465e-05,
       8.65944133752e-05,0.000105369817221,0.00012821610481,0.000156015925301,0.000189843303879,
       0.000231005135906,0.000281091677845,0.000342037985622,0.000416198674059,0.000506438885652,
       0.000616244983192,0.00074985924278,0.000912443750974,0.00111027983813,0.00135101075287,
       0.00164393695326,0.00200037542304,0.00243409689476,0.00296185787169,0.00360404800277,
       0.00438547782134,0.005533633728149,0.00649336212425,0.00790125313535,0.0096144031265,.01,
       0.0116989983608,0.0142355756094,0.0173221336289,0.02107791927,0.02564803449,0.0312090422576,
       0.0379757879309,0.0462096996463,.05,0.0562288883983,0.0684204380185,0.0832553598692,.1]


def file_info(path):
    return {'path':str(path.resolve()),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}


def calibration_case(path):
    m=json.loads(path.read_text())
    return {'source':file_info(path),**{k:m.get(k) for k in ('beta_mean','beta_sd','beta','beta_grid','chi','frisch','moments')}}


scenarios=[
 {'id':'ge1_baseline','label':'Baseline','monetary':'taylor','bond':'real','fiscal_rho':8.,'rigidity':'sticky_wages','labor':'union','kappa':.01,'paper_figures':['5','6','G.4','G.6','G.7']},
 {'id':'ge2_fixedr','label':'Constant real rate rule','monetary':'fixed_real','bond':'real','fiscal_rho':8.,'rigidity':'sticky_wages','labor':'union','kappa':.01,'paper_figures':['6','G.6']},
 {'id':'ge3_tightrule','label':'Faster fiscal adjustment','monetary':'taylor','bond':'real','fiscal_rho':16.,'rigidity':'sticky_wages','labor':'union','kappa':.01,'paper_figures':['6','G.6']},
 {'id':'ge4_nominal','label':'Nominal bonds','monetary':'taylor','bond':'nominal','fiscal_rho':8.,'rigidity':'sticky_wages','labor':'union','kappa':.01,'paper_figures':['6','G.6']},
 {'id':'ge5_ftpl','label':'FTPL','monetary':'fixed_nominal','bond':'nominal','fiscal_rho':0.,'rigidity':'sticky_wages','labor':'union','kappa':.01,'paper_figures':['6','G.6','G.8']},
 {'id':'ge6_flex_union','label':'Approx. flex prices, union','monetary':'taylor','bond':'real','fiscal_rho':8.,'rigidity':'sticky_wages','labor':'union','kappa':1e4,'paper_figures':['5']},
 {'id':'ge7_flex_hh','label':'Approx. flex prices, HH labor','monetary':'taylor','bond':'real','fiscal_rho':8.,'rigidity':'sticky_prices','labor':'household','kappa':1e4,'paper_figures':['G.5']},
 {'id':'ge8_stickyp_union','label':'Sticky prices-union labor','monetary':'taylor','bond':'real','fiscal_rho':8.,'rigidity':'sticky_prices','labor':'union','kappa':.01,'paper_figures':['6','G.6']},
 {'id':'ge9_stickyp_hh','label':'Sticky prices - HH labor','monetary':'taylor','bond':'real','fiscal_rho':8.,'rigidity':'sticky_prices','labor':'household','kappa':.01,'paper_figures':['6','G.6']},
]
for s in scenarios:
    s.update(horizon=200,plot_horizon=40,transfer_sizes_share_annual_gdp=SIZES,
             household_calibration='labor' if s['labor']=='household' else 'baseline',
             status='requires_revised_model_solve')
plan={
 'scope':'All current-paper GE numerical figures.',
 'primary_common_model':str(MODEL.resolve()),'sigma':.005,'n_a':800,'Euler_nodes':16,
 'source_files':[file_info(CODE/p) for p in ('run_ge_paper.py','transition_paths.py')],
 'source_calibrations':{'baseline':calibration_case(CALIBRATION/'baseline/calibration.json'),
                        **({'labor':calibration_case(LABOR)} if LABOR.exists() else {})},
 'shared_macro':{'Y_ss':1.,'tax_rate':.274,'transfer_ss':.14,'r_ss':1.02**.25-1,'phi_pi':1.5,'frisch':1.,'eis':1.,'union_markup':1.},
 'new_stationary_closure':{
   'B_ss':'A_ss of the corresponding revised household model',
   'G':'tax_rate*Y_ss-transfer_ss-r_ss*B_ss',
   'C_ss':'Y_ss-G; verify against household consumption',
   'chi_union':'(1-tax_rate)/(C_ss*Y_ss) for frisch=eis=1 and union markup1',
   'betas':'Household calibrations of calibration.py (A/Y=1, MPC=.25; labor also effective output=1).',
   'timing':'Household r input is current ex-post return; r_ante is next-period real return.'},
 'equations':{
   'real_bonds':'r_post[t]=r_ante[t-1], with r_ante[-1]=r_ss',
   'nominal_bonds':'1+r_post[t]=(1+i[t-1])/(1+pi[t]), with i[-1]=r_ss',
   'fisher':'1+r_ante[t]=(1+i[t])/(1+pi[t+1])',
   'taylor':'i[t]=r_ss+phi_pi*pi[t]+eps_monetary[t]',
   'fixed_real':'r_ante[t]=r_ss; i[t]=(1+r_ss)*(1+pi[t+1])-1',
   'fixed_nominal':'i[t]=r_ss',
   'fiscal_rule':'transfer[t]=transfer_ss-rho*r_ss*(B[t-1]-B_ss)+eps_fiscal[t]',
   'budget':'B[t]=(1+r_post[t])*B[t-1]+G+transfer[t]-tax_rate[t]*Y[t]',
   'sticky_wage_PC':'pi[t]=kappa*(chi*N[t]-(1-tax_rate[t])/(Y[t]-G))+beta_mean*pi[t+1]',
   'sticky_price_PC':'pi[t]=kappa*(W[t]-1)+beta_mean*pi[t+1]',
   'union_flex_wage':'chi*N[t]-(1-tax_rate[t])*W[t]/(Y[t]-G)=0',
   'stickyprice_income':'Wage income=(1-tax_rate)*W*Y and aftertax dividends=(1-tax_rate)*(1-W)*Y are both distributed by effective e; total risky household income is (1-tax_rate)*Y*e, not a uniform dividend transfer.',
   'household_labor':'n_i=(aftertax_wage*e_i/(chi*c_i))^frisch; requires genuine endogenous-labor household policies.'},
 'scenarios':scenarios,
 'targeting':{'paper_figures':['G.1','G.2','G.3'],'closure':'ge1_baseline',
   'groups':[1.,.5,.2],'recipient_share_grid':[k/10 for k in range(1,11)],
   'share_grid_transfer':.01,'additional_legacy_share_grid_transfer':.005,
   'selection':'Bottom p of actual baseline current earnings base[z,k]*exp(xi), using continuous mixture CDF threshold.',
   'load':'1/p below cutoff, zero above; integrate exact threshold split. Initial aggregate transfer is4*size.',
   'repayment':'Future fiscal-rule adjustment is uniform; target only unexpected initial transfer.',
   'income_not_asset_targeting':True},
 'contraction_expansion':{'paper_figure':'G.4','closure':'ge1_baseline','shock':'signed one-time transfer','max_abs_share_annual_gdp':.035},
 'other_shocks':{
   'paper_figure':'H.1','horizon':200,'plot_horizon':32,
   'sizes_raw':[-.05+.005*k for k in range(21)],'paper_plots_positive_half':True,
   'monetary':{'monetary':'taylor','debt':'fixed_B_ss','transfer':'residual budget accounting','input_t0':'eps_monetary=-size/4; rate shock is annualized'},
   'tfp':{'monetary':'taylor','debt':'fixed_B_ss','transfer':'residual budget accounting','input_t0':'Z=1+size; N=Y/Z; wage bill=Y (existing source implementation)'},
   'beta':{'monetary':'taylor','debt':'fixed_B_ss','transfer':'residual budget accounting','input_t0':'beta multiplier=1-size'},
   'tau':{'monetary':'taylor','debt':'endogenous fiscal_rule_rho8','input_t0':'tax_rate=.274-4*size; size is ex-ante annual-GDP revenue share'}}}
OUT.mkdir(parents=True,exist_ok=True)
(OUT/'ge_scenario_plan.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
print('Wrote GE scenario plan:',len(scenarios),'closures')
