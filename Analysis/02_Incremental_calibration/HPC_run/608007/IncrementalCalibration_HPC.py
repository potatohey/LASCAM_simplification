# Load libraries
import pandas as pd
import numpy as np
from scipy import optimize
from matplotlib import pyplot as plt
import OFs
import lascamModel as lascam
import cma
import os

slurm_task = int(os.environ.get("slurm_task", 1))

id = 2
catch_list = ['617058', '608007', '609002', '610001', '613002', '614030', '616001']
area_list = [56.2, 24.2, 617.9, 442.9, 147.1, 469.3, 514.4]

catchment_name = catch_list[id - 1]
area = area_list[id - 1]

# read data
df = pd.read_excel('inputs/'+ catchment_name + '.xlsx')

if id == 2:
    df = pd.read_excel('inputs/'+ 'inputs_Record_Brook.xlsx')
    df = df.rename(columns={
        "Date": "date",
        "P": "precipitation",
        "PET": "pet",
        "Q_ML": "runoff"
    })
    area = 24.5

# convert dates to datetime and set as index
df["date"] = pd.to_datetime(df["date"])
df = df.set_index("date")

# divide runoff by area ML -> mm
df["runoff"] = df["runoff"] / area

obs = np.array(df["runoff"])
precip = np.array(df["precipitation"])
pet = np.array(df["pet"])

#   Obj fns
def obj_fn_lite(x):
    
    # update the parameters
    pars_lite.update(parameters_to_calibrate, x)

    # run the model
    sim_lite = lascam.lascam(data, pars_lite)

    # calculate and return the objective function
    return -OFs.split_trotter(data.runoff, sim_lite, years, data.dates_filt)



## LASCAM Lite

# set up parameter names to include in calibration

param_names = [
    'amn','amx','bmx','fmx','fs','td','alphag','alphaa',
    'alphab','alphac','alphaf','alphass','betag','betaa',
    'betab','betaf','gammaa','gammab','gammaf','deltab',
    'deltaf','mu'
]  # FOR SAVING PURPOSE

# pars_ranking = ['amn', 'gammaa', 'mu', 'gammaf', 'amx', 'td', 'alphaa', 'fs', 'alphab', 'betag', 'alphaf', 
#                 'fmx', 'betaf', 'deltab', 'bmx', 'deltaf', 'betab', 'alphass', 'gammab', 'alphac',
#                 'betaa', 'alphag']  # sobol order

# we found robust default values for alphag, betaa, alphac, alphass, betab, deltaf, bmx
# no robust default value could be identified for gammab, deltab and betaf
# but we still assign them possible values to complete the knockout process from 22-12 pars (See lascamModel.py)
# but we adjusted the final knockout order of gammab to avoid fixing it early at a poorly supported value

pars_ranking = ['amn', 'gammaa', 'mu', 'gammaf', 'amx', 'td', 'alphaa', 'fs', 'alphab', 'betag', 'alphaf', 
                'fmx', 'betaf', 'deltab', 'gammab', 'bmx', 'deltaf', 'betab', 'alphass', 'alphac',
                'betaa', 'alphag']

parameters_to_calibrate = pars_ranking[:-slurm_task]  # taking out parameters from the least important ones

n_pars = len(parameters_to_calibrate)
print("n paras to calibrate: ", n_pars)

# set bounds and parameters
bounds_lite = lascam.ParameterBounds()
pars_lite = lascam.Parameters()

# Put the parameter bounds in the form needed for DE
bounds_vector = []
for n in parameters_to_calibrate:
    bounds_vector.append(bounds_lite.bnd[n])

# Set up the data object for model
first_valid_idx = df.index[~np.isnan(df.runoff)][0]  # the first day when runoff not NaN
min_start = df.index[0] + pd.DateOffset(years=15)  # assume min warm up duration is 15 years
obj_fn_calc_start = max(first_valid_idx, min_start)

# prepare data
data = lascam.Data(df, obj_fn_calc_start=obj_fn_calc_start)

dates_np = data.dates
dates_pd = pd.to_datetime(dates_np).year
years = dates_pd - min(dates_pd) + 1



# CMA-ES with 29 restarts (30 runs total)
best_result = None
bounds = np.array(bounds_vector)
lower_bounds = bounds[:, 0].tolist()
upper_bounds = bounds[:, 1].tolist()

for restart in range(30):
    print(f"\n--- CMA-ES Run {restart + 1}/30 ---")

    if restart == 0:
        # First run: start from midpoint of bounds
        x0 = ((bounds[:, 0] + bounds[:, 1]) / 2).tolist()
    else:
        # Subsequent runs: random start within bounds
        x0 = (bounds[:, 0] + np.random.rand(len(bounds)) * (bounds[:, 1] - bounds[:, 0])).tolist()

    sigma0 = 0.2 * np.mean(bounds[:, 1] - bounds[:, 0])

    es = cma.CMAEvolutionStrategy(x0, sigma0, {
        'bounds': [lower_bounds, upper_bounds],
        'maxfevals': 300000,
        'tolx': 1e-6,
        'tolfun': 1e-6,
        'verbose': 1,
    })
    es.optimize(obj_fn_lite)
    result = es.result

    print(f"Run {restart + 1} best objective: {result.fbest:.6f}")

    if best_result is None or result.fbest < best_result.fbest:
        best_result = result
        print(f"  -> New best found in run {restart + 1}")



# record the parameters
opt_pars_lite = best_result.xbest
opt_fun_lite = -best_result.fbest

# update the parameter object 
pars_lite.update(parameters_to_calibrate, opt_pars_lite)

pars_all = [
    getattr(pars_lite, name).item()
    for name in param_names
]  # FOR SAVING PURPOSE

# run simulation with the optimal pars
sim_lite = lascam.lascam(data, pars_lite)

nse_bias_lite = OFs.nse_bias(obs, sim_lite, data.dates_filt)
print("")
print("optimal parameters for lite: ", opt_pars_lite)
print("")
print("optimal parameters_inc all: ", np.array(pars_all))
print("")
print("Split-trotter for lite: ", opt_fun_lite)
print("")
print("NSE_Bias for lite: ", nse_bias_lite)

###################################################################################
# default lascam
## LASCAM

# set up parameter names to include in calibration
parameters_all=('amn', 'amx', 'bmx', 'fmx', 'fs', 'td', 'alphag', 'alphaa', 
                    'alphab', 'alphac', 'alphaf', 'alphass', 'betag', 'betaa', 
                    'betab', 'betaf', 'gammaa', 'gammab', 'gammaf', 'deltab', 
                    'deltaf', 'mu')

pars = lascam.Parameters()

df_benchmarks = pd.read_excel('inputs/Benchmarks.xlsx')
opt_pars = np.array(df_benchmarks['x'+ catchment_name])

# update the parameter object 
pars.update(parameters_all, opt_pars)

# run simulation with the optimal pars
sim = lascam.lascam(data, pars)

nse_bias = OFs.nse_bias(obs, sim, data.dates_filt)
opt_fun = OFs.split_trotter(obs, sim, years, data.dates_filt)
print("")
print("optimal parameters original: ", opt_pars)
print("")
print("Split-trotter original: ", opt_fun)
print("")
print("NSE_Bias original: ", nse_bias)

##################################################################################

# plot
sim_plot = np.copy(sim)
sim_plot[~data.dates_filt] = np.nan
sim_lite_plot = np.copy(sim_lite)
sim_lite_plot[~data.dates_filt] = np.nan

plt.figure(figsize=(10, 4))
plt.plot(df.index, data.runoff, label='obs', linewidth=1.5)
plt.plot(df.index, sim_plot, label='sim_lascam', linewidth=0.8)
plt.plot(df.index, sim_lite_plot, label='sim_lascamLite', linewidth=0.8)
plt.xlim([obj_fn_calc_start, df.index[-1]])
#plt.xlim([leave_out_end, df.index[-1]])
#plt.xlim([pd.to_datetime('1996-12-31'), pd.to_datetime('2000-12-31')])
plt.ylabel('Q(mm/d)')
plt.legend()
plt.savefig('out/' + str(slurm_task) + '/Q.png', dpi=300, bbox_inches='tight')
plt.close()

if id == 2:
    plt.figure(figsize=(10, 4))
    plt.plot(df.index, data.runoff, label='obs', linewidth=1.5)
    plt.plot(df.index, sim_plot, label='sim_lascam', linewidth=0.8)
    plt.plot(df.index, sim_lite_plot, label='sim_lascamLite', linewidth=0.8)
    #plt.xlim([obj_fn_calc_start, df.index[-1]])
    plt.xlim([pd.to_datetime('2024-7-19'), df.index[-1]])
    #plt.xlim([pd.to_datetime('1996-12-31'), pd.to_datetime('2000-12-31')])
    plt.ylabel('Q(mm/d)')
    plt.legend()
    plt.savefig('out/' + str(slurm_task) + '/Q_post.png', dpi=300, bbox_inches='tight')
    plt.close()

###################################################################################
idx = df.index
obs  = pd.Series(data.runoff, index=idx, name="obs")
lite = pd.Series(sim_lite_plot.ravel(), index=idx, name="sim_lascamLite")
full = pd.Series(sim_plot.ravel(),     index=idx, name="sim_lascam")

df3 = pd.concat([obs, full, lite], axis=1)

# ============= 1) Cumulative daily runoff (sum over time) =============
df_cum = df3.fillna(0)
cum = df_cum.cumsum()

plt.figure(figsize=(7, 4))
plt.plot(cum.index, cum["obs"], label="obs", linewidth=1.5)
plt.plot(cum.index, cum["sim_lascam"], label="sim_lascam", linewidth=0.9)
plt.plot(cum.index, cum["sim_lascamLite"], label="sim_lascamLite", linewidth=0.9)
plt.ylabel("Cumulative runoff (mm)")
plt.xlabel("Year")
plt.xlim([pd.to_datetime('1988'), pd.to_datetime('2025')])
plt.legend()
plt.tight_layout()
plt.savefig('out/' + str(slurm_task) + '/CumulativeDaily.png', dpi=300, bbox_inches='tight')
plt.close()


# ============= 2) Flow duration curves (exceedance probability) =============
def fdc_xy(s: pd.Series):
    s = s.dropna().values
    s = s[np.isfinite(s)]
    if s.size == 0:
        return np.array([]), np.array([])
    s_sorted = np.sort(s)[::-1]                 # descending
    n = s_sorted.size
    p_exc = (np.arange(1, n + 1) / (n + 1)) * 100.0   # exceedance probability (%)
    return p_exc, s_sorted

p_obs,  q_obs  = fdc_xy(df3["obs"])
p_full, q_full = fdc_xy(df3["sim_lascam"])
p_lite, q_lite = fdc_xy(df3["sim_lascamLite"])

plt.figure(figsize=(7, 4))
plt.plot(p_obs,  q_obs,  label="obs", linewidth=1.5)
plt.plot(p_full, q_full, label="sim_lascam", linewidth=0.9)
plt.plot(p_lite, q_lite, label="sim_lascamLite", linewidth=0.9)
plt.xlabel("Exceedance probability (%)")
plt.ylabel("Runoff (mm/d)")
plt.yscale("log")
plt.autoscale()  # let matplotlib decide
bottom, top = plt.ylim()
plt.ylim(max(bottom, 1e-6), top)
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig('out/' + str(slurm_task) + '/FDC.png', dpi=300, bbox_inches='tight')
plt.close()


# ============= 3) Annual sum (water year) timeseries =============
annual = df3.resample("A-JUN").sum(min_count=1)  # min_count=1 keeps year as NaN if all NaN
annual.index = pd.to_datetime((annual.index.year - 1).astype(str) + "-07-01")

plt.figure(figsize=(7, 4))
plt.plot(annual.index, annual["obs"], label="obs", linewidth=1.5, marker="o", markersize=3)
plt.plot(annual.index, annual["sim_lascam"], label="sim_lascam", linewidth=0.9, marker="o", markersize=3)
plt.plot(annual.index, annual["sim_lascamLite"], label="sim_lascamLite", linewidth=0.9, marker="o", markersize=3)
plt.ylabel("Annual sum runoff (mm)")
plt.xlabel("Year")
plt.xlim(pd.to_datetime("1987-07-01"), pd.to_datetime("2011-06-30"))
plt.legend()
plt.tight_layout()
plt.savefig('out/' + str(slurm_task) + '/AnnualTotal.png', dpi=300, bbox_inches='tight')
plt.close()



########################################################################################
# save text output
# Convert to arrays (safety)
pars_lite = np.array(pars_all)
pars_original = np.array(opt_pars)

# Build dataframe
stats = pd.DataFrame(
    {
        "Lite": list(pars_lite) + [opt_fun_lite, nse_bias_lite],
        "Original": list(pars_original) + [opt_fun, nse_bias]
    },
    index=param_names + ["opt_fun", "nse_bias"]
)

stats.to_csv('out/' + str(slurm_task) + '/Stats.csv')

########################################################################################
# fluxes output

def lascam_solve_model(params, precip, pet, state0=[150, 600, 400], return_df=True):

    amn, amx, bmx, fmx, fs, td, alphag, alphaa, \
    alphab, alphac, alphaf, alphass, betag, betaa, \
    betab, betaf, gammaa, gammab, gammaf, deltab, \
    deltaf, mu = params

    # Set the initial conditions
    S_A, S_B, S_F = state0

    # --- outputs (timeseries arrays) ---
    n_steps = len(precip)
    q      = np.empty(n_steps, dtype=float)

    flux_pg_ts   = np.empty(n_steps, dtype=float)
    flux_eg_ts   = np.empty(n_steps, dtype=float)
    flux_qa_ts   = np.empty(n_steps, dtype=float)
    flux_qse_ts  = np.empty(n_steps, dtype=float)
    flux_qie_ts  = np.empty(n_steps, dtype=float)
    flux_qsse_ts = np.empty(n_steps, dtype=float)
    flux_qsie_ts = np.empty(n_steps, dtype=float)
    flux_qss_ts  = np.empty(n_steps, dtype=float)
    flux_fa_ts   = np.empty(n_steps, dtype=float)
    flux_r2_ts   = np.empty(n_steps, dtype=float)
    flux_ea_ts   = np.empty(n_steps, dtype=float)
    flux_r1_ts   = np.empty(n_steps, dtype=float)
    flux_ef_ts   = np.empty(n_steps, dtype=float)
    flux_qb_ts   = np.empty(n_steps, dtype=float)
    flux_eb_ts   = np.empty(n_steps, dtype=float)

    # Track storage through time
    S_A_ts = np.empty(n_steps, dtype=float)
    S_B_ts = np.empty(n_steps, dtype=float)
    S_F_ts = np.empty(n_steps, dtype=float)


    # Start DAILY LOOP

    n_steps = len(precip)
    for i in range(n_steps):
        P, Ep = precip[i], pet[i]
        
        # setting the values of non-flux variables:
        betass = 1                                                                       # fixed parameter
        betac  = 1                                                                       # fixed parameter
        grn    = 1                                                                       # no LAI input, set to 1.
        # imperv = 0                                                                     # impervious area. This is a parameter in the DWER model and is removed here and associated equations are simplified.
        S_apr = max((S_A - amn) / (amx - amn), 0)                                        # current storage in store A, expressed as a fraction
        S_bpr = max(min(S_B / bmx, 1), 0)                                                # current storage in store B, expressed as a fraction
        S_fpr = max(S_F / fmx, 0.0001)                                                   # current storage in store F, expressed as a fraction

        if S_A > amn:
            phiss = min(alphass * (S_apr ** betass), mu)
        else:
            phiss = 0                                                                    # subsurface saturated area

        if S_A > amn:
            phic = min(alphac * (S_apr ** betac), phiss)
        else:
            phic = 0                                                                     # surface saturated area

        fss = alphaf * (1 - S_bpr) / (S_fpr ** betaf)                                    # subsurface infiltration capacity

        # flux equations:
        flux_pg = max(min(alphag * grn + (1 - betag * grn) * P, P), 0)                   # throughfall.
        flux_eg = P - flux_pg
        if flux_eg < 0:
            test01 = 1

        if S_A > amn:
            flux_qa = betaa * (S_apr ** alphaa)
        else:
            flux_qa = 0                                                                  # flow from A store

        flux_qse = phic * flux_pg                                                        # saturation excess runoff
        flux_qie = 0
        if flux_pg > fs:
            flux_qie = (mu - phic) * flux_pg * (1 - fs / flux_pg) ** 2                   # infiltration excess runoff.  Note that this was much more complex, incorporating impervious areas.  Here it is simplified as imperv = 0;

        flux_qsse = 0
        flux_qsie = 0
        if phic < mu:
            infilt = flux_pg - flux_qie / (mu - phic)                                    # infiltration
            flux_qsse = (phiss - phic) * infilt                                          # Saturation excess subsurface runoff
            flux_qsie = 0
            if phiss < 1:
                flux_qsie = max((mu - phiss) * (infilt - fss / (1 - phiss)), 0)          # Infiltration excess subsurface runoff

        flux_qss = flux_qsse + flux_qsie                                                 # total subsurface runoff
        flux_fa  = max(flux_pg - flux_qse - flux_qie - flux_qss, 0)                      # subsurface infiltration
        flux_r2  = min(phiss * fss, min(10, max(S_A, 0)))                                # recharge from A store to B store

        if S_A < 0:
            flux_ea = 0
        elif S_A < amn:
            flux_ea = Ep * gammaa * grn * (S_A * amn) ** 0.5 / amx
        else:
            flux_ea = Ep * (S_A + amn * (gammaa * grn - 1)) / amx

        flux_ea = min(flux_ea, Ep)                                                       # evaporation from A store

        flux_r1 = 0
        flux_ef = 0
        if S_F >= 0:
            flux_r1 = S_F / td                                                           # recharge from F store
            ef1 = grn * (Ep - flux_ea) * max(1 - gammaf * (S_fpr ** (-deltaf)), 0)
            flux_ef = max(min(min(ef1, Ep - flux_ea), S_F + flux_fa - flux_r1), 0)        # evapotranspiration from F store

        flux_qb = 0
        flux_eb = 0
        if S_B >= 0:
            flux_qb = mu * betab * (np.exp(alphab * S_bpr) - 1)                        # flow from B store
            Ep_left = Ep - flux_ea - flux_ef
            flux_eb = max(min(gammab * grn * Ep_left * (S_bpr ** deltab), Ep_left), 0)    # evapotranspiration from B store

        # stores ODEs
        dS_A = flux_qss + flux_qb - flux_ea - flux_r2 - flux_qa
        dS_B = flux_r2 - flux_qb - flux_eb + flux_r1
        dS_F = flux_fa - flux_r1 - flux_ef

        
        # Then update the storages
        S_A = S_A + dS_A
        S_B = S_B + dS_B
        S_F = S_F + dS_F
        
        # Calculate total flow
        q[i] = flux_qse + flux_qie + flux_qa   

        # ---- save outputs at i ----
        flux_pg_ts[i]   = flux_pg
        flux_eg_ts[i]   = flux_eg
        flux_qa_ts[i]   = flux_qa
        flux_qse_ts[i]  = flux_qse
        flux_qie_ts[i]  = flux_qie
        flux_qsse_ts[i] = flux_qsse
        flux_qsie_ts[i] = flux_qsie
        flux_qss_ts[i]  = flux_qss
        flux_fa_ts[i]   = flux_fa
        flux_r2_ts[i]   = flux_r2
        flux_ea_ts[i]   = flux_ea
        flux_r1_ts[i]   = flux_r1
        flux_ef_ts[i]   = flux_ef
        flux_qb_ts[i]   = flux_qb
        flux_eb_ts[i]   = flux_eb

        S_A_ts[i] = S_A
        S_B_ts[i] = S_B
        S_F_ts[i] = S_F

    if not return_df:
        return q

    df = pd.DataFrame({
        "P": precip,
        "Ep": pet,
        "q": q,

        # fluxes
        "flux_pg": flux_pg_ts, "flux_eg": flux_eg_ts,
        "flux_qa": flux_qa_ts, "flux_qse": flux_qse_ts, "flux_qie": flux_qie_ts,
        "flux_qsse": flux_qsse_ts, "flux_qsie": flux_qsie_ts, "flux_qss": flux_qss_ts,
        "flux_fa": flux_fa_ts, "flux_r2": flux_r2_ts,
        "flux_ea": flux_ea_ts, "flux_r1": flux_r1_ts, "flux_ef": flux_ef_ts,
        "flux_qb": flux_qb_ts, "flux_eb": flux_eb_ts,
        # stores
        "S_A": S_A_ts, "S_B": S_B_ts, "S_F": S_F_ts
    })

    return df



out = lascam_solve_model(pars_lite, precip, pet)
out.index = df.index

# plot fluxes or stores tracking
plt.figure()
plt.plot(out["S_B"])
plt.ylabel("B store")
plt.xlim([pd.to_datetime('1970'), out.index[-1]])
plt.savefig('out/' + str(slurm_task) + '/Bstore.png', dpi=300, bbox_inches='tight')
plt.close()

plt.figure()
plt.plot(out["S_B"], label='B store')
plt.plot(out["S_A"], label='A store')
plt.plot(out["S_F"], label='F store')
plt.ylabel('Storage (mm)')
plt.xlim([pd.to_datetime('1970'), out.index[-1]])
plt.legend()
plt.savefig('out/' + str(slurm_task) + '/StorageTracking.png', dpi=300, bbox_inches='tight')
plt.close()
