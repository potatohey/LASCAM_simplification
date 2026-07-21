import pandas as pd
import numpy as np
from scipy.optimize import differential_evolution
from matplotlib import pyplot as plt
import OFs
import cma
import LASCAM

import os

slurm_task = int(os.environ.get("slurm_task", 1))

# read data
catch_list = ['617058', '608007', '609002', '610001', '613002', '614030', '616001']
area_list = [56.2, 24.2, 617.9, 442.9, 147.1, 469.3, 514.4]
catchment_name = catch_list[slurm_task - 1]
area = area_list[slurm_task - 1]

print(f"Running catchment: {catchment_name}")

df = pd.read_excel(catchment_name + '.xlsx')

if slurm_task == 2:
    df = pd.read_excel('inputs_Record_Brook.xlsx')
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

# prepare data and filter
first_valid_idx = df.index[~np.isnan(df.runoff)][0]  # the first day when runoff not NaN
min_start = df.index[0] + pd.DateOffset(years=15)  # assume min warm up duration is 15 years
obj_fn_calc_start = max(first_valid_idx, min_start)

# prepare data and filter
data = LASCAM.Data(df, obj_fn_calc_start=obj_fn_calc_start)
data_filter = data.dates_filt

# calculate "years" - for split trotter
dates_np = data.dates
dates_pd = pd.to_datetime(dates_np).year
years = dates_pd - min(dates_pd) + 1
years = np.asarray(years).ravel()

# paramter bounds
bounds = np.array(((0, 500), (80, 1000), (500, 2500), (200, 900), (0.05, 400), (1, 1500), 
                   (-0.2, 0.2), (0.001, 10), (0.001, 10), (0.0001, 10), (0.001, 10), (0.1, 11), 
                   (0, 0.2), (0.01, 10000), (0.00001, 10), (0.001, 10), (0.001, 10), (0.1, 1), 
                   (0.1, 0.7), (0.1, 5), (0.3, 1), (0.01, 0.99)))

lower_bounds = bounds[:, 0].tolist()
upper_bounds = bounds[:, 1].tolist()

# initial state values - S_A, S_B, S_F
state0 = np.array([150, 600, 400])

args = (precip, pet, state0, obs, years, data_filter)

# run calibration
# output = differential_evolution(LASCAM.obj_func, bounds,
#                                 tol=tol, atol=atol, maxiter=maxiter, args=args)

# wrap objective function
def obj_wrapped(params):
    return LASCAM.obj_func(params, *args)

# CMA-ES with 29 restarts (30 runs total)
best_result = None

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
    es.optimize(obj_wrapped)
    result = es.result

    print(f"Run {restart + 1} best objective: {result.fbest:.6f}")

    if best_result is None or result.fbest < best_result.fbest:
        best_result = result
        print(f"  -> New best found in run {restart + 1}")

# Final results using best across all runs
print("\n=== Best result across all runs ===")
sim = LASCAM.lascam(best_result.xbest, precip, pet, state0)
nse_bias = OFs.nse_bias(df["runoff"], sim, data.dates_filt)
print("optimal parameters: ", best_result.xbest)
print("")
print("Split-trotter: ", -best_result.fbest)
print("")
print("NSE_Bias: ", nse_bias)