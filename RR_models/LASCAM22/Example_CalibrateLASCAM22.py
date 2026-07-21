import pandas as pd
import numpy as np
import OFs
import cma  # install this package first through python -m pip install cma
import LASCAM22

df = pd.read_excel("inputs.xlsx")

df = df.rename(columns={
    "Date": "date",
    "P": "precipitation",
    "PET": "pet",
    "Q_mm": "runoff"
})

# convert dates to datetime and set as index
df["date"] = pd.to_datetime(df["date"])
df = df.set_index("date")

# convert to arrays
obs = np.array(df["runoff"])
precip = np.array(df["precipitation"])
pet = np.array(df["pet"])

# assume two years warmup here
# however, for most LASCAM cases, this requires at least around 20 years
# to allow B store to equilibrate prior to performance evaluation 
obj_fn_calc_start = df.index[0] + pd.DateOffset(years=2)

# prepare data and filter
data = LASCAM22.Data(df, obj_fn_calc_start=obj_fn_calc_start)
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

# wrap objective function
def obj_wrapped(params):
    return LASCAM22.obj_func(params, *args)

# CMA-ES with 2 restarts (3 runs total) just as an example
# for some tricky cases, this can be even increased to 30 runs
best_result = None

for restart in range(3):
    print(f"\n--- CMA-ES Run {restart + 1}/3 ---")

    if restart == 0:
        # First run: start from midpoint of bounds
        x0 = ((bounds[:, 0] + bounds[:, 1]) / 2).tolist()
    else:
        # Subsequent runs: random start within bounds
        x0 = (bounds[:, 0] + np.random.rand(len(bounds)) * (bounds[:, 1] - bounds[:, 0])).tolist()
    
    # Current choice uses 20% of the mean parameter range as a heuristic.
    # This value may be further tuned after a more detailed sensitivity analysis.
    sigma0 = 0.2 * np.mean(bounds[:, 1] - bounds[:, 0])

    es = cma.CMAEvolutionStrategy(x0, sigma0, {
        'bounds': [lower_bounds, upper_bounds],

        # Use a very large maxfevals so that the optimization is not primarily
        # terminated by the function-evaluation budget. Instead, convergence is
        # intended to be controlled by tolx and tolfun below.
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
sim = LASCAM22.lascam(best_result.xbest, precip, pet, state0)
nse_bias = OFs.nse_bias(df["runoff"], sim, data.dates_filt)
print("optimal parameters: ", best_result.xbest)
print("")
print("Split-trotter: ", -best_result.fbest)
print("")
print("NSE_Bias: ", nse_bias)