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

def standardise_date_columns(df):
    """Rename Year/Month/Day columns to lower case."""
    rename_map = {}
    for col in df.columns:
        c = str(col).strip()
        if c.lower() == "year":
            rename_map[col] = "year"
        elif c.lower() == "month":
            rename_map[col] = "month"
        elif c.lower() == "day":
            rename_map[col] = "day"
    return df.rename(columns=rename_map)


def build_date_index(df):
    """Create datetime index from year/month/day columns."""
    df = standardise_date_columns(df).copy()
    df["date"] = pd.to_datetime(df[["year", "month", "day"]])
    return df.set_index("date")


def get_catchment_ids(path):
    """
    Read catchment IDs from Catchment_IDs.csv.
    """
    ids_df = pd.read_csv(path, header=None)
    catch_ids = ids_df.iloc[:, 0].astype(str).str.strip().tolist()
    return catch_ids


def read_variable_csv(path, value_name, missing_value=None):
    """
    Read one forcing/streamflow CSV and return a dataframe indexed by date.
    """
    df = pd.read_csv(path)
    df = build_date_index(df)

    if missing_value is not None:
        df = df.replace(missing_value, np.nan)

    # drop the raw date component columns after creating datetime index
    cols_to_drop = [c for c in ["year", "month", "day"] if c in df.columns]
    df = df.drop(columns=cols_to_drop)

    return df


# -----------------------------
# file paths
# -----------------------------
catchment_ids_file = "../../03_Large_sample/inputs/Catchment_IDs.csv"
pet_file = "../../03_Large_sample/inputs/et_morton_wet_SILO.csv"
precip_file = "../../03_Large_sample/inputs/precipitation_SILO.csv"
streamflow_file = "../../03_Large_sample/inputs/streamflow_mmd.csv"

# -----------------------------
# read catchment list
# -----------------------------
catch_list = get_catchment_ids(catchment_ids_file)

catchment_name = catch_list[slurm_task - 1]
print(f"Running catchment: {catchment_name}")

# -----------------------------
# read input tables
# -----------------------------
pet_df = read_variable_csv(pet_file, "pet")
precip_df = read_variable_csv(precip_file, "precipitation")
streamflow_df = read_variable_csv(streamflow_file, "runoff", missing_value=-99.99)

# -----------------------------
# extract one catchment and merge
# -----------------------------
if catchment_name not in pet_df.columns:
    raise KeyError(f"{catchment_name} not found in PET file")

if catchment_name not in precip_df.columns:
    raise KeyError(f"{catchment_name} not found in precipitation file")

if catchment_name not in streamflow_df.columns:
    raise KeyError(f"{catchment_name} not found in streamflow file")

df = pd.DataFrame({
    "pet": pet_df[catchment_name],
    "precipitation": precip_df[catchment_name],
    "runoff": streamflow_df[catchment_name],
})

# ---------------------------------------------------------------------
# Split-sample setup
# Calibration: pre-2011
# Validation:  post-2011
# ---------------------------------------------------------------------

split_date = pd.Timestamp("2011-01-01")

# First valid observed runoff date
first_valid_idx = df.index[~np.isnan(df.runoff)][0]

# Minimum warm-up duration
min_start = df.index[0] + pd.DateOffset(years=15)

# Start calculating objective after both warm-up and first valid runoff
obj_fn_calc_start = max(first_valid_idx, min_start)

# prepare data
data = lascam.Data(
    df,
    obj_fn_calc_start=obj_fn_calc_start
)

# Dates and years for split_trotter
dates = pd.to_datetime(data.dates)
years = dates.year - dates.year.min() + 1

# Base valid mask from Data object:
# removes warm-up/objective-excluded period and missing runoff.
base_filter = data.dates_filt.copy()

# Calibration and validation masks
cal_filter = base_filter & (dates < split_date)
val_filter = base_filter & (dates >= split_date)

# Check that both periods have enough data
if cal_filter.sum() == 0:
    raise ValueError("No calibration data found before 2000 after warm-up and NaN filtering.")

if val_filter.sum() == 0:
    raise ValueError("No validation data found from 2000 onward after warm-up and NaN filtering.")

print("Calibration period:", dates[cal_filter].min(), "to", dates[cal_filter].max())
print("Validation period: ", dates[val_filter].min(), "to", dates[val_filter].max())
print("Calibration timesteps:", cal_filter.sum())
print("Validation timesteps: ", val_filter.sum())

# ---------------------------------------------------------------------
# LASCAM15 setup
# ---------------------------------------------------------------------

param_names = [
    'amn', 'amx', 'bmx', 'fmx', 'fs', 'td', 'alphag', 'alphaa',
    'alphab', 'alphac', 'alphaf', 'alphass', 'betag', 'betaa',
    'betab', 'betaf', 'gammaa', 'gammab', 'gammaf', 'deltab',
    'deltaf', 'mu'
]  # FOR SAVING PURPOSE

parameters_to_calibrate = [
    'amn', 'gammaa', 'mu', 'gammaf', 'amx', 'td',
    'alphaa', 'fs', 'alphab', 'betag', 'alphaf', 
    'fmx', 'betaf', 'deltab', 'gammab'
]

n_pars = len(parameters_to_calibrate)
print("n paras to calibrate:", n_pars)

# set bounds and parameters
bounds_lite = lascam.ParameterBounds()
pars_lite = lascam.Parameters()

# Put the parameter bounds in the form needed for CMA-ES
bounds_vector = []
for n in parameters_to_calibrate:
    bounds_vector.append(bounds_lite.bnd[n])

# ---------------------------------------------------------------------
# Objective function: calibration period only
# ---------------------------------------------------------------------

def obj_fn_lite(x):

    # update the parameters
    pars_lite.update(parameters_to_calibrate, x)

    # run the model over the full period
    sim_lite = lascam.lascam(data, pars_lite)

    # calculate objective using calibration period only
    return -OFs.split_trotter(
        data.runoff,
        sim_lite,
        years,
        cal_filter
    )

# ---------------------------------------------------------------------
# CMA-ES with 29 restarts, 30 runs total
# ---------------------------------------------------------------------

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
        x0 = (
            bounds[:, 0]
            + np.random.rand(len(bounds)) * (bounds[:, 1] - bounds[:, 0])
        ).tolist()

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

# ---------------------------------------------------------------------
# Record optimal parameters
# ---------------------------------------------------------------------

opt_pars_lite = best_result.xbest

# update the parameter object with best parameters
pars_lite.update(parameters_to_calibrate, opt_pars_lite)

# all parameter values, including fixed/default parameters
pars_all = [
    getattr(pars_lite, name).item()
    for name in param_names
]

# run simulation with optimal parameters
sim_lite = lascam.lascam(data, pars_lite)

# ---------------------------------------------------------------------
# Metrics for calibration and validation periods
# ---------------------------------------------------------------------
def pbias(obs, sim, mask):
    obs_f = np.asarray(obs)[mask]
    sim_f = np.asarray(sim)[mask]
    return 100 * np.sum(sim_f - obs_f) / np.sum(obs_f)

pbias_cal = pbias(data.runoff, sim_lite, cal_filter)
pbias_val = pbias(data.runoff, sim_lite, val_filter)

split_trotter_cal = OFs.split_trotter(
    data.runoff,
    sim_lite,
    years,
    cal_filter
)

split_trotter_val = OFs.split_trotter(
    data.runoff,
    sim_lite,
    years,
    val_filter
)

nse_bias_cal = OFs.nse_bias(
    data.runoff,
    sim_lite,
    cal_filter
)

nse_bias_val = OFs.nse_bias(
    data.runoff,
    sim_lite,
    val_filter
)

# ---------------------------------------------------------------------
# Print results
# ---------------------------------------------------------------------

print("")
print("optimal calibrated parameters for lite:")
print(opt_pars_lite)

print("")
print("optimal parameters including all LASCAM parameters:")
print(np.array(pars_all))

print("")
print("Calibration split_trotter:", split_trotter_cal)
print("Validation split_trotter: ", split_trotter_val)

print("")
print("Calibration NSE_Bias:", nse_bias_cal)
print("Validation NSE_Bias: ", nse_bias_val)

print("")
print("Calibration PBias:", pbias_cal)
print("Validation PBias: ", pbias_val)


# ---------------------------------------------------------------------
# Save parameters and metrics
# ---------------------------------------------------------------------

# Save metrics
metrics_df = pd.DataFrame({
    "catchment": [catchment_name, catchment_name],
    "period": ["calibration_pre_2011", "validation_post_2011"],
    "start_date": [
        dates[cal_filter].min(),
        dates[val_filter].min()
    ],
    "end_date": [
        dates[cal_filter].max(),
        dates[val_filter].max()
    ],
    "n_timesteps": [
        int(cal_filter.sum()),
        int(val_filter.sum())
    ],
    "split_trotter": [
        split_trotter_cal,
        split_trotter_val
    ],
    "nse_bias": [
        nse_bias_cal,
        nse_bias_val
    ],
    "pbias_percent": [
        pbias_cal,
        pbias_val
    ]

})

metrics_file = f"outputs/{catchment_name}_split_sample_metrics.csv"
metrics_df.to_csv(metrics_file, index=False)