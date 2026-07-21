import pandas as pd
import numpy as np
import OFs
import cma
import LASCAM
import os

slurm_task = int(os.environ.get("slurm_task", 1))

# select params to calibrate
SELECTED_PARAM_NAMES = [
    'amn', 'gammaa', 'mu', 'gammaf', 'amx', 'td', 
    'alphaa', 'fs', 'alphab', 'betag', 'alphaf', 
    'fmx', 'betaf', 'deltab', 'gammab', 'bmx',
    'deltaf', 'betab', 'alphass', 'alphac',
    'betaa'
]

# -----------------------------
# utilities
# -----------------------------
def standardise_date_columns(df):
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
    df = standardise_date_columns(df).copy()
    df["date"] = pd.to_datetime(df[["year", "month", "day"]])
    return df.set_index("date")


def get_catchment_ids(path):
    ids_df = pd.read_csv(path, header=None)
    return ids_df.iloc[:, 0].astype(str).str.strip().tolist()


def read_variable_csv(path, missing_value=None):
    df = pd.read_csv(path)
    df = build_date_index(df)

    if missing_value is not None:
        df = df.replace(missing_value, np.nan)

    cols_to_drop = [c for c in ["year", "month", "day"] if c in df.columns]
    return df.drop(columns=cols_to_drop)


# -----------------------------
# parameters
# -----------------------------
PARAM_NAMES = [
    "amn", "amx", "bmx", "fmx", "fs", "td",
    "alphag", "alphaa", "alphab", "alphac", "alphaf", "alphass",
    "betag", "betaa", "betab", "betaf", "gammaa", "gammab",
    "gammaf", "deltab", "deltaf", "mu"
]

FULL_BOUNDS = np.array([
    (0, 500), (80, 1000), (500, 2500), (200, 900), (0.05, 400), (1, 1500),
    (-0.2, 0.2), (0.001, 10), (0.001, 10), (0.0001, 10), (0.001, 10), (0.1, 11),
    (0, 0.2), (0.01, 10000), (0.00001, 10), (0.001, 10), (0.001, 10), (0.1, 1),
    (0.1, 0.7), (0.1, 5), (0.3, 1), (0.01, 0.99)
], dtype=float)

# Default values
DEFAULT_PARAMS = np.array([
    20, 400, 2499.99, 500, 72.43, 967, -0.14, 2.788, 0.747, 
    1, 4.556, 8, 0.192, 50, 0.5, 3, 0.948, 0.2, 0.269, 0.3, 
    0.5, 0.477
], dtype=float)


def resolve_selected_indices(selected_names):
    name_to_idx = {name: i for i, name in enumerate(PARAM_NAMES)}

    try:
        idx = [name_to_idx[name] for name in selected_names]
    except KeyError as e:
        raise ValueError(f"Unknown parameter name: {e.args[0]}")

    return np.array(sorted(set(idx)), dtype=int)


def validate_defaults(default_params):
    lower = FULL_BOUNDS[:, 0]
    upper = FULL_BOUNDS[:, 1]

    if np.any(default_params < lower) or np.any(default_params > upper):
        raise ValueError("DEFAULT_PARAMS outside bounds")

    return default_params


def build_full_params(free_params, default_params, selected_idx):
    full = default_params.copy()
    full[selected_idx] = free_params
    return full


# resolve selection
selected_idx = resolve_selected_indices(SELECTED_PARAM_NAMES)
default_params = validate_defaults(DEFAULT_PARAMS)

selected_bounds = FULL_BOUNDS[selected_idx]
lower_bounds = selected_bounds[:, 0].tolist()
upper_bounds = selected_bounds[:, 1].tolist()

default_free = default_params[selected_idx]


print("Calibrating:", SELECTED_PARAM_NAMES)
print("Fixed:", [p for p in PARAM_NAMES if p not in SELECTED_PARAM_NAMES])


# -----------------------------
# data
# -----------------------------
catchment_ids_file = "../inputs/Catchment_IDs.csv"
pet_file = "../inputs/et_morton_wet_SILO.csv"
precip_file = "../inputs/precipitation_SILO.csv"
streamflow_file = "../inputs/streamflow_mmd.csv"

catch_list = get_catchment_ids(catchment_ids_file)
catchment_name = catch_list[slurm_task - 1]

pet_df = read_variable_csv(pet_file)
precip_df = read_variable_csv(precip_file)
streamflow_df = read_variable_csv(streamflow_file, missing_value=-99.99)

df = pd.DataFrame({
    "pet": pet_df[catchment_name],
    "precipitation": precip_df[catchment_name],
    "runoff": streamflow_df[catchment_name],
})

obs = df["runoff"].to_numpy()
precip = df["precipitation"].to_numpy()
pet = df["pet"].to_numpy()

first_valid_idx = df.index[~np.isnan(df.runoff)][0]
min_start = df.index[0] + pd.DateOffset(years=15)
obj_fn_calc_start = max(first_valid_idx, min_start)

data = LASCAM.Data(df, obj_fn_calc_start=obj_fn_calc_start)
data_filter = data.dates_filt

years = pd.to_datetime(data.dates).year
years = years - years.min() + 1
years = np.asarray(years).ravel()

state0 = np.array([150, 600, 400])
args = (precip, pet, state0, obs, years, data_filter)


def obj_wrapped(free_params):
    full = build_full_params(free_params, default_params, selected_idx)
    return LASCAM.obj_func(full, *args)


# -----------------------------
# calibration
# -----------------------------
best_result = None
best_full = None

for restart in range(30):
    print(f"\n--- Run {restart+1}/30 ---")

    if restart == 0:
        x0 = np.clip(default_free, selected_bounds[:, 0], selected_bounds[:, 1])
    else:
        x0 = selected_bounds[:, 0] + np.random.rand(len(selected_idx)) * (
            selected_bounds[:, 1] - selected_bounds[:, 0]
        )

    sigma0 = 0.2 * np.mean(selected_bounds[:, 1] - selected_bounds[:, 0])

    es = cma.CMAEvolutionStrategy(
        x0.tolist(), sigma0,
        {
            "bounds": [lower_bounds, upper_bounds],
            "maxfevals": 300000,
            "tolx": 1e-6,
            "tolfun": 1e-6,
        }
    )

    es.optimize(obj_wrapped)
    result = es.result
    full = build_full_params(result.xbest, default_params, selected_idx)

    if best_result is None or result.fbest < best_result.fbest:
        best_result = result
        best_full = full
        print("New best found")


# -----------------------------
# results
# -----------------------------
sim = LASCAM.lascam(best_full, precip, pet, state0)
nse_bias = OFs.nse_bias(df["runoff"], sim, data_filter)

print("\nBest full parameters:")
for name, val in zip(PARAM_NAMES, best_full):
    print(f"{name:10s} = {val:.6f}")

print("\nSplit-trotter:", -best_result.fbest)
print("NSE_Bias:", nse_bias)

result_file = f"out/calibration_results_{catchment_name}.csv"

results = np.concatenate([
    best_full,
    [-best_result.fbest],
    [nse_bias]
])

pd.Series(results, name=catchment_name).to_csv(result_file, index=False)