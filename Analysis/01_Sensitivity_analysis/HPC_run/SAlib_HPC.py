import numpy as np
import pandas as pd
import LASCAM as lascam
from SALib.sample import saltelli
from SALib.analyze import sobol
import OFs
import os

slurm_task = int(os.environ.get("slurm_task", 1))

catch_list = ['617058', '608007', '609002', '610001', '613002', '614030', '616001']
area_list = [56.2, 24.2, 617.9, 442.9, 147.1, 469.3, 514.4]

catchment_name = catch_list[slurm_task - 1]
area = area_list[slurm_task - 1]

print(f"Running catchment: {catchment_name}")


def model_scalar_output(params):
    sim = lascam.lascam(params, precip, pet, state0)
    
    val = OFs.trotter(obs, sim, data_filter)

    # C2M transformation: https://hal.inrae.fr/hal-02588691
    if not np.isfinite(val):
        val_trans = -1
    else:
        val_trans = val / (2-val)
    return val_trans


# read data
df = pd.read_excel('inputs/' + catchment_name + '.xlsx')

if slurm_task == 2:
    df = pd.read_excel('inputs/' + 'inputs_Record_Brook.xlsx')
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

data = lascam.Data(df, obj_fn_calc_start=obj_fn_calc_start)
data_filter = data.dates_filt


state0 = np.array([150, 600, 400])


# prepare for sampling
param_names = [
    'amn','amx','bmx','fmx','fs', 'td', 'alphaa',
    'alphab','alphac','alphaf','alphass', 'betaa',
    'betab','betaf','gammaa','gammab','gammaf','deltab',
    'deltaf', 'mu', 'alphag', 'betag'
]

#bounds = lascam.ParameterBounds()
bounds = [
    [0.0, 500.0],      # amn
    [80.0, 1000.0],    # amx
    [500.0, 2500.0],   # bmx
    [200.0, 900.0],    # fmx
    [0.05, 400.0],    # fs
    [1, 1500.0],     # td
    [0.001, 10.0],     # alphaa
    [0.001, 10.0],     # alphab
    [0.0001, 10.0],    # alphac
    [0.001, 10.0],     # alphaf
    [0.1, 11.0],       # alphass
    [0.01, 10000.0],   # betaa
    [0.00001, 10.0],   # betab
    [0.001, 10.0],     # betaf
    [0.001, 10.0],     # gammaa
    [0.1, 1.0],        # gammab
    [0.1, 0.7],        # gammaf
    [0.1, 5.0],        # deltab
    [0.3, 1.0],        # deltaf
    [0.01, 0.99],      # mu
    [-0.2, 0.2],      # alphag
    [0.0, 0.2]         # betag
]


problem = {
    "num_vars": 22,
    "names": param_names,
    "bounds": bounds
}

# Choose base sample size N.
# Total model runs ~ N * (2D + 2) with Saltelli (D=22).
# e.g., N=512 -> ~512*(46) = 23552 runs.
#N = 4096  # ~188,416 runs
N = 8192

X = saltelli.sample(problem, N, calc_second_order=False)  # start with 1st/total order only

# Evaluate
Y = np.empty(X.shape[0], dtype=float)

for i, params in enumerate(X):
    Y[i] = model_scalar_output(params)


print("min/median/max:", np.min(Y), np.median(Y), np.max(Y))

# Sobol indices
Si = sobol.analyze(problem, Y, calc_second_order=False, print_to_console=False)

# Access results
S1 = Si["S1"]
ST = Si["ST"]
S1_conf = Si["S1_conf"]
ST_conf = Si["ST_conf"]

out = pd.DataFrame({
    "parameter": np.array(param_names),
    "ST": ST,
    "S1": S1,
    "ST_conf": ST_conf,
    "S1_conf": S1_conf})

out.to_csv('out/out_' + catchment_name + '.csv')