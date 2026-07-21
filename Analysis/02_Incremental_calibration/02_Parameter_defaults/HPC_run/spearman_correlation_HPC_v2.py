# Load libraries
import os
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize
from scipy.stats import spearmanr
from itertools import combinations

import lascamModelGlue as lascam
import OFs


# ======================
# user inputs
# ======================
catchment_id = int(os.environ.get("slurm_task", 1))

n_step = 50
#factor = 1.5
log_trans = 'auto'
top_percent = 5


# ======================
# catchment information
# ======================
catch_list = ['617058', '608007', '609002', '610001', '613002', '614030', '616001']
area_list = [56.2, 24.2, 617.9, 442.9, 147.1, 469.3, 514.4]
optima_obj_list = [0.859, 0.755, 0.705, 0.787, 0.654, 0.678, 0.738]

parameters_all = (
    'amn', 'amx', 'bmx', 'fmx', 'fs', 'td', 'alphag', 'alphaa',
    'alphab', 'alphac', 'alphaf', 'alphass', 'betag', 'betaa',
    'betab', 'betaf', 'gammaa', 'gammab', 'gammaf', 'deltab',
    'deltaf', 'mu'
)


# ======================
# helper functions
# ======================
def use_log_scale(par, bounds, mode='auto', threshold=1000):
    if mode is True:
        return bounds[par][0] > 0 and bounds[par][1] > 0
    if mode is False:
        return False

    lb, ub = bounds[par]
    if lb <= 0 or ub <= 0:
        return False
    return (ub / lb) > threshold


# ======================
# select catchment
# ======================

catchment_name = catch_list[catchment_id - 1]
area = area_list[catchment_id - 1]
optima_obj = optima_obj_list[catchment_id - 1]

print(f'Running catchment: {catchment_name}')


# ======================
# read data
# ======================
if catchment_name == '608007':
    df = pd.read_excel('inputs/inputs_Record_Brook.xlsx')
    df = df.rename(columns={
        "Date": "date",
        "P": "precipitation",
        "PET": "pet",
        "Q_ML": "runoff"
    })
    area = 24.5
else:
    df = pd.read_excel('inputs/' + catchment_name + '.xlsx')

df["date"] = pd.to_datetime(df["date"])
df = df.set_index("date")

# divide runoff by area ML -> mm
df["runoff"] = df["runoff"] / area

obs = np.array(df["runoff"])

first_valid_idx = df.index[~np.isnan(df.runoff)][0]
min_start = df.index[0] + pd.DateOffset(years=15)
obj_fn_calc_start = max(first_valid_idx, min_start)

data = lascam.Data(df, obj_fn_calc_start=obj_fn_calc_start)

dates_np = data.dates
dates_pd = pd.to_datetime(dates_np).year
years = dates_pd - min(dates_pd) + 1

df_benchmarks = pd.read_excel('inputs/Benchmarks.xlsx')
opt_pars = np.array(df_benchmarks['x' + catchment_name])

bounds = lascam.ParameterBounds()

# ======================
# loop through all parameter pairs
# ======================
pair_list = list(combinations(parameters_all, 2))

results = []

for i, (par1, par2) in enumerate(pair_list, start=1):
    print(f'Running combination {i}/{len(pair_list)}: {par1} vs {par2}')

    # best values
    par1_idx = parameters_all.index(par1)
    par2_idx = parameters_all.index(par2)

    par1_best = opt_pars[par1_idx]
    par2_best = opt_pars[par2_idx]

    bnd1 = bounds.bnd[par1]
    bnd2 = bounds.bnd[par2]

    par1_log = use_log_scale(par1, bounds.bnd, mode=log_trans)
    par2_log = use_log_scale(par2, bounds.bnd, mode=log_trans)

    #lb1, ub1 = local_bounds_adaptive(par1_best, bnd1, factor=factor, use_log=par1_log)
    #lb2, ub2 = local_bounds_adaptive(par2_best, bnd2, factor=factor, use_log=par2_log)

    #lb1, ub1 = clip_bounds(lb1, ub1, bnd1)
    #lb2, ub2 = clip_bounds(lb2, ub2, bnd2)
    lb1, ub1 = bnd1
    lb2, ub2 = bnd2

    # grid
    if par1_log:
        par1_series = np.logspace(np.log10(lb1), np.log10(ub1), n_step)
    else:
        par1_series = np.linspace(lb1, ub1, n_step)

    if par2_log:
        par2_series = np.logspace(np.log10(lb2), np.log10(ub2), n_step)
    else:
        par2_series = np.linspace(lb2, ub2, n_step)

    par1_data, par2_data = np.meshgrid(par1_series, par2_series)

    # simulation
    pars_resp_surf = lascam.Parameters()
    pars_resp_surf.update(parameters_all, opt_pars)
    pars_resp_surf.update(**{par1: par1_data, par2: par2_data})

    sim_resp_surf = lascam.lascam(data, pars_resp_surf)

    obj_vals = OFs.split_trotter_matrix(
        obs, sim_resp_surf, years, data.dates_filt
    ).reshape((n_step, n_step))

    # flatten
    x = par1_data.ravel()
    y = par2_data.ravel()
    z = obj_vals.ravel()

    # top % selection
    n_top = max(1, int(np.ceil(len(z) * top_percent / 100.0)))
    top_idx = np.argsort(z)[-n_top:]

    top_mask = np.zeros(len(z), dtype=bool)
    top_mask[top_idx] = True

    threshold_mask = z >= optima_obj * 0.8
    mask = top_mask & threshold_mask

    # spearman
    if np.sum(mask) > 1:
        rho_xy, p_xy = spearmanr(x[mask], y[mask])
    else:
        rho_xy, p_xy = np.nan, np.nan

    # plot
    norm = Normalize(vmin=np.min(z), vmax=np.max(z))

    fig, ax = plt.subplots()

    sc = ax.scatter(
        x, y,
        c=z,
        norm=norm,
        s=5,
        edgecolors='none'
    )

    ax.scatter(
        x[mask], y[mask],
        c=z[mask],
        norm=norm,
        s=5,
        edgecolors='black',
        linewidths=0.8,
        zorder=10
    )

    ax.scatter(
        par1_best, par2_best,
        color='r',
        s=10,
        zorder=20
    )

    ax.set_xlabel(par1)
    ax.set_ylabel(par2)

    if par1_log:
        ax.set_xscale('log')
    if par2_log:
        ax.set_yscale('log')

    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label('Split Trotter')

    plt.title(f'{catchment_name}: {par1} vs {par2}')
    plt.tight_layout()

    fig_name = f'comb{i:03d}_{par1}_{par2}.png'
    plt.savefig('out/' + catchment_name + '/' + fig_name, dpi=300, bbox_inches='tight')
    plt.close()

    # save results
    results.append({
        'combination': f'comb{i}',
        'par1': par1,
        'par2': par2,
        'rho': rho_xy,
        'p': p_xy,
        'n': int(np.sum(mask))
    })


# ======================
# results dataframe
# ======================
results_df = pd.DataFrame(results)
results_df = results_df.set_index('combination')
results_df.to_csv('out/' + catchment_name + '/spearman.csv')