import numpy as np

def filter_nan(obs, sim):
    """Select only non-NaN values from both observed and simulated data.

    Parameters
    ----------
    obs : array-like
        Observed values.
    sim : array-like
        Simulated values.

    Returns
    -------
    tuple
        Tuple of arrays with non-NaN values from both observed and simulated data.
    """

    # Catch the case where we have all NaNs.
    # Rare, but might happen for short timeseries and the lagged benchmarks.
    if np.all(np.isnan(obs)) or np.all(np.isnan(sim)):
        return np.nan, np.nan

    mask = ~np.isnan(obs) & ~np.isnan(sim)
    return obs[mask], sim[mask]


def _apply_filter(obs, sim, data_filter=None):
    obs = np.asarray(obs, float).ravel()
    sim = np.asarray(sim, float).ravel()
    if obs.shape != sim.shape:
        raise ValueError("obs and sim must have the same shape")

    if data_filter is None:
        return obs, sim

    f = np.asarray(data_filter)
    # boolean mask or integer indices both work with numpy indexing
    return obs[f], sim[f]

def nse(obs, sim, data_filter=None, ignore_nan=True):
    obs, sim = _apply_filter(obs, sim, data_filter)

    if ignore_nan:
        obs, sim = filter_nan(obs, sim)
    return 1 - np.sum((obs - sim) ** 2) / np.sum((obs - np.mean(obs)) ** 2)


def kge(obs, sim, data_filter=None, ignore_nan=True):
    obs, sim = _apply_filter(obs, sim, data_filter)

    if ignore_nan:
        obs, sim = filter_nan(obs, sim)

    # corr edge cases
    if np.sum(np.abs(sim) > 1e-20) == 0:
        r = -1.0
    elif np.all(sim == sim[-1]):
        r = -1.0
    else:
        r = np.corrcoef(obs, sim)[0, 1]

    alpha = np.std(sim, ddof=1) / np.std(obs, ddof=1)
    #beta  = np.mean(sim) / np.mean(obs)
    beta  = max(np.mean(sim), 1e-6) / max(np.mean(obs), 1e-6)
    obj = 1.0 - np.sqrt((r - 1)**2 + (alpha - 1)**2 + (beta - 1)**2)
    #if np.isnan(obj):
    #    obj = -1e6
    return obj


def trotter(obs, sim, data_filter=None, ignore_nan=True):
    obs, sim = _apply_filter(obs, sim, data_filter)

    if ignore_nan:
        obs, sim = filter_nan(obs, sim)

    kge_high = kge(obs**1.0, sim**1.0, ignore_nan=False)     # a=1.0
    kge_low  = kge(obs**0.2, sim**0.2, ignore_nan=False)     # a=0.2

    B = -1.0 + max(np.mean(sim), 1e-6) / max(np.mean(obs), 1e-6)
    obj = 0.5 * (kge_high + kge_low) - 5.0 * abs(np.log(B + 1.0))**2.5
    #if np.isnan(obj):
    #    obj = -1e6
    return obj


def nse_bias(obs, sim, data_filter=None, ignore_nan=True):
    obs, sim = _apply_filter(obs, sim, data_filter)

    if ignore_nan:
        obs, sim = filter_nan(obs, sim)
    
    nse = 1 - np.sum((obs - sim) ** 2) / np.sum((obs - np.mean(obs)) ** 2)

    B = -1.0 + max(np.nanmean(sim), 1e-6) / max(np.nanmean(obs), 1e-6)
    obj = nse - 5.0 * abs(np.log(B + 1.0))**2.5
    if np.isnan(obj):
        obj = -1e6
    return obj