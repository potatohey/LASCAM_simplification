import numpy as np
import pandas as pd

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

    obs = np.asarray(obs, float).ravel()
    sim = np.asarray(sim, float).ravel()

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


def _apply_filter_matrix(obs, sim, data_filter=None):
    obs = np.asarray(obs, float)
    sim = np.asarray(sim, float)

    if obs.ndim == 1 and sim.ndim == 2:
        if obs.shape[0] != sim.shape[0]:
            raise ValueError("obs and sim must have the same time dimension")
    elif obs.shape != sim.shape:
        raise ValueError("obs and sim must have the same shape")

    if data_filter is None:
        return obs, sim

    f = np.asarray(data_filter)
    return obs[f, ...], sim[f, ...]


def kge(obs, sim, data_filter=None, ignore_nan=True):
    obs, sim = _apply_filter(obs, sim, data_filter)

    if ignore_nan:
        obs, sim = filter_nan(obs, sim)
    if obs.size < 2:
        return -1e6
    
    # corr edge cases
    if np.sum(np.abs(sim) > 1e-20) == 0:
        r = -1.0
    elif np.all(sim == sim[-1]):
        r = -1.0
    else:
        r = np.corrcoef(obs, sim)[0, 1]

    alpha = np.std(sim, ddof=1) / np.std(obs, ddof=1)
    beta  = np.mean(sim) / np.mean(obs)
    obj = 1.0 - np.sqrt((r - 1)**2 + (alpha - 1)**2 + (beta - 1)**2)
    if np.isnan(obj):
        obj = -1e6
    return obj


def trotter(obs, sim, data_filter=None, ignore_nan=True):
    obs, sim = _apply_filter(obs, sim, data_filter)

    if ignore_nan:
        obs, sim = filter_nan(obs, sim)
    
    kge_high = kge(obs**1.0, sim**1.0, ignore_nan=False)     # a=1.0
    kge_low  = kge(obs**0.2, sim**0.2, ignore_nan=False)     # a=0.2

    B = -1.0 + max(np.nanmean(sim), 1e-6) / max(np.nanmean(obs), 1e-6)
    obj = 0.5 * (kge_high + kge_low) - 5.0 * abs(np.log(B + 1.0))**2.5
    if np.isnan(obj):
        obj = -1e6
    return obj


def split_trotter(obs, sim, years, data_filter=None, ignore_nan=True):
    """
    Split by year, compute Trotter within each year, then average.

    data_filter (optional) is applied first, then the remaining points are grouped by years.
    """
    obs, sim = _apply_filter(obs, sim, data_filter)

    years = np.asarray(years).ravel()
    if data_filter is not None:
        years = years[np.asarray(data_filter)]

    vals = []
    for y in np.unique(years):
        i = years == y
        if np.nanmean(obs[i]) <= 0:   # or < some small threshold
            continue
        if np.sum(i) <= 2:  # correlation is always 1.0 for 2 points only
            continue

        vals.append(trotter(obs[i], sim[i]))

    obj = np.mean(vals)
    if np.isnan(obj):
        obj = -1e6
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



def split_trotter_by_year(obs, sim, years, data_filter=None, min_dates_pd = 1):
    """
    Compute Trotter per year and return results as a DataFrame.
    """

    obs, sim = _apply_filter(obs, sim, data_filter)

    years = np.asarray(years).ravel()
    if data_filter is not None:
        years = years[np.asarray(data_filter)]

    rows = []
    valid_vals = []

    for y in np.unique(years):
        i = years == y

        if np.nanmean(obs[i]) <= 0:
            rows.append({"year": y - 1 + min_dates_pd, "trotter": np.nan, "status": "ignored_obs_le_0"})
            continue

        val = trotter(obs[i], sim[i])

        if np.isnan(val):
            rows.append({"year": y - 1 + min_dates_pd, "trotter": np.nan, "status": "nan"})
        else:
            rows.append({"year": y - 1 + min_dates_pd, "trotter": val, "status": "ok"})
            valid_vals.append(val)

    return pd.DataFrame(rows)



def split_trotter_matrix(obs, sim, years, data_filter=None, ignore_nan=True):
    """
    Split by year, compute Trotter within each year for each column,
    then average across years.

    Parameters
    ----------
    obs : array_like
        Shape (time,) or (time, n_series)
    sim : array_like
        Shape (time,) or (time, n_series)
    years : array_like
        Shape (time,)
    data_filter : optional
        Applied along the time axis before grouping by year.

    Returns
    -------
    float or ndarray
        Scalar for 1D input, shape (n_series,) for matrix input.
    """
    obs, sim = _apply_filter_matrix(obs, sim, data_filter)

    years = np.asarray(years).ravel()
    if data_filter is not None:
        years = years[np.asarray(data_filter)]

    obs = np.asarray(obs, float)
    sim = np.asarray(sim, float)

    # Case 1: both 1D
    if obs.ndim == 1 and sim.ndim == 1:
        vals = []

        for y in np.unique(years):
            i = years == y

            if np.sum(i) <= 2:
                continue

            o = obs[i]
            s = sim[i]

            if np.nanmean(o) <= 0:
                continue

            vals.append(trotter(o, s, ignore_nan=ignore_nan))

        obj = np.nanmean(vals)
        if np.isnan(obj):
            obj = -1e6
        return obj

    # Case 2: obs is 1D, sim is 2D
    if obs.ndim == 1 and sim.ndim == 2:
        n_series = sim.shape[1]
        vals = []

        for y in np.unique(years):
            i = years == y

            if np.sum(i) <= 2:
                continue

            o = obs[i]
            yearly_vals = np.full(n_series, np.nan)

            if np.nanmean(o) <= 0:
                continue

            for j in range(n_series):
                s = sim[i, j]
                yearly_vals[j] = trotter(o, s, ignore_nan=ignore_nan)

            vals.append(yearly_vals)

        if len(vals) == 0:
            obj = np.full(n_series, -1e6)
        else:
            vals = np.asarray(vals)        # shape (n_years, n_series)
            obj = np.nanmean(vals, axis=0) # shape (n_series,)
            obj[np.isnan(obj)] = -1e6

        return obj

    # Case 3: both 2D
    if obs.ndim == 2 and sim.ndim == 2:
        if obs.shape != sim.shape:
            raise ValueError("obs and sim must have the same shape when both are 2D")

        n_series = sim.shape[1]
        vals = []

        for y in np.unique(years):
            i = years == y

            if np.sum(i) <= 2:
                continue

            yearly_vals = np.full(n_series, np.nan)

            for j in range(n_series):
                o = obs[i, j]
                s = sim[i, j]

                if np.nanmean(o) <= 0:
                    continue

                yearly_vals[j] = trotter(o, s, ignore_nan=ignore_nan)

            vals.append(yearly_vals)

        if len(vals) == 0:
            obj = np.full(n_series, -1e6)
        else:
            vals = np.asarray(vals)        # shape (n_years, n_series)
            obj = np.nanmean(vals, axis=0) # shape (n_series,)
            obj[np.isnan(obj)] = -1e6

        return obj

    raise ValueError("Unsupported shapes for obs and sim")