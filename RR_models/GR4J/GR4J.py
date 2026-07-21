"""
GR4J rainfall-runoff model
Translated from the hydromad R implementation (Felix Andrews, Joseph Guillaume)
originally based on the GR4J model by Perrin et. al. (2003)

https://github.com/hydromad/hydromad/tree/master
"""


import numpy as np
import pandas as pd
from numba import njit  # install this package first through python -m pip install numba
import OFs


class Data():
    """container for model forcing."""

    def __init__(self, timeseries, warm_up_end=[],
                 obj_fn_calc_start=[], obj_fn_calc_end=[],
                 leave_out_start=[], leave_out_end=[]):
        # self.data = timeseries
        self.obj_fn_calc_start = obj_fn_calc_start
        self.obj_fn_calc_end = obj_fn_calc_end
        self.warm_up_end = warm_up_end
        self.leave_out_start = leave_out_start
        self.leave_out_end = leave_out_end
        """The objective function is calculated using all the data unless
        at least some of the above dates are specified.  These dates cause
        data to be left out as follows:
            warm_up_end: dates up to and including warm_up_end are excluded
            obj_fn_start: dates before obj_fn_start are excluded
            obj_fn_end: dates after obj_fn_end are excluded
            leave_out_start and leave_out_end: dates in the period
                leave_out_start to leave_out_end inclusive are excluded"""

        # check time series is a DataFrame indexed by date
        if not isinstance(timeseries, pd.DataFrame):
            raise Exception('lascam: timeseries input must be "DataFrame"')
        if timeseries.index.name != 'date':
            raise Exception('lascam: timeseries dataframe index must be date')

        # Extract timeseries into individual arrays
        #self.days_in_month = timeseries.index.daysinmonth.to_numpy()
        self.dates = timeseries.index.to_numpy()
        self.precip = timeseries.precipitation.to_numpy()
        self.pet = timeseries.pet.to_numpy()
        self.runoff = timeseries.runoff.to_numpy()

        # Set up calibration period filter
        self.dates_filt = np.ones_like(self.precip, dtype=bool)
        if self.warm_up_end:
            self.dates_filt[self.dates <= self.warm_up_end] = False
        if self.obj_fn_calc_start:
            self.dates_filt[self.dates < self.obj_fn_calc_start] = False
        if self.obj_fn_calc_end:
            self.dates_filt[self.dates > self.obj_fn_calc_end] = False
        if self.leave_out_start:
            f = np.all([self.dates <= self.leave_out_end,
                        self.dates >= self.leave_out_start], axis=0)
            self.dates_filt[f] = False
        self.dates_filt[np.isnan(self.runoff)] = False


@njit
def gr4j(
    params,
    precip,
    pet,
    state0=None,
    etmult=1.0,
    split=0.9,
    epsilon=0.0
):
    """
    GR4J rainfall-runoff model.

    Inputs
    ------
    params : tuple/list/np.ndarray
        Model parameters in this order:

        (
            x1,  # production store capacity, mm
            x2,  # groundwater exchange coefficient, mm
            x3,  # routing store capacity, mm
            x4   # unit hydrograph time base, days
        )

    precip : array-like
        Precipitation time series, usually mm/day.

    pet : array-like
        Potential evapotranspiration time series, usually mm/day.

    state0 : tuple/list/np.ndarray or None
        Initial states as fractions of store capacities:

        (
            S_0,  # initial production store level as fraction of x1
            R_0   # initial routing store level as fraction of x3
        )

        If None:
            S_0 = 0.5
            R_0 = 0.0

    etmult : float
        PET multiplier. Default is 1.0.

    split : float
        Fraction of effective rainfall routed through UH1/routing store.
        Default is 0.9, matching hydromad.

    epsilon : float
        Small simulated values below this are set to zero.

    Output
    ------
    Q : np.ndarray
        Total routed streamflow in mm per timestep.
    """

    # ------------------------------------------------------------------
    # 0. Inputs
    # ------------------------------------------------------------------

    x1 = float(params[0])
    x2 = float(params[1])
    x3 = float(params[2])
    x4 = float(params[3])

    if state0 is None:
        state0 = (0.5, 0.0)

    S_0 = float(state0[0])
    R_0 = float(state0[1])

    P = precip
    E = pet

    n_steps = len(P)

    # Handle missing rainfall/PET values (following the same idea as the original R wrapper).
    # Missing inputs are treated as 0.0 during the model update,
    # but the final output for this timestep is set back to NaN later.
    bad_input = np.isnan(P) | np.isnan(E)

    # ------------------------------------------------------------------
    # 1. Production store
    # ------------------------------------------------------------------

    U = np.zeros(n_steps)    # effective rainfall to routing
    S = np.zeros(n_steps)    # production store state
    ET = np.zeros(n_steps)   # actual evapotranspiration

    S_prev = S_0 * x1

    for t in range(n_steps):

        # Check whether rainfall or PET is missing at this timestep.
        # If either value is missing, we still run the model using 0.0 for that input,
        # but later set the output streamflow for this timestep back to NaN.
        if np.isnan(P[t]) or np.isnan(E[t]):
            bad_input[t] = True
            p_t = 0.0
            e_t = 0.0
        else:
            p_t = P[t]
            e_t = E[t] * etmult

        Pn = p_t - e_t
        if Pn < 0.0:
            Pn = 0.0

        En = e_t - p_t
        if En < 0.0:
            En = 0.0

        St_x1 = S_prev / x1

        Ps = 0.0
        ET[t] = 0.0

        if Pn > 0.0:
            tanh_p = np.tanh(Pn / x1)

            # Part of net rainfall fills the production store.
            Ps = (
                x1
                * (1.0 - St_x1 ** 2.0)
                * tanh_p
                / (1.0 + St_x1 * tanh_p)
            )

        else:
            tanh_e = np.tanh(En / x1)

            # Actual evapotranspiration from the production store.
            ET[t] = (
                S_prev
                * (2.0 - St_x1)
                * tanh_e
                / (1.0 + (1.0 - St_x1) * tanh_e)
            )

        S[t] = S_prev - ET[t] + Ps

        # Percolation leakage from the production store.
        perc = S[t] * (
            1.0
            - (1.0 + ((4.0 / 9.0) * (S[t] / x1)) ** 4.0) ** (-0.25)
        )

        S[t] = S[t] - perc

        # Effective rainfall passed to routing.
        U[t] = perc + (Pn - Ps)

        # Match hydromad: re-insert missing values in U.
        if bad_input[t]:
            U[t] = np.nan

        S_prev = S[t]

    # ------------------------------------------------------------------
    # 2. Unit hydrographs
    # ------------------------------------------------------------------

    n_uh1 = int(np.ceil(x4))
    n_uh2 = int(np.ceil(2.0 * x4))

    SH1 = np.zeros(n_uh1)
    UH1 = np.zeros(n_uh1)

    # SH1 cumulative curve.
    for i in range(n_uh1):
        tt = float(i + 1)
        val = (tt / x4) ** 2.5

        if val > 1.0:
            val = 1.0

        SH1[i] = val

        # UH1 is the difference between successive SH1 values.
        if i == 0:
            UH1[i] = SH1[i]
        else:
            UH1[i] = SH1[i] - SH1[i - 1]

    SH2 = np.zeros(n_uh2)
    UH2 = np.zeros(n_uh2)

    # SH2 cumulative curve.
    for i in range(n_uh2):
        tt = float(i + 1)

        if tt <= x4:
            SH2[i] = 0.5 * (tt / x4) ** 2.5
        elif tt < 2.0 * x4:
            SH2[i] = 1.0 - 0.5 * (2.0 - tt / x4) ** 2.5
        else:
            SH2[i] = 1.0

        if SH2[i] > 1.0:
            SH2[i] = 1.0

        # UH2 is the difference between successive SH2 values.
        if i == 0:
            UH2[i] = SH2[i]
        else:
            UH2[i] = SH2[i] - SH2[i - 1]

    # ------------------------------------------------------------------
    # 3. Route effective rainfall through UH1 and UH2
    # ------------------------------------------------------------------

    bad_U = np.zeros(n_steps, dtype=np.bool_)

    Q9 = np.zeros(n_steps)
    Q1 = np.zeros(n_steps)

    # One-sided convolution with zero padding.
    # Equivalent to hydromad's filter.pad0(..., sides = 1).
    for t in range(n_steps):

        if np.isnan(U[t]):
            bad_U[t] = True

        for k in range(n_uh1):
            j = t - k
            if j >= 0:
                if not np.isnan(U[j]):
                    Q9[t] += UH1[k] * split * U[j]

        for k in range(n_uh2):
            j = t - k
            if j >= 0:
                if not np.isnan(U[j]):
                    Q1[t] += UH2[k] * (1.0 - split) * U[j]

    # ------------------------------------------------------------------
    # 4. Routing store and direct branch
    # ------------------------------------------------------------------

    Xr = np.zeros(n_steps)  # routing-store outflow
    Xd = np.zeros(n_steps)  # direct branch outflow
    R = np.zeros(n_steps)   # routing store state
    Q = np.zeros(n_steps)   # total streamflow

    R_prev = R_0 * x3

    for t in range(n_steps):
        Rt_x3 = R_prev / x3

        # Groundwater exchange term.
        F = x2 * Rt_x3 ** 3.5

        # Routing store level before outflow.
        R[t] = R_prev + Q9[t] + F

        if R[t] < 0.0:
            R[t] = 0.0

        # Outflow from routing store.
        Xr[t] = R[t] * (
            1.0 - (1.0 + (R[t] / x3) ** 4.0) ** (-0.25)
        )

        R[t] = R[t] - Xr[t]

        # Direct branch flow.
        Xd[t] = Q1[t] + F

        if Xd[t] < 0.0:
            Xd[t] = 0.0

        # Remove tiny values if requested.
        if Xr[t] < epsilon:
            Xr[t] = 0.0
        if Xd[t] < epsilon:
            Xd[t] = 0.0

        # Match hydromad: missing U gives missing routed flow,
        # while the routing store state continues.
        if bad_U[t]:
            Xr[t] = np.nan
            Xd[t] = np.nan
            Q[t] = np.nan
        else:
            Q[t] = Xr[t] + Xd[t]

        R_prev = R[t]

    return Q


def obj_func(params, precip, pet, state0, obs, years, data_filter):
    sim = gr4j(params, precip, pet, state0)
    return -OFs.split_trotter(obs, sim, years, data_filter)
