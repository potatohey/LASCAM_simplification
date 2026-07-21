"""
LASCAM 15p 3s.

Changes related to LASCAM22:
seven parameters were set at their default values according to the LASCAM simplification project
- alphag: -0.14
- bmx: 2500
- alphac: 1
- alphass: 8
- betaa: 50
- betab: 0.5
- deltaf: 0.5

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
def lascam(params, precip, pet, state0):

    amn, amx, fmx, fs, td, alphaa, \
    alphab, alphaf, betag, betaf, \
    gammaa, gammab, gammaf, deltab, \
    mu = params

    # default values
    alphag = -0.14
    bmx = 2500
    alphac = 1
    alphass = 8
    betaa = 50
    betab = 0.5
    deltaf = 0.5

    # Set the initial conditions
    S_A, S_B, S_F = state0

    # Water balance calculations
    q = np.empty_like(precip)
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
            flux_ef = max(min(min(ef1, Ep - flux_ea), S_F + flux_fa - flux_r1), 0)       # evapotranspiration from F store

        flux_qb = 0
        flux_eb = 0
        if S_B >= 0:
            flux_qb = mu * betab * (np.exp(alphab * S_bpr) - 1)                          # flow from B store
            Ep_left = Ep - flux_ea - flux_ef
            flux_eb = max(min(gammab * grn * Ep_left * (S_bpr ** deltab), Ep_left), 0)   # evapotranspiration from B store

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

        # End DAILY LOOP

    return q


def obj_func(params, precip, pet, state0, obs, years, data_filter):
    sim = lascam(params, precip, pet, state0)
    return -OFs.split_trotter(obs, sim, years, data_filter)
