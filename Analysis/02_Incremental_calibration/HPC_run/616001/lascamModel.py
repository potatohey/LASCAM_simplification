"""
LASCAM 22p 3s.

"""

import numpy as np
import pandas as pd
import numbers
from numba import njit


class Parameters():
    """container for model parameters.
    """
        
    allowed_keys = {'amn', 'amx', 'bmx', 'fmx', 'fs', 'td', 'alphag', 'alphaa', 
                    'alphab', 'alphac', 'alphaf', 'alphass', 'betag', 'betaa', 
                    'betab', 'betaf', 'gammaa', 'gammab', 'gammaf', 'deltab', 
                    'deltaf', 'mu'}

    def __init__(self, amn=20, amx=400, bmx=2499.99, fmx=500, fs=72.43, td=967, alphag=-0.14, alphaa=2.788, 
                    alphab=0.747, alphac=1, alphaf=4.556, alphass=8, betag=0.192, betaa=50, 
                    betab=0.5, betaf=3, gammaa=0.948, gammab=0.2, gammaf=0.269, deltab=0.3, 
                    deltaf=0.5, mu=0.477):  # we only found robust default values for alphag, betaa, alphac, alphass, betab, deltaf, bmx
        arguments = locals()
        self.__dict__.update((k, v) for k, v in arguments.items()
                             if k in self.allowed_keys)
        # Check parameter values and find number of realisations
        self.check_parameters()

    def update(self, params_to_update=None, x=None, **kwargs):
        """Update a subset of parameters using a vector of values."""
        if params_to_update:
            if isinstance(params_to_update, str):
                params_to_update = [params_to_update]
            n_pars = len(params_to_update)
            # make sure x is a numpy array
            x = np.asarray(x)
            # make 1D array 2D
            if x.ndim == 1:
                x = np.array([x])
            # check parameter array orientation
            if np.shape(x)[-1] != n_pars:
                x = x.transpose()

            for i in range(0, n_pars):
                k = params_to_update[i]
                if k in self.allowed_keys:
                    self.__dict__.update({k: x[:, i]})
                else:
                    print('Warning: update_parameters. ' +
                          'Incorrect parameter name: ' + k)
        self.__dict__.update((k, v) for k, v in
                             kwargs.items() if k in self.allowed_keys)
        self.check_parameters()

    def check_parameters(self):
        """Check length of parameter vectors is 1 or a common value."""
        error_state = False
        error_string = 'lascam: Problem with parameter values'

        len_pars = set()
        for par in self.__dict__.values():
            if isinstance(par, numbers.Real):
                len_pars.update([1])
            else:
                len_pars.update([len(par)])
        if len(set(len_pars)) > 2:
            raise Exception('lascam: One or more parameters ' +
                            'is the wrong length or not a number')
        realisations = max(len_pars)

        # force parameters to be numpy nx1 arrays
        for k in self.allowed_keys:
            self.__dict__[k] = (np.array(self.__dict__[k], dtype=float).
                                reshape((-1, 1)))

        return realisations


class ParameterBounds(object):
    """container for model parameter bounds."""
    allowed_keys = {'amn', 'amx', 'bmx', 'fmx', 'fs', 'td', 'alphag', 'alphaa', 
                    'alphab', 'alphac', 'alphaf', 'alphass', 'betag', 'betaa', 
                    'betab', 'betaf', 'gammaa', 'gammab', 'gammaf', 'deltab', 
                    'deltaf', 'mu'}

    def __init__(self, amn=(0, 500), amx=(80, 1000), bmx=(500, 2500), fmx=(200, 900), fs=(0.05, 400), td=(1, 1500), alphag=(-0.2, 0.2), alphaa=(0.001, 10), 
                    alphab=(0.001, 10), alphac=(0.0001, 10), alphaf=(0.001, 10), alphass=(0.1, 11), betag=(0, 0.2), betaa=(0.01, 10000), 
                    betab=(0.00001, 10), betaf=(0.001, 10), gammaa=(0.001, 10), gammab=(0.1, 1), gammaf=(0.1, 0.7), deltab=(0.1, 5), 
                    deltaf=(0.3, 1), mu=(0.01, 0.99)):
        self.bnd = {'amn':amn, 'amx':amx, 'bmx':bmx, 'fmx':fmx, 'fs':fs, 'td':td, 'alphag':alphag, 'alphaa':alphaa, 
                    'alphab':alphab, 'alphac':alphac, 'alphaf':alphaf, 'alphass':alphass, 'betag':betag, 'betaa':betaa, 
                    'betab':betab, 'betaf':betaf, 'gammaa':gammaa, 'gammab':gammab, 'gammaf':gammaf, 'deltab':deltab, 
                    'deltaf':deltaf, 'mu':mu}

    def update(self, **kwargs):
        """Update individaul parameter limit values."""
        self.bnd.update((k, v) for k, v in
                        kwargs.items() if k in self.allowed_keys)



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


# def objective_function(sim, obs, data_filter):
#     """Calculate Mean Squared Error."""
#     if sim.ndim == 1:
#         sim = sim.reshape((-1, 1))
#     mse = np.nanmean(((obs[data_filter].reshape((-1, 1)) -
#                        sim[data_filter, :])**2), axis=0)
#     return mse


# def objective_function(sim, obs, data_filter, penalty=1e6):
#     if sim.ndim == 1:
#         sim = sim.reshape((-1, 1))

#     # keep only points you want AND where both obs and sim are finite
#     mask = data_filter.copy()
#     mask &= np.isfinite(obs)
#     mask &= np.all(np.isfinite(sim), axis=1)

#     if mask.sum() < 2:
#         return np.array([penalty] * sim.shape[1])

#     obs_m = obs[mask].reshape((-1, 1))
#     sim_m = sim[mask, :]

#     mse = np.mean((obs_m - sim_m) ** 2, axis=0)
#     var = np.var(obs[mask])

#     if not np.isfinite(var) or var <= 0:
#         return np.array([penalty] * sim.shape[1])

#     nse = 1 - mse / var
#     out = -nse
#     out[~np.isfinite(out)] = penalty
#     return out


def lascam(forcing, parameters):
    """Run lascam for required number of realisations and time steps."""

    # def par_vec(x, nrealisations):
    #     if len(x) == 1:
    #         x = np.ones(shape=(nrealisations)) * x
    #     return x.flatten()
    
    
    # # find number of realisations and time steps
    # n_realisations = parameters.check_parameters()
    # # n_steps = len(forcing.precip)
    
    # check forcing is the right type
    if not isinstance(forcing, Data):
        raise Exception('lascam: Forcing input must be a ' +
                        'lascam "Data" class')

    # # Extract parameters so they are compatible with numba
    # params = np.zeros(shape=(n_realisations,22))
    # params[:, 0] = par_vec(parameters.amn, n_realisations)
    # params[:, 1] = par_vec(parameters.amx, n_realisations)
    # params[:, 2] = par_vec(parameters.bmx, n_realisations)
    # params[:, 3] = par_vec(parameters.fmx, n_realisations)
    # params[:, 4] = par_vec(parameters.fs, n_realisations)
    # params[:, 5] = par_vec(parameters.td, n_realisations)
    # params[:, 6] = par_vec(parameters.alphag, n_realisations)
    # params[:, 7] = par_vec(parameters.alphaa, n_realisations)
    # params[:, 8] = par_vec(parameters.alphab, n_realisations)
    # params[:, 9] = par_vec(parameters.alphac, n_realisations)
    # params[:, 10] = par_vec(parameters.alphaf, n_realisations)
    # params[:, 11] = par_vec(parameters.alphass, n_realisations)
    # params[:, 12] = par_vec(parameters.betag, n_realisations)
    # params[:, 13] = par_vec(parameters.betaa, n_realisations)
    # params[:, 14] = par_vec(parameters.betab, n_realisations)
    # params[:, 15] = par_vec(parameters.betaf, n_realisations)
    # params[:, 16] = par_vec(parameters.gammaa, n_realisations)
    # params[:, 17] = par_vec(parameters.gammab, n_realisations)
    # params[:, 18] = par_vec(parameters.gammaf, n_realisations)
    # params[:, 19] = par_vec(parameters.deltab, n_realisations)
    # params[:, 20] = par_vec(parameters.deltaf, n_realisations)
    # params[:, 21] = par_vec(parameters.mu, n_realisations)

    params = np.asarray([
        parameters.amn,
        parameters.amx,
        parameters.bmx,
        parameters.fmx,
        parameters.fs,
        parameters.td,
        parameters.alphag,
        parameters.alphaa,
        parameters.alphab,
        parameters.alphac,
        parameters.alphaf,
        parameters.alphass,
        parameters.betag,
        parameters.betaa,
        parameters.betab,
        parameters.betaf,
        parameters.gammaa,
        parameters.gammab,
        parameters.gammaf,
        parameters.deltab,
        parameters.deltaf,
        parameters.mu,
    ], dtype=float).ravel()

    # # Create output array memory before going to numba code
    # q = np.zeros(shape=(n_steps, n_realisations)) * np.NaN
    # Run the model
    
    q = lascam_run(params, forcing.precip, forcing.pet)
    # q = lascam_solve_model(forcing.precip, forcing.pet, params, q,
    #                     n_realisations, n_steps)
    
    # if n_realisations==1:
    #     q = q.flatten()

    return q


# @njit
# def lascam_solve_model(precip, pet, params, q,
#                         n_realisations, n_steps):

#     for j in range(n_realisations):
#         amn, amx, bmx, fmx, fs, td, alphag, alphaa, \
#         alphab, alphac, alphaf, alphass, betag, betaa, \
#         betab, betaf, gammaa, gammab, gammaf, deltab, \
#         deltaf, mu = params[j,:]

#         # Set the initial conditions
#         S_A = 150
#         S_B = 600
#         S_F = 400
  
#         # Water balance calculations
        
#         # Start DAILY LOOP
#         for i in range(n_steps):
#             P, Ep = precip[i], pet[i]
            
#             # setting the values of non-flux variables:
#             betass = 1                                                                       # fixed parameter
#             betac  = 1                                                                       # fixed parameter
#             grn    = 1                                                                       # no LAI input, set to 1.
#             # imperv = 0                                                                     # impervious area. This is a parameter in the DWER model and is removed here and associated equations are simplified.
#             S_apr = max((S_A - amn) / (amx - amn), 0)                                        # current storage in store A, expressed as a fraction
#             S_bpr = max(min(S_B / bmx, 1), 0)                                                # current storage in store B, expressed as a fraction
#             S_fpr = max(S_F / fmx, 0.0001)                                                   # current storage in store F, expressed as a fraction

#             if S_A > amn:
#                 phiss = min(alphass * (S_apr ** betass), mu)
#             else:
#                 phiss = 0                                                                    # subsurface saturated area

#             if S_A > amn:
#                 phic = min(alphac * (S_apr ** betac), phiss)
#             else:
#                 phic = 0                                                                     # surface saturated area

#             fss = alphaf * (1 - S_bpr) / (S_fpr ** betaf)                                    # subsurface infiltration capacity

#             # flux equations:
#             flux_pg = max(min(alphag * grn + (1 - betag * grn) * P, P), 0)                   # throughfall.
#             flux_eg = P - flux_pg
#             if flux_eg < 0:
#                 test01 = 1

#             if S_A > amn:
#                 flux_qa = betaa * (S_apr ** alphaa)
#             else:
#                 flux_qa = 0                                                                  # flow from A store

#             flux_qse = phic * flux_pg                                                        # saturation excess runoff
#             flux_qie = 0
#             if flux_pg > fs:
#                 flux_qie = (mu - phic) * flux_pg * (1 - fs / flux_pg) ** 2                   # infiltration excess runoff.  Note that this was much more complex, incorporating impervious areas.  Here it is simplified as imperv = 0;

#             flux_qsse = 0
#             flux_qsie = 0
#             if phic < mu:
#                 infilt = flux_pg - flux_qie / (mu - phic)                                    # infiltration
#                 flux_qsse = (phiss - phic) * infilt                                          # Saturation excess subsurface runoff
#                 flux_qsie = 0
#                 if phiss < 1:
#                     flux_qsie = max((mu - phiss) * (infilt - fss / (1 - phiss)), 0)          # Infiltration excess subsurface runoff

#             flux_qss = flux_qsse + flux_qsie                                                 # total subsurface runoff
#             flux_fa  = max(flux_pg - flux_qse - flux_qie - flux_qss, 0)                      # subsurface infiltration
#             flux_r2  = min(phiss * fss, min(10, max(S_A, 0)))                                # recharge from A store to B store

#             if S_A < 0:
#                 flux_ea = 0
#             elif S_A < amn:
#                 flux_ea = Ep * gammaa * grn * (S_A * amn) ** 0.5 / amx
#             else:
#                 flux_ea = Ep * (S_A + amn * (gammaa * grn - 1)) / amx

#             flux_ea = min(flux_ea, Ep)                                                       # evaporation from A store

#             flux_r1 = 0
#             flux_ef = 0
#             if S_F >= 0:
#                 flux_r1 = S_F / td                                                           # recharge from F store
#                 ef1 = grn * (Ep - flux_ea) * max(1 - gammaf * (S_fpr ** (-deltaf)), 0)
#                 flux_ef = max(min(min(ef1, Ep - flux_ea), S_F + flux_fa - flux_r1), 0)        # evapotranspiration from F store

#             flux_qb = 0
#             flux_eb = 0
#             if S_B >= 0:
#                 flux_qb = mu * betab * (np.exp(alphab * S_bpr) - 1)                        # flow from B store
#                 Ep_left = Ep - flux_ea - flux_ef
#                 flux_eb = max(min(gammab * grn * Ep_left * (S_bpr ** deltab), Ep_left), 0)    # evapotranspiration from B store

#             # stores ODEs
#             dS_A = flux_qss + flux_qb - flux_ea - flux_r2 - flux_qa
#             dS_B = flux_r2 - flux_qb - flux_eb + flux_r1
#             dS_F = flux_fa - flux_r1 - flux_ef

            
#             # Then update the storages
#             S_A = S_A + dS_A
#             S_B = S_B + dS_B
#             S_F = S_F + dS_F
            
#             # Calculate total flow
#             q[i, j] = flux_qse + flux_qie + flux_qa   

#             # End DAILY LOOP
#         # End REALISATIONS LOOP

#     return q

@njit
def lascam_run(params, precip, pet):

    amn, amx, bmx, fmx, fs, td, alphag, alphaa, \
    alphab, alphac, alphaf, alphass, betag, betaa, \
    betab, betaf, gammaa, gammab, gammaf, deltab, \
    deltaf, mu = params

    # Set the initial conditions
    S_A, S_B, S_F = [150, 600, 400]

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
            flux_ef = max(min(min(ef1, Ep - flux_ea), S_F + flux_fa - flux_r1), 0)        # evapotranspiration from F store

        flux_qb = 0
        flux_eb = 0
        if S_B >= 0:
            flux_qb = mu * betab * (np.exp(alphab * S_bpr) - 1)                        # flow from B store
            Ep_left = Ep - flux_ea - flux_ef
            flux_eb = max(min(gammab * grn * Ep_left * (S_bpr ** deltab), Ep_left), 0)    # evapotranspiration from B store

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

