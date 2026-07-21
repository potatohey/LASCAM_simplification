"""
Sacramento Soil Moisture Accounting (SAC-SMA) model
Translated from the hydromad R/C implementation (Felix Andrews, Joseph Guillaume)
originally based on the NWS/University of Arizona MOSCEM / fland1.c code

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
def sacramento(
    params,
    precip,
    pet,
    state0=None,
    etmult=1.0,
    dt=1.0,
    min_ninc=20
):
    """
    Sacramento Soil Moisture Accounting model.

    Inputs
    ------
    params : tuple/list/np.ndarray
        Model parameters in this order:

        (
            uztwm, uzfwm, uzk, pctim, adimp, zperc, rexp,
            lztwm, lzfsm, lzfpm, lzsk, lzpk, pfree
        )

    precip : array-like
        Precipitation time series.

    pet : array-like
        Potential evapotranspiration time series.

    state0 : tuple/list/np.ndarray or None
        Initial states as fractions of store capacities, in this order:

        (
            uztwc_0, uzfwc_0, lztwc_0,
            lzfsc_0, lzfpc_0, adimc_0
        )

        If None, all initial state fractions default to 0.5.

    etmult : float
        PET multiplier.

    dt : float
        Timestep length in days.

    min_ninc : int
        Minimum number of inner substeps.

    """

    (
        uztwm, uzfwm, uzk, pctim, adimp, zperc, rexp,
        lztwm, lzfsm, lzfpm, lzsk, lzpk, pfree
    ) = params

    if state0 is None:
        state0 = (0.5, 0.5, 0.5, 0.5, 0.5, 0.5)

    (
        uztwc_0, uzfwc_0, lztwc_0,
        lzfsc_0, lzfpc_0, adimc_0
    ) = state0

    P = precip
    E = pet
    n = len(P)

    if len(E) != n:
        raise ValueError("precip and pet must have the same length.")

    if len(params) != 13:
        raise ValueError("params must contain 13 Sacramento parameters.")

    if len(state0) != 6:
        raise ValueError("state0 must contain 6 initial state values.")

    # Fixed parameters (consistent with hydromad C implementation)
    riva  = 0.0   # riparian vegetation area fraction
    side  = 0.0   # ratio of deep recharge to channel baseflow
    rserv = 0.3   # fraction of LZ free water unavailable for ET redistribution

    parea = 1.0 - adimp - pctim
    if parea < 0:
        raise ValueError("pctim + adimp must be <= 1.")

    tiny = 1e-5

    # Initial states (absolute mm)
    uztwc = uztwc_0 * uztwm
    uzfwc = uzfwc_0 * uzfwm
    lztwc = lztwc_0 * lztwm
    lzfsc = lzfsc_0 * lzfsm
    lzfpc = lzfpc_0 * lzfpm
    adimc = adimc_0 * (uztwm + lztwm)

    # Output arrays
    U_out    = np.zeros(n)
    roimp_ts = np.zeros(n)
    sdro_ts  = np.zeros(n)
    ssur_ts  = np.zeros(n)
    sif_ts   = np.zeros(n)
    bfp_ts   = np.zeros(n)
    bfs_ts   = np.zeros(n)
    bfcc_ts  = np.zeros(n)
    sett_ts  = np.zeros(n)
    se1_ts   = np.zeros(n)
    se3_ts   = np.zeros(n)
    se4_ts   = np.zeros(n)   # riparian ET (et4), always 0 when riva=0 but included for completeness
    se5_ts   = np.zeros(n)
    uztwc_ts = np.zeros(n)
    uzfwc_ts = np.zeros(n)
    lztwc_ts = np.zeros(n)
    lzfsc_ts = np.zeros(n)
    lzfpc_ts = np.zeros(n)
    adimc_ts = np.zeros(n)

    for t in range(n):

        # Handle missing rainfall/PET values (following the same idea as the original R wrapper).
        # Missing inputs are treated as 0.0 during the model update,
        # but the final output for this timestep is set back to NaN later.
        bad  = np.isnan(P[t]) or np.isnan(E[t])
        pr    = 0.0 if np.isnan(P[t]) else P[t]
        edmnd = (0.0 if np.isnan(E[t]) else E[t]) * etmult

        # ----------------------------------------------------------------
        # 1. Evapotranspiration
        # ----------------------------------------------------------------

        # ET from upper zone tension water
        et1 = edmnd * uztwc / uztwm if uztwm > 0 else 0.0
        red = edmnd - et1
        uztwc -= et1
        et2 = 0.0

        if uztwc <= 0:
            # UZ tension water exhausted: take remaining demand from UZ free water
            et1 += uztwc
            uztwc = 0.0
            red = edmnd - et1
            if uzfwc < red:
                et2 = uzfwc
                uzfwc = 0.0
                red -= et2
            else:
                et2 = red
                uzfwc -= et2
                red = 0.0
        else:
            # Redistribute UZ moisture so tension and free water are at equal relative filling
            if uztwm > 0 and uzfwm > 0:
                if (uztwc / uztwm) < (uzfwc / uzfwm):
                    uzrat = (uztwc + uzfwc) / (uztwm + uzfwm)
                    uztwc = uztwm * uzrat
                    uzfwc = uzfwm * uzrat

        if uztwc < tiny: uztwc = 0.0
        if uzfwc < tiny: uzfwc = 0.0

        # ET from lower zone tension water
        et3 = red * lztwc / (uztwm + lztwm) if (uztwm + lztwm) > 0 else 0.0
        lztwc -= et3
        if lztwc < 0:
            et3 += lztwc
            lztwc = 0.0

        # Resupply LZ tension water from LZ free water when tension is proportionally drier
        # (rserv fraction of LZ free water is reserved and unavailable for this)
        saved = rserv * (lzfpm + lzfsm)
        denom = lztwm + lzfpm + lzfsm - saved
        if lztwm > 0 and denom > 0:
            ratlzt = lztwc / lztwm
            ratlz  = (lztwc + lzfpc + lzfsc - saved) / denom
            if ratlzt < ratlz:
                delta  = (ratlz - ratlzt) * lztwm
                lztwc += delta
                lzfsc -= delta
                if lzfsc < 0:
                    lzfpc += lzfsc
                    lzfsc = 0.0

        if lztwc < tiny: lztwc = 0.0

        # ET from additional impervious area store (et5), scaled by adimp
        et5 = et1 + (red + et2) * (adimc - et1 - uztwc) / (uztwm + lztwm) \
              if (uztwm + lztwm) > 0 else 0.0
        adimc -= et5
        if adimc < 0:
            et5 += adimc
            adimc = 0.0
        et5 *= adimp

        # ----------------------------------------------------------------
        # 2. Fill upper zone tension water with rainfall
        # ----------------------------------------------------------------

        twx = pr + uztwc - uztwm   # rainfall excess after filling UZ tension water
        if twx < 0:
            uztwc += pr
            twx = 0.0
        else:
            uztwc = uztwm

        adimc += pr - twx

        # Direct runoff from permanent impervious area
        roimp = pr * pctim

        # ----------------------------------------------------------------
        # 3. Inner sub-steps (improves numerical stability)
        # ----------------------------------------------------------------

        sbf       = 0.0   # total baseflow accumulator
        bfp_total = 0.0   # primary baseflow accumulator (for return_state)
        bfs_total = 0.0   # supplemental baseflow accumulator (for return_state)
        ssur = 0.0   # surface runoff
        sif  = 0.0   # interflow
        sdro = 0.0   # additional impervious area direct runoff

        # Sub-step count scales with available water (matches fland1.c heuristic)
        ninc = max(int(np.floor(1.0 + 0.2 * (uzfwc + twx))), int(min_ninc), 1)
        dinc = dt / ninc
        pinc = twx / ninc   # rainfall excess per sub-step

        # Exact discrete-time drainage fractions for sub-step length
        duz  = 1.0 - (1.0 - uzk)  ** dinc
        dlzp = 1.0 - (1.0 - lzpk) ** dinc
        dlzs = 1.0 - (1.0 - lzsk) ** dinc

        for _ in range(ninc):
            adsur = 0.0

            # Additional impervious area runoff (quadratic function of saturation)
            ratio = (adimc - uztwc) / lztwm if lztwm > 0 else 0.0
            ratio = max(ratio, 0.0)
            addro = pinc * ratio ** 2

            # Baseflow from LZ primary free water
            bfp_inc  = lzfpc * dlzp
            lzfpc   -= bfp_inc
            if lzfpc <= 0.0001:
                bfp_inc += lzfpc
                lzfpc = 0.0

            # Baseflow from LZ supplemental free water
            bfs_inc  = lzfsc * dlzs
            lzfsc   -= bfs_inc
            if lzfsc <= 0.0001:
                bfs_inc += lzfsc
                lzfsc = 0.0

            sbf       += bfp_inc + bfs_inc
            bfp_total += bfp_inc
            bfs_total += bfs_inc

            # Percolation and interflow
            if (pinc + uzfwc) <= 0.01:
                # Negligible water: skip percolation/interflow, just add to UZ free water
                uzfwc += pinc
            else:
                # Base percolation rate (proportional to LZ drainage capacity)
                percm = lzfpm * dlzp + lzfsm * dlzs

                # Scale by relative UZ free water content
                perc = percm * uzfwc / uzfwm if uzfwm > 0 else 0.0

                # Amplify by LZ deficiency (drier LZ = faster percolation)
                total_lz = lztwm + lzfpm + lzfsm
                defr = max(1.0 - (lztwc + lzfpc + lzfsc) / total_lz, 0.0) \
                       if total_lz > 0 else 0.0
                perc *= 1.0 + zperc * defr ** rexp

                # Cannot exceed available UZ free water
                perc = min(perc, uzfwc)
                uzfwc -= perc

                # Cannot overfill LZ stores
                check = lztwc + lzfpc + lzfsc + perc - lztwm - lzfpm - lzfsm
                if check > 0:
                    perc     -= check
                    uzfwc    += check

                # Interflow: lateral drainage from UZ free water
                interflow = uzfwc * duz
                sif      += interflow
                uzfwc    -= interflow

                # Distribute percolation into LZ stores
                # (1 - pfree) fraction fills LZ tension water first
                perct = perc * (1.0 - pfree)
                if perct + lztwc <= lztwm:
                    lztwc += perct
                    percf  = 0.0
                else:
                    percf  = lztwc + perct - lztwm
                    lztwc  = lztwm

                # pfree fraction (plus tension overflow) goes to LZ free water stores
                percf += perc * pfree

                if percf > 0:
                    # Split between primary and supplemental proportional to remaining capacity,
                    # weighted by primary fraction of total LZ free water capacity
                    if (lzfpm + lzfsm) > 0:
                        hpl = lzfpm / (lzfpm + lzfsm)
                    else:
                        hpl = 0.0

                    ratlp = lzfpc / lzfpm if lzfpm > 0 else 0.0
                    ratls = lzfsc / lzfsm if lzfsm > 0 else 0.0
                    denom2 = 2.0 - ratlp - ratls

                    fracp = hpl * 2.0 * (1.0 - ratlp) / denom2 if denom2 != 0 else 1.0
                    fracp = min(max(fracp, 0.0), 1.0)

                    percs  = percf * (1.0 - fracp)
                    lzfsc += percs
                    if lzfsc > lzfsm:
                        percs -= lzfsc - lzfsm
                        lzfsc  = lzfsm

                    lzfpc += percf - percs
                    if lzfpc >= lzfpm:
                        excess = lzfpc - lzfpm
                        lztwc += excess
                        lzfpc  = lzfpm

                # Add sub-step rainfall excess to UZ free water; overflow → surface runoff
                if pinc > 0:
                    if pinc + uzfwc <= uzfwm:
                        uzfwc += pinc
                    else:
                        sur    = pinc + uzfwc - uzfwm
                        uzfwc  = uzfwm
                        ssur  += sur * parea
                        adsur  = sur * (1.0 - addro / pinc)
                        ssur  += adsur * adimp

            # Update additional impervious area store
            adimc += pinc - addro - adsur
            if adimc > uztwm + lztwm:
                addro += adimc - (uztwm + lztwm)
                adimc  = uztwm + lztwm
            sdro += addro * adimp
            if adimc < tiny:
                adimc = 0.0

        # ----------------------------------------------------------------
        # 4. Assemble total channel inflow
        # ----------------------------------------------------------------

        eused = et1 + et2 + et3
        sif  *= parea
        tbf   = sbf * parea
        bfcc  = tbf / (1.0 + side)

        et4   = (edmnd - eused) * riva   # riparian ET (zero when riva=0)

        surf  = roimp + sdro + ssur + sif
        total = surf + bfcc - et4
        total = max(total, 0.0)

        if adimc < uztwc:
            adimc = uztwc

        # Restore NaN for missing-input timesteps (matching hydromad behaviour)
        if bad:
            total = np.nan

        U_out[t]    = total
        roimp_ts[t] = roimp
        sdro_ts[t]  = sdro
        ssur_ts[t]  = ssur
        sif_ts[t]   = sif
        bfp_ts[t]   = bfp_total * parea   # timestep total, scaled to pervious area
        bfs_ts[t]   = bfs_total * parea
        bfcc_ts[t]  = bfcc
        se4_ts[t]   = et4
        sett_ts[t]  = (eused * parea) + et4 + et5
        se1_ts[t]   = et1
        se3_ts[t]   = et3
        se5_ts[t]   = et5
        uztwc_ts[t] = uztwc
        uzfwc_ts[t] = uzfwc
        lztwc_ts[t] = lztwc
        lzfsc_ts[t] = lzfsc
        lzfpc_ts[t] = lzfpc
        adimc_ts[t] = adimc

    return U_out


def obj_func(params, precip, pet, state0, obs, years, data_filter):
    sim = sacramento(params, precip, pet, state0)
    return -OFs.split_trotter(obs, sim, years, data_filter)
