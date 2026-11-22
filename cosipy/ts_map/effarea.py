import numpy as np

import numba
from numba import prange

import astropy.units as u

from histpy import Histogram

from .util import (
    interp_weights,
    interp_weights_hp,
)


class EffectiveArea:

    def __init__(self, eff_area : Histogram):

        self.axes = eff_area.axes

        self.eff_area = eff_area.contents.value

        # cached values created by prepare()
        self.ei_intpts = None

    @property
    def dtype(self):
        return self._eff_area.dtype

    def prepare(self, ei_energies, ei_fluxes):
        """
        Prepare to compute expected event rates for source directions
        over a defined set of energies and associated flux weights.
        The source directions are supplied later.

        PARAMETERS
        ----------
        ei_energies : Quantity array
          energies to use for expectation calculation
        ei_fluxes : Quantity array
          flux weights for each energy in expectation

        """

        ei_bins, ei_weights = interp_weights(self.axes['Ei'],
                                             ei_energies)

        # incorporate flux weighting into interpolation weights
        ei_weights *= ei_fluxes[:,None]

        self.ei_intpts = (ei_bins, ei_weights)


    def expected_event_rate(self, source_colat, source_lon):
        """
        Compute rate of observed events for one or more source directions.
        Event rate is effective area (cm^2) times incident flux
        (events / cm^2 / s).  Average the rate for each source
        direction over Ei using the Ei points and flux weights
        provided to prepare().

        PARAMETERS
        ----------
        source_colat : scalar or ndarray
           source co-latitude angle (radians)
        source_lon : scalar or ndarray
           source longitude angle (radians)

        RETURNS
        -------
        Ei-averaged event rates per source direction; scalar if one
        direction, ndarray otherwise

        """

        if np.isscalar(source_colat):
            source_colat = np.atleast_1d(source_colat)
            source_lon   = np.atleast_1d(source_lon)
            is_scalar = True
        else:
            is_scalar = False

        src_intpts = interp_weights_hp(self.axes["NuLambda"],
                                       source_colat,
                                       source_lon,
                                       lonlat=False)

        rates = self._exp_event_rate_impl(self.eff_area,
                                          (src_intpts,), self.ei_intpts)

        if is_scalar:
            rates = rates[0] * u.Hz
        else:
            rates = u.Quantity(rates, unit = u.Hz, copy=False)

        return rates

    @staticmethod
    @numba.jit(nopython=True, fastmath=True, nogil=True, parallel=True, cache=True)
    def _exp_event_rate_impl(A, ev_intpts, ei_intpts):
        """
        Multilinear interpolation AND summing over Ei for a vector of
        n_pts data points into a matrix A, for which we've precomputed
        the interpolators (bins + weights) on each axis of A.

        This implementation assumes the following:
          * number of bins per axis of A: (4, 2)
          * Ei is on axis 1

        The interpolators for each axis are given as pairs (bins,
        weights) whose members are produced by the function
        histpy.Axis/HealpixAxis.interp_weights().  Each member is
        assumed to be a *NumPy array*.  For all axes except Ei, the
        pairs are supplied in ev_intpts, and their members have common
        vector length n_pts .  For axis Ei, the pair is supplied in
        ei_pts, and their members' length is n_epts. We also
        supply n_epts real weights in ei_flux.

        This function performs one multilinear interpolation into A
        for all data points of ev_intpts for *each* of the Ei points
        in ei_intpts.  The resulting interpolated values are summed to
        produce a final interpolated value for each data point.

        PARAMETERS
        ----------
        A    : array
        2-dimensional NumPy array
        npts : int
        number of data points to interpolate
        ev_intpts : tuple
        tuple of pairs (bins, weights) per dimension of A *other* than
        Ei, as returned by histpy.Axis.interp_weights()
        ei_intpts : tuple
        tuple (bins, weights) for Ei dimension of A as returend by
          histpy.Axis.interp_weights()

        RETURNS
        -------
        array of npts interpolated/Ei-summed values

        """

        # numbers of input points and Ei points
        n_pts = len(ev_intpts[0][0])
        n_epts = len(ei_intpts[0])

        # extract bins/weights from each non-Ei dimension
        b_0, w_0 = ev_intpts[0]

        ei_bins, ei_weights = ei_intpts
        res = np.zeros(n_pts, dtype=A.dtype)

        for i in prange(n_pts):
            for e in range(n_epts):
                b_1 = ei_bins[e]
                w_1 = ei_weights[e]
                res[i] += ((A[b_0[i,0], b_1[0]]) * w_1[0] + (A[b_0[i,0], b_1[1]]) * w_1[1]) * w_0[i,0] + ((A[b_0[i,1], b_1[0]]) * w_1[0] + (A[b_0[i,1], b_1[1]]) * w_1[1]) * w_0[i,1] + ((A[b_0[i,2], b_1[0]]) * w_1[0] + (A[b_0[i,2], b_1[1]]) * w_1[1]) * w_0[i,2] + ((A[b_0[i,3], b_1[0]]) * w_1[0] + (A[b_0[i,3], b_1[1]]) * w_1[1]) * w_0[i,3]

        return res
