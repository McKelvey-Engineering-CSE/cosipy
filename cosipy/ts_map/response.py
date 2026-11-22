import numpy as np

import numba
from numba import prange

import astropy.units as u

from histpy import Histogram

from .util import (
    get_cds_volume,
    interp_weights,
    interp_weights_hp,
)

class Response:

    def __init__(self, response : Histogram):

        self.axes = response.axes

        # get voxel volumes for CDS subspace
        vol = get_cds_volume(response.axes[2:])

        # Divide each entry of rsp by its CDS voxel volume to obtain
        # differential effective area.
        #
        # NB: we may not be able to afford space to do this division
        # out-of-place.  In that case, we'll have to destroy the input
        # response's data.
        rsp = response.contents.value
        self.diff_ea = rsp / np.broadcast_to(vol, rsp.shape)

        self.events = None

    @property
    def dtype(self):
        return self.diff_ea.dtype

    def prepare(self, ei_energies, ei_fluxes, events):
        """
        Prepare to compute expected differential event rates for a set
        of events, with the expectation computed over a defined set of
        energies and associated flux weights.  The per-event source
        directions are supplied later.

        PARAMETERS
        ----------
        ei_energies : Quantity array
          energies to use for expectation calculation
        ei_fluxes : Quantity array
          flux weights for each energy in expectation
        events : dict
           Per-event CDS parameters (Em, Phi, PsiChi).
           PsiChi stores lon and lat (degrees)

        """

        ei_bins, ei_weights = interp_weights(self.axes['Ei'],
                                             ei_energies)

        # incorporate flux weighting in interpolation weights
        ei_weights *= ei_fluxes[:,None]

        self.ei_intpts = (ei_bins, ei_weights)

        self.events = events

        # these can be precomputed independent of source dir
        ev_Em  = events["Em"]
        ev_Phi = events["Phi"]

        self.em_intpts  = interp_weights(self.axes["Em"], ev_Em)
        self.phi_intpts = interp_weights(self.axes["Phi"], ev_Phi)


    def expected_diff_event_rate(self, source_colat, source_lon, mask=None):
        """
        Compute differential rates for the events provided to
        prepare(), assuming the events have the source directions
        provided in source_colat/source_lon.  An event's differential
        rate is its differential effective area (cm^2/sr) times the
        flux at its incident energy Ei (counts / cm^2 / s).  Average
        the differential rates over Ei using the Ei values and flux
        weights provided to prepare().

        If an event mask is provided, compute the rates for only those
        events in the mask.

        If a single scalar source direction is provided, it is assumed
        to apply to all events.

        PARAMETERS
        ----------
        source_colat : scalar or ndarray
           source co-latitude angles (radians)
        source_lon : scalar ndarray
           source longitude angles (radians)
        mask : optional, array of bool
           which source/event indices to use (default: all)

        RETURNS
        -------
        array of Ei-averaged differential rates per event

        """

        # make sure prepare() was called
        assert self.events is not None

        if np.isscalar(source_colat):
            # if a single colat/lon is passed, replicate it per event
            n_events = len(self.events["Phi"])
            source_colat = np.full(n_events, source_colat)
            source_lon   = np.full(n_events, source_lon)
        elif mask is not None:
            # mask source directions
            source_colat = source_colat[mask]
            source_lon = source_lon[mask]

        src_intpts = interp_weights_hp(self.axes["NuLambda"],
                                       source_colat,
                                       source_lon,
                                       lonlat=False)

        psichi_lon, psichi_lat = self.events["PsiChi"]

        if mask is not None:
            # mask psichi directions
            psichi_lon = psichi_lon[mask]
            psichi_lat = psichi_lat[mask]

        # compute interpolators for any CDS axes that were not handled
        # by prepare() (We defer PsiChi only because in the future,
        # we'll have to do a source-dependent transform of Psi/Chi to
        # Theta/Zeta, so cannot precompute it.)
        psichi_intpts = interp_weights_hp(self.axes["PsiChi"],
                                          psichi_lon,
                                          psichi_lat,
                                          lonlat=True)

        if mask is not None:
            # mask events on remaining axes
            b, w = self.em_intpts
            em_intpts = (b[mask], w[mask])

            b, w = self.phi_intpts
            phi_intpts = (b[mask], w[mask])
        else:
            em_intpts = self.em_intpts
            phi_intpts = self.phi_intpts

        # NB: this assumes the response's axes are stored in the
        # order (NuLambda, Ei, Em, Phi, PsiChi)
        drates = self._exp_diff_event_rate_impl(self.diff_ea,
                                                (src_intpts,
                                                 em_intpts,
                                                 phi_intpts,
                                                 psichi_intpts),
                                                self.ei_intpts)

        return u.Quantity(drates, unit = u.Hz, copy=False)


    @staticmethod
    @numba.jit(nopython=True, fastmath=True, nogil=True, parallel=True, cache=True)
    def _exp_diff_event_rate_impl(A, ev_intpts, ei_intpts):
        """
        Multilinear interpolation AND summing over Ei for a vector of
        n_pts data points into a matrix A, for which we've precomputed
        the interpolators (bins + weights) on each axis of A.

        This implementation assumes the following:
           * number of bins per axis of A: (4, 2, 2, 2, 4)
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
        in ei_intpts.  The resulting interpolated values are summed
        to produce a final interpolated value for each data point.

        PARAMETERS
        ----------
        A    : array
        5-dimensional NumPy array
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
        b_2, w_2 = ev_intpts[1]
        b_3, w_3 = ev_intpts[2]
        b_4, w_4 = ev_intpts[3]

        ei_bins, ei_weights = ei_intpts
        res = np.zeros(n_pts, dtype=A.dtype)

        for i in prange(n_pts):
            for e in range(n_epts):
                b_1 = ei_bins[e]
                w_1 = ei_weights[e]
                res[i] += (((((A[b_0[i,0], b_1[0], b_2[i,0], b_3[i,0], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,0], b_1[0], b_2[i,0], b_3[i,0], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,0], b_1[0], b_2[i,0], b_3[i,0], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,0], b_1[0], b_2[i,0], b_3[i,0], b_4[i,3]]) * w_4[i,3]) * w_3[i,0] + ((A[b_0[i,0], b_1[0], b_2[i,0], b_3[i,1], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,0], b_1[0], b_2[i,0], b_3[i,1], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,0], b_1[0], b_2[i,0], b_3[i,1], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,0], b_1[0], b_2[i,0], b_3[i,1], b_4[i,3]]) * w_4[i,3]) * w_3[i,1]) * w_2[i,0] + (((A[b_0[i,0], b_1[0], b_2[i,1], b_3[i,0], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,0], b_1[0], b_2[i,1], b_3[i,0], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,0], b_1[0], b_2[i,1], b_3[i,0], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,0], b_1[0], b_2[i,1], b_3[i,0], b_4[i,3]]) * w_4[i,3]) * w_3[i,0] + ((A[b_0[i,0], b_1[0], b_2[i,1], b_3[i,1], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,0], b_1[0], b_2[i,1], b_3[i,1], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,0], b_1[0], b_2[i,1], b_3[i,1], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,0], b_1[0], b_2[i,1], b_3[i,1], b_4[i,3]]) * w_4[i,3]) * w_3[i,1]) * w_2[i,1]) * w_1[0] + ((((A[b_0[i,0], b_1[1], b_2[i,0], b_3[i,0], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,0], b_1[1], b_2[i,0], b_3[i,0], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,0], b_1[1], b_2[i,0], b_3[i,0], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,0], b_1[1], b_2[i,0], b_3[i,0], b_4[i,3]]) * w_4[i,3]) * w_3[i,0] + ((A[b_0[i,0], b_1[1], b_2[i,0], b_3[i,1], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,0], b_1[1], b_2[i,0], b_3[i,1], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,0], b_1[1], b_2[i,0], b_3[i,1], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,0], b_1[1], b_2[i,0], b_3[i,1], b_4[i,3]]) * w_4[i,3]) * w_3[i,1]) * w_2[i,0] + (((A[b_0[i,0], b_1[1], b_2[i,1], b_3[i,0], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,0], b_1[1], b_2[i,1], b_3[i,0], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,0], b_1[1], b_2[i,1], b_3[i,0], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,0], b_1[1], b_2[i,1], b_3[i,0], b_4[i,3]]) * w_4[i,3]) * w_3[i,0] + ((A[b_0[i,0], b_1[1], b_2[i,1], b_3[i,1], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,0], b_1[1], b_2[i,1], b_3[i,1], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,0], b_1[1], b_2[i,1], b_3[i,1], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,0], b_1[1], b_2[i,1], b_3[i,1], b_4[i,3]]) * w_4[i,3]) * w_3[i,1]) * w_2[i,1]) * w_1[1]) * w_0[i,0] + (((((A[b_0[i,1], b_1[0], b_2[i,0], b_3[i,0], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,1], b_1[0], b_2[i,0], b_3[i,0], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,1], b_1[0], b_2[i,0], b_3[i,0], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,1], b_1[0], b_2[i,0], b_3[i,0], b_4[i,3]]) * w_4[i,3]) * w_3[i,0] + ((A[b_0[i,1], b_1[0], b_2[i,0], b_3[i,1], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,1], b_1[0], b_2[i,0], b_3[i,1], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,1], b_1[0], b_2[i,0], b_3[i,1], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,1], b_1[0], b_2[i,0], b_3[i,1], b_4[i,3]]) * w_4[i,3]) * w_3[i,1]) * w_2[i,0] + (((A[b_0[i,1], b_1[0], b_2[i,1], b_3[i,0], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,1], b_1[0], b_2[i,1], b_3[i,0], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,1], b_1[0], b_2[i,1], b_3[i,0], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,1], b_1[0], b_2[i,1], b_3[i,0], b_4[i,3]]) * w_4[i,3]) * w_3[i,0] + ((A[b_0[i,1], b_1[0], b_2[i,1], b_3[i,1], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,1], b_1[0], b_2[i,1], b_3[i,1], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,1], b_1[0], b_2[i,1], b_3[i,1], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,1], b_1[0], b_2[i,1], b_3[i,1], b_4[i,3]]) * w_4[i,3]) * w_3[i,1]) * w_2[i,1]) * w_1[0] + ((((A[b_0[i,1], b_1[1], b_2[i,0], b_3[i,0], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,1], b_1[1], b_2[i,0], b_3[i,0], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,1], b_1[1], b_2[i,0], b_3[i,0], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,1], b_1[1], b_2[i,0], b_3[i,0], b_4[i,3]]) * w_4[i,3]) * w_3[i,0] + ((A[b_0[i,1], b_1[1], b_2[i,0], b_3[i,1], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,1], b_1[1], b_2[i,0], b_3[i,1], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,1], b_1[1], b_2[i,0], b_3[i,1], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,1], b_1[1], b_2[i,0], b_3[i,1], b_4[i,3]]) * w_4[i,3]) * w_3[i,1]) * w_2[i,0] + (((A[b_0[i,1], b_1[1], b_2[i,1], b_3[i,0], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,1], b_1[1], b_2[i,1], b_3[i,0], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,1], b_1[1], b_2[i,1], b_3[i,0], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,1], b_1[1], b_2[i,1], b_3[i,0], b_4[i,3]]) * w_4[i,3]) * w_3[i,0] + ((A[b_0[i,1], b_1[1], b_2[i,1], b_3[i,1], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,1], b_1[1], b_2[i,1], b_3[i,1], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,1], b_1[1], b_2[i,1], b_3[i,1], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,1], b_1[1], b_2[i,1], b_3[i,1], b_4[i,3]]) * w_4[i,3]) * w_3[i,1]) * w_2[i,1]) * w_1[1]) * w_0[i,1] + (((((A[b_0[i,2], b_1[0], b_2[i,0], b_3[i,0], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,2], b_1[0], b_2[i,0], b_3[i,0], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,2], b_1[0], b_2[i,0], b_3[i,0], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,2], b_1[0], b_2[i,0], b_3[i,0], b_4[i,3]]) * w_4[i,3]) * w_3[i,0] + ((A[b_0[i,2], b_1[0], b_2[i,0], b_3[i,1], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,2], b_1[0], b_2[i,0], b_3[i,1], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,2], b_1[0], b_2[i,0], b_3[i,1], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,2], b_1[0], b_2[i,0], b_3[i,1], b_4[i,3]]) * w_4[i,3]) * w_3[i,1]) * w_2[i,0] + (((A[b_0[i,2], b_1[0], b_2[i,1], b_3[i,0], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,2], b_1[0], b_2[i,1], b_3[i,0], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,2], b_1[0], b_2[i,1], b_3[i,0], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,2], b_1[0], b_2[i,1], b_3[i,0], b_4[i,3]]) * w_4[i,3]) * w_3[i,0] + ((A[b_0[i,2], b_1[0], b_2[i,1], b_3[i,1], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,2], b_1[0], b_2[i,1], b_3[i,1], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,2], b_1[0], b_2[i,1], b_3[i,1], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,2], b_1[0], b_2[i,1], b_3[i,1], b_4[i,3]]) * w_4[i,3]) * w_3[i,1]) * w_2[i,1]) * w_1[0] + ((((A[b_0[i,2], b_1[1], b_2[i,0], b_3[i,0], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,2], b_1[1], b_2[i,0], b_3[i,0], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,2], b_1[1], b_2[i,0], b_3[i,0], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,2], b_1[1], b_2[i,0], b_3[i,0], b_4[i,3]]) * w_4[i,3]) * w_3[i,0] + ((A[b_0[i,2], b_1[1], b_2[i,0], b_3[i,1], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,2], b_1[1], b_2[i,0], b_3[i,1], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,2], b_1[1], b_2[i,0], b_3[i,1], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,2], b_1[1], b_2[i,0], b_3[i,1], b_4[i,3]]) * w_4[i,3]) * w_3[i,1]) * w_2[i,0] + (((A[b_0[i,2], b_1[1], b_2[i,1], b_3[i,0], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,2], b_1[1], b_2[i,1], b_3[i,0], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,2], b_1[1], b_2[i,1], b_3[i,0], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,2], b_1[1], b_2[i,1], b_3[i,0], b_4[i,3]]) * w_4[i,3]) * w_3[i,0] + ((A[b_0[i,2], b_1[1], b_2[i,1], b_3[i,1], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,2], b_1[1], b_2[i,1], b_3[i,1], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,2], b_1[1], b_2[i,1], b_3[i,1], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,2], b_1[1], b_2[i,1], b_3[i,1], b_4[i,3]]) * w_4[i,3]) * w_3[i,1]) * w_2[i,1]) * w_1[1]) * w_0[i,2] + (((((A[b_0[i,3], b_1[0], b_2[i,0], b_3[i,0], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,3], b_1[0], b_2[i,0], b_3[i,0], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,3], b_1[0], b_2[i,0], b_3[i,0], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,3], b_1[0], b_2[i,0], b_3[i,0], b_4[i,3]]) * w_4[i,3]) * w_3[i,0] + ((A[b_0[i,3], b_1[0], b_2[i,0], b_3[i,1], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,3], b_1[0], b_2[i,0], b_3[i,1], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,3], b_1[0], b_2[i,0], b_3[i,1], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,3], b_1[0], b_2[i,0], b_3[i,1], b_4[i,3]]) * w_4[i,3]) * w_3[i,1]) * w_2[i,0] + (((A[b_0[i,3], b_1[0], b_2[i,1], b_3[i,0], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,3], b_1[0], b_2[i,1], b_3[i,0], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,3], b_1[0], b_2[i,1], b_3[i,0], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,3], b_1[0], b_2[i,1], b_3[i,0], b_4[i,3]]) * w_4[i,3]) * w_3[i,0] + ((A[b_0[i,3], b_1[0], b_2[i,1], b_3[i,1], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,3], b_1[0], b_2[i,1], b_3[i,1], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,3], b_1[0], b_2[i,1], b_3[i,1], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,3], b_1[0], b_2[i,1], b_3[i,1], b_4[i,3]]) * w_4[i,3]) * w_3[i,1]) * w_2[i,1]) * w_1[0] + ((((A[b_0[i,3], b_1[1], b_2[i,0], b_3[i,0], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,3], b_1[1], b_2[i,0], b_3[i,0], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,3], b_1[1], b_2[i,0], b_3[i,0], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,3], b_1[1], b_2[i,0], b_3[i,0], b_4[i,3]]) * w_4[i,3]) * w_3[i,0] + ((A[b_0[i,3], b_1[1], b_2[i,0], b_3[i,1], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,3], b_1[1], b_2[i,0], b_3[i,1], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,3], b_1[1], b_2[i,0], b_3[i,1], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,3], b_1[1], b_2[i,0], b_3[i,1], b_4[i,3]]) * w_4[i,3]) * w_3[i,1]) * w_2[i,0] + (((A[b_0[i,3], b_1[1], b_2[i,1], b_3[i,0], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,3], b_1[1], b_2[i,1], b_3[i,0], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,3], b_1[1], b_2[i,1], b_3[i,0], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,3], b_1[1], b_2[i,1], b_3[i,0], b_4[i,3]]) * w_4[i,3]) * w_3[i,0] + ((A[b_0[i,3], b_1[1], b_2[i,1], b_3[i,1], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,3], b_1[1], b_2[i,1], b_3[i,1], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,3], b_1[1], b_2[i,1], b_3[i,1], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,3], b_1[1], b_2[i,1], b_3[i,1], b_4[i,3]]) * w_4[i,3]) * w_3[i,1]) * w_2[i,1]) * w_1[1]) * w_0[i,3]

        return res
