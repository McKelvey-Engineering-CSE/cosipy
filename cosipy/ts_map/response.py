import numpy as np

import numba
from numba import prange

import astropy.units as u

from histpy import Histogram

from .util import (
    cart_to_polar,
    get_cds_volume_rel,
    interp_weights,
    interp_weights_hp,
)

class Response:

    def __init__(self, response : Histogram):

        self.axes = response.axes

        # get voxel volumes for CDS subspace
        vol = get_cds_volume_rel(response.axes[2:])

        # add Jacobian correction -- to convert from relative to
        # absolute density (and hence diff EA), we must multiply the
        # relative density by 1/E_i.  Adding E_i to the volume here
        # does this once and for all.
        vol = np.multiply.outer(response.axes["Ei"].centers.to_value(u.keV),
                                vol)

        # Divide each entry of rsp by its CDS voxel volume to obtain
        # differential effective area.
        #
        # NB: we may not be able to afford space to do this division
        # out-of-place.  In that case, we'll have to destroy the input
        # response's data.
        rsp = response.contents.value
        vol = np.broadcast_to(vol, rsp.shape)

        # suppress infs for diff_ea entries with zero volume
        rsp[vol >  0.] /= vol[vol > 0.]
        rsp[vol == 0.]  = 0.

        self.diff_ea = rsp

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

        self.events = events

        ei_bins, ei_weights = interp_weights(self.axes['Ei'],
                                             ei_energies)

        # incorporate flux weighting into interpolation weights
        ei_weights *= ei_fluxes[:,None]

        self.ei_intpts = (ei_bins, ei_weights)

        ev_Em = events["Em"]

        # interpolate Em points onto Epsilon axis.  Epsilon values depend
        # on both Em and Ei, so we must do this once per Ei point.
        ev_eps_intpts_dim = (len(ei_energies), len(ev_Em), 2)
        ev_eps_bins    = np.empty(ev_eps_intpts_dim, dtype=np.uint64)
        ev_eps_weights = np.empty(ev_eps_intpts_dim, dtype=np.float32)

        for j, ei in enumerate(ei_energies):
            ev_eps = (ev_Em - ei)/ei
            ev_eps_bins[j], ev_eps_weights[j] = \
                interp_weights(self.axes["Epsilon"], ev_eps)

        self.eps_intpts = (ev_eps_bins, ev_eps_weights)

        # this can be precomputed independent of source dir
        ev_Phi = events["Phi"]

        self.phi_intpts = interp_weights(self.axes["Phi"], ev_Phi)


    def expected_diff_event_rate(self, source_vec, mask=None):
        """
        Compute differential rates for the events provided to
        prepare(), assuming the events have the source directions
        provided in source_colat/source_lon.  An event's differential
        rate is its differential effective area (cm^2/unit CDS volume)
        times the flux at its incident energy Ei (counts / cm^2 / s).
        Average the differential rates over Ei using the Ei values and
        flux weights provided to prepare().

        If an event mask is provided, compute the rates for only those
        events in the mask.

        If a single scalar source direction is provided, it is assumed
        to apply to all events.

        PARAMETERS
        ----------
        source_vec : ndarray
           source vector(s); either a 3-vector or a 3xN array
        mask : optional, array of bool
           which source/event indices to use (default: all)

        RETURNS
        -------
        array of Ei-averaged differential rates per event

        """

        # make sure prepare() was called
        assert self.events is not None

        if source_vec.ndim == 1: # single 3-vector
            # if a single vector is passed, replicate it per event
            n_events = len(self.events["Phi"])
            source_vec = np.broadcast_to(source_vec[:,None], (3, n_events))
        elif mask is not None:
            # mask source directions
            source_vec = source_vec[:,mask]

        src_lon, src_colat = cart_to_polar(source_vec)
        src_intpts = interp_weights_hp(self.axes["NuLambda"],
                                       src_colat,
                                       src_lon,
                                       lonlat=False)

        # convert center (PsiChi) vector to Theta/Zeta angles
        ev_Theta, ev_Zeta = self._cds_to_rel(source_vec,
                                             self.events["Phi"],
                                             self.events["cvec"])

        # compute interpolators for Theta and Zeta
        theta_intpts = interp_weights(self.axes["Theta"], ev_Theta)
        zeta_intpts  = interp_weights(self.axes["Zeta"], ev_Zeta)

        if mask is not None:
            b, w = self.eps_intpts
            eps_intpts = (b[:,mask], w[:,mask])

            # mask events on remaining axes
            b, w = self.phi_intpts
            phi_intpts = (b[mask], w[mask])
        else:
            eps_intpts = self.eps_intpts
            phi_intpts = self.phi_intpts

        # NB: this assumes the response's axes are stored in the order
        # (NuLambda, Ei, Epsilon, Phi, Theta, Zeta).  Diff EA has
        # already been scaled by Jacobian to convert from relative
        # back to absolute, so rates are correct for absolute event
        # CDS (Em, Phi, PsiChi)
        drates = self._exp_diff_event_rate_impl(self.diff_ea,
                                                (src_intpts,
                                                 phi_intpts,
                                                 theta_intpts,
                                                 zeta_intpts,
                                                ),
                                                self.ei_intpts,
                                                eps_intpts)

        return drates


    def _cds_to_rel(self, s, phi, c):
        """
        Convert absolute to relative CDS coordinates

        PARAMETERS
        ----------
        s : np.ndarray
           [3 x n] 3D source vector
        phi : np.ndarray
           [n] array of scattering angles phi (degrees)
        c : np.ndarray
           [3 x n] array of 3D center vectors

        RETURNS
        -------
        theta : np.ndarray
           [n] array of theta angles (degrees)
        zeta : np.ndarray
           [n] array of zeta angles (degrees)
        """

        def get_basis(s):
            """
            Get basis vectors for zeta plane given source direction s.

            These vectors are deliberately not normalized to unit, because
            they will have equal magnitudes and are only used in atan2,
            where the magnitudes cancel.

            s is assumed to be a [3 x n] array of vectors

            """

            x, y, z = s

            # sterographic projection -- non-singular unless z = -1, which
            # never happens for sources in northern hemisphere

            p_x = np.empty(s.shape)
            den = (z + 1.)
            den2 = den**2
            p_x[0] =  1 - (x**2 - y**2) / den2
            p_x[1] = -2 * x * y / den2
            p_x[2] = -2 * x / den

            p_y = -np.cross(s, p_x, axis=0)

            return p_x, p_y

        phi = np.deg2rad(phi).value

        # make sure we don't get an invalid cosine due to rounding
        # errors
        cos_phig = np.clip(np.vecdot(s, c, axis=0), -1, 1)

        theta = np.acos(cos_phig) - phi

        p_x, p_y = get_basis(s)

        c_az = c - cos_phig * s

        zeta = np.atan2(np.vecdot(p_y, c_az, axis=0),
                        np.vecdot(p_x, c_az, axis=0))
        zeta = np.mod(zeta, 2*np.pi) # wrap zeta to range [0..2pi)

        theta = u.Quantity(np.rad2deg(theta), unit=u.deg, copy=False)
        zeta = u.Quantity(np.rad2deg(zeta), unit=u.deg, copy=False)

        return theta, zeta


    @staticmethod
    @numba.jit(nopython=True, fastmath=True, nogil=True, parallel=True, cache=True)
    def _exp_diff_event_rate_impl(A, ev_intpts, ei_intpts, eps_intpts):
        """
        Multilinear interpolation AND summing over Ei for a vector of
        n_pts data points into a relative-coords matrix A, for which
        we've precomputed the interpolators (bins + weights) on each
        axis of A.

        This implementation assumes the following:
           * number of bins per axis of A: (4, 2, 2, 2, 2, 2)
           * Ei is on axis 1

        The interpolators for each axis are given as pairs (bins,
        weights) whose members are produced by the function
        interp_weights()/hp_interp_weights().  Each member is assumed
        to be a *NumPy array*.  All non-energy-dependent axes'
        interpolator pairs are supplied in ev_intpts, and their
        members have common vector length n_pts .  For axis Ei, the
        pair is supplied in ei_pts, and their members' length is
        n_epts.

        This function assumes that interpolators for the epsilon
        axis have been precomputed separately for all events for
        *each* value of Ei.  These values are supplied in
        eps_intpts as a bins/weights pairs, where each element is
        a 3D array whose first dimension is indexed by Ei point.
        Epsilon is assumed to be axis 2 of A.

        This function performs one multilinear interpolation into A
        for all data points of ev_intpts for *each* of the Ei points
        in ei_intpts.  The resulting interpolated values are summed to
        produce a final interpolated value for each data point.

        PARAMETERS
        ----------
        A    : array
        6-dimensional NumPy array
        npts : int
        number of data points to interpolate
        ev_intpts : tuple
        tuple of pairs (bins, weights) per dimension of A *other* than
        Ei, as returned by histpy.Axis.interp_weights()
        ei_intpts : tuple
        tuple (bins, weights) for Ei dimension of A as returend by
          histpy.Axis.interp_weights()
        eps_intpts : tuple
        tuple (bins, weights) for epsilon dimension of A; has
        one entry per choice of Ei

        RETURNS
        -------
        array of npts interpolated/Ei-averaged values

        """

        # numbers of input points and Ei points
        n_pts = len(ev_intpts[0][0])
        n_epts = len(ei_intpts[0])

        # extract bins/weights from each non-Ei/epsilon dimension
        b_0, w_0 = ev_intpts[0]
        b_3, w_3 = ev_intpts[1]
        b_4, w_4 = ev_intpts[2]
        b_5, w_5 = ev_intpts[3]

        ei_bins, ei_weights = ei_intpts
        eps_bins, eps_weights = eps_intpts
        res = np.zeros(n_pts, dtype=A.dtype)

        for i in prange(n_pts):
            for e in range(n_epts):
                b_1 = ei_bins[e]
                w_1 = ei_weights[e]
                b_2 = eps_bins[e]
                w_2 = eps_weights[e]
                res[i] += ((((((A[b_0[i,0], b_1[0], b_2[i,0], b_3[i,0], b_4[i,0], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,0], b_1[0], b_2[i,0], b_3[i,0], b_4[i,0], b_5[i,1]]) * w_5[i,1]) * w_4[i,0] + ((A[b_0[i,0], b_1[0], b_2[i,0], b_3[i,0], b_4[i,1], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,0], b_1[0], b_2[i,0], b_3[i,0], b_4[i,1], b_5[i,1]]) * w_5[i,1]) * w_4[i,1]) * w_3[i,0] + (((A[b_0[i,0], b_1[0], b_2[i,0], b_3[i,1], b_4[i,0], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,0], b_1[0], b_2[i,0], b_3[i,1], b_4[i,0], b_5[i,1]]) * w_5[i,1]) * w_4[i,0] + ((A[b_0[i,0], b_1[0], b_2[i,0], b_3[i,1], b_4[i,1], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,0], b_1[0], b_2[i,0], b_3[i,1], b_4[i,1], b_5[i,1]]) * w_5[i,1]) * w_4[i,1]) * w_3[i,1]) * w_2[i,0] + ((((A[b_0[i,0], b_1[0], b_2[i,1], b_3[i,0], b_4[i,0], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,0], b_1[0], b_2[i,1], b_3[i,0], b_4[i,0], b_5[i,1]]) * w_5[i,1]) * w_4[i,0] + ((A[b_0[i,0], b_1[0], b_2[i,1], b_3[i,0], b_4[i,1], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,0], b_1[0], b_2[i,1], b_3[i,0], b_4[i,1], b_5[i,1]]) * w_5[i,1]) * w_4[i,1]) * w_3[i,0] + (((A[b_0[i,0], b_1[0], b_2[i,1], b_3[i,1], b_4[i,0], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,0], b_1[0], b_2[i,1], b_3[i,1], b_4[i,0], b_5[i,1]]) * w_5[i,1]) * w_4[i,0] + ((A[b_0[i,0], b_1[0], b_2[i,1], b_3[i,1], b_4[i,1], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,0], b_1[0], b_2[i,1], b_3[i,1], b_4[i,1], b_5[i,1]]) * w_5[i,1]) * w_4[i,1]) * w_3[i,1]) * w_2[i,1]) * w_1[0] + (((((A[b_0[i,0], b_1[1], b_2[i,0], b_3[i,0], b_4[i,0], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,0], b_1[1], b_2[i,0], b_3[i,0], b_4[i,0], b_5[i,1]]) * w_5[i,1]) * w_4[i,0] + ((A[b_0[i,0], b_1[1], b_2[i,0], b_3[i,0], b_4[i,1], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,0], b_1[1], b_2[i,0], b_3[i,0], b_4[i,1], b_5[i,1]]) * w_5[i,1]) * w_4[i,1]) * w_3[i,0] + (((A[b_0[i,0], b_1[1], b_2[i,0], b_3[i,1], b_4[i,0], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,0], b_1[1], b_2[i,0], b_3[i,1], b_4[i,0], b_5[i,1]]) * w_5[i,1]) * w_4[i,0] + ((A[b_0[i,0], b_1[1], b_2[i,0], b_3[i,1], b_4[i,1], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,0], b_1[1], b_2[i,0], b_3[i,1], b_4[i,1], b_5[i,1]]) * w_5[i,1]) * w_4[i,1]) * w_3[i,1]) * w_2[i,0] + ((((A[b_0[i,0], b_1[1], b_2[i,1], b_3[i,0], b_4[i,0], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,0], b_1[1], b_2[i,1], b_3[i,0], b_4[i,0], b_5[i,1]]) * w_5[i,1]) * w_4[i,0] + ((A[b_0[i,0], b_1[1], b_2[i,1], b_3[i,0], b_4[i,1], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,0], b_1[1], b_2[i,1], b_3[i,0], b_4[i,1], b_5[i,1]]) * w_5[i,1]) * w_4[i,1]) * w_3[i,0] + (((A[b_0[i,0], b_1[1], b_2[i,1], b_3[i,1], b_4[i,0], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,0], b_1[1], b_2[i,1], b_3[i,1], b_4[i,0], b_5[i,1]]) * w_5[i,1]) * w_4[i,0] + ((A[b_0[i,0], b_1[1], b_2[i,1], b_3[i,1], b_4[i,1], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,0], b_1[1], b_2[i,1], b_3[i,1], b_4[i,1], b_5[i,1]]) * w_5[i,1]) * w_4[i,1]) * w_3[i,1]) * w_2[i,1]) * w_1[1]) * w_0[i,0] + ((((((A[b_0[i,1], b_1[0], b_2[i,0], b_3[i,0], b_4[i,0], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,1], b_1[0], b_2[i,0], b_3[i,0], b_4[i,0], b_5[i,1]]) * w_5[i,1]) * w_4[i,0] + ((A[b_0[i,1], b_1[0], b_2[i,0], b_3[i,0], b_4[i,1], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,1], b_1[0], b_2[i,0], b_3[i,0], b_4[i,1], b_5[i,1]]) * w_5[i,1]) * w_4[i,1]) * w_3[i,0] + (((A[b_0[i,1], b_1[0], b_2[i,0], b_3[i,1], b_4[i,0], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,1], b_1[0], b_2[i,0], b_3[i,1], b_4[i,0], b_5[i,1]]) * w_5[i,1]) * w_4[i,0] + ((A[b_0[i,1], b_1[0], b_2[i,0], b_3[i,1], b_4[i,1], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,1], b_1[0], b_2[i,0], b_3[i,1], b_4[i,1], b_5[i,1]]) * w_5[i,1]) * w_4[i,1]) * w_3[i,1]) * w_2[i,0] + ((((A[b_0[i,1], b_1[0], b_2[i,1], b_3[i,0], b_4[i,0], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,1], b_1[0], b_2[i,1], b_3[i,0], b_4[i,0], b_5[i,1]]) * w_5[i,1]) * w_4[i,0] + ((A[b_0[i,1], b_1[0], b_2[i,1], b_3[i,0], b_4[i,1], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,1], b_1[0], b_2[i,1], b_3[i,0], b_4[i,1], b_5[i,1]]) * w_5[i,1]) * w_4[i,1]) * w_3[i,0] + (((A[b_0[i,1], b_1[0], b_2[i,1], b_3[i,1], b_4[i,0], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,1], b_1[0], b_2[i,1], b_3[i,1], b_4[i,0], b_5[i,1]]) * w_5[i,1]) * w_4[i,0] + ((A[b_0[i,1], b_1[0], b_2[i,1], b_3[i,1], b_4[i,1], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,1], b_1[0], b_2[i,1], b_3[i,1], b_4[i,1], b_5[i,1]]) * w_5[i,1]) * w_4[i,1]) * w_3[i,1]) * w_2[i,1]) * w_1[0] + (((((A[b_0[i,1], b_1[1], b_2[i,0], b_3[i,0], b_4[i,0], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,1], b_1[1], b_2[i,0], b_3[i,0], b_4[i,0], b_5[i,1]]) * w_5[i,1]) * w_4[i,0] + ((A[b_0[i,1], b_1[1], b_2[i,0], b_3[i,0], b_4[i,1], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,1], b_1[1], b_2[i,0], b_3[i,0], b_4[i,1], b_5[i,1]]) * w_5[i,1]) * w_4[i,1]) * w_3[i,0] + (((A[b_0[i,1], b_1[1], b_2[i,0], b_3[i,1], b_4[i,0], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,1], b_1[1], b_2[i,0], b_3[i,1], b_4[i,0], b_5[i,1]]) * w_5[i,1]) * w_4[i,0] + ((A[b_0[i,1], b_1[1], b_2[i,0], b_3[i,1], b_4[i,1], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,1], b_1[1], b_2[i,0], b_3[i,1], b_4[i,1], b_5[i,1]]) * w_5[i,1]) * w_4[i,1]) * w_3[i,1]) * w_2[i,0] + ((((A[b_0[i,1], b_1[1], b_2[i,1], b_3[i,0], b_4[i,0], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,1], b_1[1], b_2[i,1], b_3[i,0], b_4[i,0], b_5[i,1]]) * w_5[i,1]) * w_4[i,0] + ((A[b_0[i,1], b_1[1], b_2[i,1], b_3[i,0], b_4[i,1], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,1], b_1[1], b_2[i,1], b_3[i,0], b_4[i,1], b_5[i,1]]) * w_5[i,1]) * w_4[i,1]) * w_3[i,0] + (((A[b_0[i,1], b_1[1], b_2[i,1], b_3[i,1], b_4[i,0], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,1], b_1[1], b_2[i,1], b_3[i,1], b_4[i,0], b_5[i,1]]) * w_5[i,1]) * w_4[i,0] + ((A[b_0[i,1], b_1[1], b_2[i,1], b_3[i,1], b_4[i,1], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,1], b_1[1], b_2[i,1], b_3[i,1], b_4[i,1], b_5[i,1]]) * w_5[i,1]) * w_4[i,1]) * w_3[i,1]) * w_2[i,1]) * w_1[1]) * w_0[i,1] + ((((((A[b_0[i,2], b_1[0], b_2[i,0], b_3[i,0], b_4[i,0], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,2], b_1[0], b_2[i,0], b_3[i,0], b_4[i,0], b_5[i,1]]) * w_5[i,1]) * w_4[i,0] + ((A[b_0[i,2], b_1[0], b_2[i,0], b_3[i,0], b_4[i,1], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,2], b_1[0], b_2[i,0], b_3[i,0], b_4[i,1], b_5[i,1]]) * w_5[i,1]) * w_4[i,1]) * w_3[i,0] + (((A[b_0[i,2], b_1[0], b_2[i,0], b_3[i,1], b_4[i,0], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,2], b_1[0], b_2[i,0], b_3[i,1], b_4[i,0], b_5[i,1]]) * w_5[i,1]) * w_4[i,0] + ((A[b_0[i,2], b_1[0], b_2[i,0], b_3[i,1], b_4[i,1], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,2], b_1[0], b_2[i,0], b_3[i,1], b_4[i,1], b_5[i,1]]) * w_5[i,1]) * w_4[i,1]) * w_3[i,1]) * w_2[i,0] + ((((A[b_0[i,2], b_1[0], b_2[i,1], b_3[i,0], b_4[i,0], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,2], b_1[0], b_2[i,1], b_3[i,0], b_4[i,0], b_5[i,1]]) * w_5[i,1]) * w_4[i,0] + ((A[b_0[i,2], b_1[0], b_2[i,1], b_3[i,0], b_4[i,1], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,2], b_1[0], b_2[i,1], b_3[i,0], b_4[i,1], b_5[i,1]]) * w_5[i,1]) * w_4[i,1]) * w_3[i,0] + (((A[b_0[i,2], b_1[0], b_2[i,1], b_3[i,1], b_4[i,0], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,2], b_1[0], b_2[i,1], b_3[i,1], b_4[i,0], b_5[i,1]]) * w_5[i,1]) * w_4[i,0] + ((A[b_0[i,2], b_1[0], b_2[i,1], b_3[i,1], b_4[i,1], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,2], b_1[0], b_2[i,1], b_3[i,1], b_4[i,1], b_5[i,1]]) * w_5[i,1]) * w_4[i,1]) * w_3[i,1]) * w_2[i,1]) * w_1[0] + (((((A[b_0[i,2], b_1[1], b_2[i,0], b_3[i,0], b_4[i,0], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,2], b_1[1], b_2[i,0], b_3[i,0], b_4[i,0], b_5[i,1]]) * w_5[i,1]) * w_4[i,0] + ((A[b_0[i,2], b_1[1], b_2[i,0], b_3[i,0], b_4[i,1], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,2], b_1[1], b_2[i,0], b_3[i,0], b_4[i,1], b_5[i,1]]) * w_5[i,1]) * w_4[i,1]) * w_3[i,0] + (((A[b_0[i,2], b_1[1], b_2[i,0], b_3[i,1], b_4[i,0], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,2], b_1[1], b_2[i,0], b_3[i,1], b_4[i,0], b_5[i,1]]) * w_5[i,1]) * w_4[i,0] + ((A[b_0[i,2], b_1[1], b_2[i,0], b_3[i,1], b_4[i,1], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,2], b_1[1], b_2[i,0], b_3[i,1], b_4[i,1], b_5[i,1]]) * w_5[i,1]) * w_4[i,1]) * w_3[i,1]) * w_2[i,0] + ((((A[b_0[i,2], b_1[1], b_2[i,1], b_3[i,0], b_4[i,0], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,2], b_1[1], b_2[i,1], b_3[i,0], b_4[i,0], b_5[i,1]]) * w_5[i,1]) * w_4[i,0] + ((A[b_0[i,2], b_1[1], b_2[i,1], b_3[i,0], b_4[i,1], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,2], b_1[1], b_2[i,1], b_3[i,0], b_4[i,1], b_5[i,1]]) * w_5[i,1]) * w_4[i,1]) * w_3[i,0] + (((A[b_0[i,2], b_1[1], b_2[i,1], b_3[i,1], b_4[i,0], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,2], b_1[1], b_2[i,1], b_3[i,1], b_4[i,0], b_5[i,1]]) * w_5[i,1]) * w_4[i,0] + ((A[b_0[i,2], b_1[1], b_2[i,1], b_3[i,1], b_4[i,1], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,2], b_1[1], b_2[i,1], b_3[i,1], b_4[i,1], b_5[i,1]]) * w_5[i,1]) * w_4[i,1]) * w_3[i,1]) * w_2[i,1]) * w_1[1]) * w_0[i,2] + ((((((A[b_0[i,3], b_1[0], b_2[i,0], b_3[i,0], b_4[i,0], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,3], b_1[0], b_2[i,0], b_3[i,0], b_4[i,0], b_5[i,1]]) * w_5[i,1]) * w_4[i,0] + ((A[b_0[i,3], b_1[0], b_2[i,0], b_3[i,0], b_4[i,1], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,3], b_1[0], b_2[i,0], b_3[i,0], b_4[i,1], b_5[i,1]]) * w_5[i,1]) * w_4[i,1]) * w_3[i,0] + (((A[b_0[i,3], b_1[0], b_2[i,0], b_3[i,1], b_4[i,0], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,3], b_1[0], b_2[i,0], b_3[i,1], b_4[i,0], b_5[i,1]]) * w_5[i,1]) * w_4[i,0] + ((A[b_0[i,3], b_1[0], b_2[i,0], b_3[i,1], b_4[i,1], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,3], b_1[0], b_2[i,0], b_3[i,1], b_4[i,1], b_5[i,1]]) * w_5[i,1]) * w_4[i,1]) * w_3[i,1]) * w_2[i,0] + ((((A[b_0[i,3], b_1[0], b_2[i,1], b_3[i,0], b_4[i,0], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,3], b_1[0], b_2[i,1], b_3[i,0], b_4[i,0], b_5[i,1]]) * w_5[i,1]) * w_4[i,0] + ((A[b_0[i,3], b_1[0], b_2[i,1], b_3[i,0], b_4[i,1], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,3], b_1[0], b_2[i,1], b_3[i,0], b_4[i,1], b_5[i,1]]) * w_5[i,1]) * w_4[i,1]) * w_3[i,0] + (((A[b_0[i,3], b_1[0], b_2[i,1], b_3[i,1], b_4[i,0], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,3], b_1[0], b_2[i,1], b_3[i,1], b_4[i,0], b_5[i,1]]) * w_5[i,1]) * w_4[i,0] + ((A[b_0[i,3], b_1[0], b_2[i,1], b_3[i,1], b_4[i,1], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,3], b_1[0], b_2[i,1], b_3[i,1], b_4[i,1], b_5[i,1]]) * w_5[i,1]) * w_4[i,1]) * w_3[i,1]) * w_2[i,1]) * w_1[0] + (((((A[b_0[i,3], b_1[1], b_2[i,0], b_3[i,0], b_4[i,0], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,3], b_1[1], b_2[i,0], b_3[i,0], b_4[i,0], b_5[i,1]]) * w_5[i,1]) * w_4[i,0] + ((A[b_0[i,3], b_1[1], b_2[i,0], b_3[i,0], b_4[i,1], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,3], b_1[1], b_2[i,0], b_3[i,0], b_4[i,1], b_5[i,1]]) * w_5[i,1]) * w_4[i,1]) * w_3[i,0] + (((A[b_0[i,3], b_1[1], b_2[i,0], b_3[i,1], b_4[i,0], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,3], b_1[1], b_2[i,0], b_3[i,1], b_4[i,0], b_5[i,1]]) * w_5[i,1]) * w_4[i,0] + ((A[b_0[i,3], b_1[1], b_2[i,0], b_3[i,1], b_4[i,1], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,3], b_1[1], b_2[i,0], b_3[i,1], b_4[i,1], b_5[i,1]]) * w_5[i,1]) * w_4[i,1]) * w_3[i,1]) * w_2[i,0] + ((((A[b_0[i,3], b_1[1], b_2[i,1], b_3[i,0], b_4[i,0], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,3], b_1[1], b_2[i,1], b_3[i,0], b_4[i,0], b_5[i,1]]) * w_5[i,1]) * w_4[i,0] + ((A[b_0[i,3], b_1[1], b_2[i,1], b_3[i,0], b_4[i,1], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,3], b_1[1], b_2[i,1], b_3[i,0], b_4[i,1], b_5[i,1]]) * w_5[i,1]) * w_4[i,1]) * w_3[i,0] + (((A[b_0[i,3], b_1[1], b_2[i,1], b_3[i,1], b_4[i,0], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,3], b_1[1], b_2[i,1], b_3[i,1], b_4[i,0], b_5[i,1]]) * w_5[i,1]) * w_4[i,0] + ((A[b_0[i,3], b_1[1], b_2[i,1], b_3[i,1], b_4[i,1], b_5[i,0]]) * w_5[i,0] + (A[b_0[i,3], b_1[1], b_2[i,1], b_3[i,1], b_4[i,1], b_5[i,1]]) * w_5[i,1]) * w_4[i,1]) * w_3[i,1]) * w_2[i,1]) * w_1[1]) * w_0[i,3]

        return res
