from pathlib import Path
from typing import NamedTuple
from enum import Enum

import numpy as np
import numba
from numba import prange

import matplotlib.pyplot as plt

import healpy as hp
from mhealpy import HealpixBase

from astropy.time import Time
import astropy.units as u
from astropy.coordinates import SkyCoord

from scoords import SpacecraftFrame

from histpy import HealpixAxis

from cosipy import SpacecraftHistory

from .fast_norm_fit import FastNormFit as fnf

import logging
logger = logging.getLogger(__name__)

class Ei_Data(NamedTuple):
    energies       : np.ndarray
    fluxes         : np.ndarray
    ei_int_pts     : tuple
    ev_eps_int_pts : tuple

class FastTSMap():

    class Frame(Enum):
        LOCAL = 1
        GALACTIC = 2

    def __init__(self, response, eff_area, orientation = None):

        """
        Initialize the instance of a TS map fit.

        Parameters
        ----------
        response : FullDetectorResponse or GalacticResponse
            Detector response
        orientation : cosipy.SpacecraftHistory, optional
            Orientation history of spacecraft. If provided,
            events are assumed to be local CDS-frame; if
            not, they are assumed to be galactic-frame.

        Note: the floating-point precision used for mapping is
        determined by the precision of the response.  Use single
        precision if desired for faster performance.

        """

        if orientation is None:
            self._cds_frame = FastTSMap.Frame.GALACTIC
        else:
            self._cds_frame = FastTSMap.Frame.LOCAL
            orientation.cache_earth_occ = True

        self._orientation = orientation

        labels = response.axes.labels

        # Mapping only works with CDS's consisting of Em/Phi/PsiChi
        # (in any order). The response must map from NuLambda / Ei to
        # the CDS.

        if not all(labels[:2] == ("NuLambda", "Ei")):
            raise ValueError("Response axes must begin with (NuLambda, Ei)")

        # Extract order of response's CDS dimensions.

        self.cds_order = tuple(labels[2:])
        if not all(ax in ("Epsilon", "Phi", "Theta", "Zeta") for ax in self.cds_order):
            raise ValueError("Response CDS axes must be (Epsilon, Phi, Theta, Zeta)")

        self.abs_cds_order = ("Em", "Phi", "PsiChi")

        # Load response and its effective area into memory.

        self._rsp_axes, self._rsp_diff_eff_area = \
            self._load_response(response)

        self._ea_axes, self._eff_area = \
            self._load_eff_area(eff_area)

        self._fnf = fnf(max_iter=1000)

    @staticmethod
    def _get_hypothesis_coords(nside, pixels = None,
                               scheme = "nested",
                               coordsys = "galactic"):
        """
        Get directions corresponding to pixels of a HEALPix map of a
        given resolution and scheme.

        Parameters
        ----------
        nside : int
            Nside of HEALPix map
        pixels : array-like of int, optional
            Array of pixels to convert to directions; if not
            specified, directions will be generated for every pixel in
            map
        scheme : str, optional
            Scheme of HEALPix map ("ring" or "nested"; default: nested)
        coordsys : str, optional
            Coordinate system of HEALPix map (default: galactic)

        Returns
        -------
        hypothesis_coords : np.ndarray of (# pixels x 3)
            Cartesian 3-vectors for each pixel's direction

        """

        if pixels is None:
            npix = hp.nside2npix(nside)
            pixels = np.arange(npix, dtype=int)

        hpbase = HealpixBase(nside = nside, scheme = scheme,
                             coordsys = coordsys)

        return np.column_stack(hpbase.pix2vec(pixels))

    @staticmethod
    def _cart_to_polar(v):
        """
        Convert Cartesian 3D unit direction vectors to polar coordinates.

        Parameters
        ----------
        v : np.ndarray(float) [3 x N]
          array of N 3D unit vectors

        Returns
        -------
        lon, colat : np.ndarray(float) [N]
          longitude and co-latitude corresponding to v in radians

        """

        lon   = np.arctan2(v[1], v[0])
        colat = np.arccos(v[2])
        return lon, colat

    def _fit_one_direction(self, source, events, orientation,
                           bkg_drates, ev_cds_intpts_pre,
                           ei_data_for_eff_area,
                           ei_data_for_diff_eff_area):
        """
        Perform a TS fit of data for a single source direction

        Parameters
        ----------
        source : np.ndarray
            source direction as Cartesian 3-vector
        events : dict
            measurement values for each event
        orientation : SpacecraftHistory
            orientation history during transient
        bkg_drates : array
            background differential rates for each event
        ei_sum_pts: pair
            energy and flux values for integrating over Ei

        Returns
        -------
        result of TS fitting:
          [ts value, norm, norm_err, failed]

        """

        if self._cds_frame == FastTSMap.Frame.LOCAL:

            # determine whether source is visible in each
            # orientation time bin.
            src_g = SkyCoord(CartesianRepresentation(*source),
                             frame="galactic")
            src_isvis = (orientation.get_source_visibility(src_g) == 1.)

            # determine whether each event is visible
            event_isvis = src_isvis[self._event_time_bins]

            # if not all events are visible...
            if not np.all(event_isvis):
                if np.any(event_isvis):
                    # trim events to just visible subset; invisible
                    # events contribute 0 to LL
                    events = { key : events[key][event_isvis] for key in events }
                    event_attitudes = self._event_attitudes[event_isvis]
                    bkg_drates = bkg_drates[event_isvis]
                else:
                    # no visible events -> return 0 LL
                    return (0., 0., 0., False)
            else:
                event_attitudes = self._event_attitudes

            # compute local-frame source directions for each
            # orientation time bin
            ns_src_cart = np.dot(self._ns_attitudes[src_isvis], source).T
            ns_src_lon, ns_src_colat = self._cart_to_polar(ns_src_cart)
            ns_src_intpts = self._interp_weights_hp(self._rsp_axes["NuLambda"],
                                                    ns_src_colat,
                                                    ns_src_lon,
                                                    lonlat=False)

            # compute spectrum-averaged effective area for each time
            # step and average them using weights for each visible
            # time bin of attitude history
            n_s = np.sum(self._event_rate(ns_src_intpts, ei_data_for_eff_area) *
                         self._ns_weights[src_isvis])

            # compute local-frame source directions for each event
            ev_src = np.dot(event_attitudes, source).T
            ev_src_lon, event_src_colat = self._cart_to_polar(ev_src)
            ev_src_intpts = self._interp_weights_hp(self._rsp_axes["NuLambda"],
                                                       ev_src_colat,
                                                       ev_src_lon,
                                                       lonlat=False)

        else: # galactic frame

            # make source a vector of shape (3,1)
            source = source[:,None]

            # convert source dir to lon/colat; results are
            # still unit-length arrays to match local case
            src_lon, src_colat = self._cart_to_polar(source)

            # get interpolators for source direction
            src_intpts = self._interp_weights_hp(self._rsp_axes["NuLambda"],
                                                 src_colat,
                                                 src_lon,
                                                 lonlat=False)

            # filter out any directions not within our partial HEALPix
            # grid
            src_bins, src_weights = src_intpts
            if np.max(src_bins) >= self._rsp_axes["NuLambda"].nbins:
                return (0., 0., 0., False)

            # estimate overall event rate; convert from singleton 1D
            # array to scalar
            n_s = self._event_rate(src_intpts, ei_data_for_eff_area)[0]

            # Replicate fixed source and its interpolators for every
            # event to conform to the output of the other
            # (local-frame) branch, which we eventually expect to be
            # the norm.
            nevents = len(events["Phi"])
            ev_src = np.broadcast_to(source, (3, nevents))
            ev_src_intpts = (
                np.broadcast_to(src_bins,    (nevents, 4)),
                np.broadcast_to(src_weights, (nevents, 4))
            )

        # convert center (PsiChi) vector to theta/zeta angles
        ev_theta, ev_zeta = self._cds_to_rel(ev_src, events["Phi"], events["cvec"])

        # compute interpolators for each remaining CDS axis
        ev_cds_intpts = ev_cds_intpts_pre + (
            self._interp_weights(self._rsp_axes["Theta"],
                                 ev_theta),
            self._interp_weights(self._rsp_axes["Zeta"],
                                 ev_zeta),
        )

        src_drates = self._diff_event_rate(ev_src_intpts,
                                           ev_cds_intpts,
                                           ei_data_for_diff_eff_area)

        return self._fnf.solve(bkg_drates, src_drates, n_s)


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

        cos_phig = np.vecdot(s, c, axis=0)

        theta = np.acos(cos_phig) - phi

        p_x, p_y = get_basis(s)

        c_az = c - cos_phig * s

        zeta = np.atan2(np.vecdot(p_y, c_az, axis=0),
                        np.vecdot(p_x, c_az, axis=0))

        theta = u.Quantity(np.rad2deg(theta), unit=u.deg, copy=False)
        zeta = u.Quantity(np.rad2deg(zeta), unit=u.deg, copy=False)

        return theta, zeta


    def _event_rate(self,
                    ev_src_intpts,
                    ei_data_for_eff_area):
        """
        Compute rate of observed events for an array of source directions.
        Event rate is effective area (cm^2) times incident flux
        (events / cm^2 / s).  Average the rate for each source direction
        over the energy/flux values given by ei_sum_pts.

        PARAMETERS
        ----------
        src_intpts : pair of arrays (bins, weights)
           interpolators for each source direction, as computed by
           histpy.HealpixAxis.interp_weights().
        ei_sum_pts : tuple
           Tuple (ei_intpts, ei_fluxes); first is a a pair of arrays
           giving the interpolators (bins, weights) for each Ei value,
           as computed by histpy.Axis.interp_weights().  Second
           is an array of real-valued fluxe multipliers to weight
           the interpolant for each Ei.

        RETURNS
        -------
        array of Ei-averaged event rates per source direction

        """

        ei_intpts = ei_data_for_eff_area.ei_int_pts

        rates = self._event_rate_impl(self._eff_area,
                                      (ev_src_intpts,), ei_intpts)

        return u.Quantity(rates, unit = u.Hz, copy=False)

    '''
    def _event_rate(self, src, ei_sum_pts):
        """
        Compute rate of observed events for an array of source
        directions.  Event rate is effective area (cm^2) times
        incident flux (events / cm^2 / s).  Average the rate over the
        energy/flux values in ei_sum_pts.


        PARAMETERS
        ----------
        src : SkyCoord [vectorized]
           vector of source directions
        ei_sum_pts: 2-tuple of arrays
           Tuple of (energy, flux) arrays for integrating over Ei

        RETURNS
        -------
        array of event rates per source direction

        """

        eff_area = np.zeros(len(src),
                            dtype=self._rsp_eff_area.dtype) * 1/u.s

        for e, f in zip(*ei_sum_pts):
            # Histogram.interp does not work if some dimensions are
            # scalars and other vectors -- may fail, may return
            # garbage! Make sure e is a vector.
            eff_area += self._rsp_eff_area.interp(src, np.atleast_1d(e)) * f

        return eff_area
    '''

    def _diff_event_rate(self, ev_src_intpts,
                         ev_cds_intpts,
                         ei_data_for_diff_eff_area):
        """
        Compute differential rates for one or more events, each with
        its own source direction. An event's differential rate is its
        differential effective area (cm^2/sr) times the flux at its
        incident energy Ei (ev / cm^2 / s).  Average the differential
        rate for each event over the energy/flux values in ei_sum_pts.

        PARAMETERS
        ----------
        event_src_intpts : pair of arrays (bins, weights)
           interpolators for each event's source direction, as
           computed by histpy.HealpixAxis.interp_weights().
        event_cds_intpts : tuple of pairs of arrays (bins, weights)
           interpolators for each event's CDS axes, as
           computed by histpy.Axis/HealpixAxis.interp_weights().
        ei_sum_pts : tuple Tuple (ei_intpts, ei_fluxes); first is a
           a pair of arrays giving the interpolators (bins, weights)
           for each Ei value, as computed by
           histpy.Axis.interp_weights().  Second is an array of
           real-valued fluxe multipliers to weight the interpolant for
           each Ei.

        RETURNS
        -------
        array of Ei-averaged differential rates per event

        PARAMETERS
        ----------
        event_src : SkyCoord [vectorized]
           source direction for each event
        event_cds : tuple of arrays
           CDS coordinates of each event
        ei_sum_pts: 2-tuple of arrays
           Tuple of (energy, flux) arrays for integrating over Ei

        RETURNS
        -------
        array of differential rates per event

        """

        ei_intpts = ei_data_for_diff_eff_area.ei_int_pts
        ev_eps_intpts = ei_data_for_diff_eff_area.ev_eps_int_pts

        drates = self._diff_event_rate_impl(self._rsp_diff_eff_area,
                                            (ev_src_intpts,) + ev_cds_intpts,
                                            ei_intpts, ev_eps_intpts)

        return u.Quantity(drates, unit = u.Hz, copy=False)

    '''
    def _diff_event_rate(self, event_src, event_cds, ei_sum_pts):

        """
        Compute differential rates for one or more events, each with
        its own source direction. For event d, its differential rate
        assuming incident energy Ei is its differential effective
        area (cm^2/sr) given Ei times incident flux (ev / cm&2 / s)
        at Ei.  Average the differential rate over the energy/flux
        values in ei_sum_pts.

        PARAMETERS
        ----------
        event_src : SkyCoord [vectorized]
           source direction for each event
        event_cds : tuple of arrays
           CDS coordinates of each event
        ei_sum_pts: 2-tuple of arrays
           Tuple of (energy, flux) arrays for integrating over Ei

        RETURNS
        -------
        array of differential rates per event

        """

        # one set of CDS values per event
        n_events = len(event_cds[0])

        drates = np.zeros(n_events,
                          dtype=self._rsp_diff_eff_area.dtype) * 1/u.s

        for e, f in zip(*ei_sum_pts):
            # Histogram.interp does not work if some dimensions are
            # scalars and other vectors -- may fail, may return
            # garbage! Make sure e is a vector.

            drates += self._rsp_diff_eff_area.interp(event_src,
                                                     np.atleast_1d(e),
                                                     *event_cds) * f

        return drates
    '''

    def _prepare_inputs(self, event_dict, bkg_model, spectral_flux):
        """
        Prepare the observed events and background model for ts fitting.

        Parameters
        ----------
        event_dict: dict
            Observed events for transient and background combined,
            with one array per measured dimension (Em, Phi, PsiChi)]
            and one for event time.  PsiChi is a 2-row array with
            longitude and latitude of center vector.
        bkg_model : Histogram
            Model used to estimate background counts in observed data.
        spectral_flux : Histogram
            Integrated, discretized spectral flux of source vs Ei.

        Returns
        -------
        events : tuple of arrays for each CDS dim
            Per-event measurements
        ei_sum_pts : pair of arrays
            energy/flux points for integrating over spectrum
        bkg_drates : array
            Background model differential rates for each event

        """

        def polar_to_cart(lon, lat):
            """
            Convert directions specified by lon and lat arrays in
            degrees to a [3 x n] array of Cartesian 3-vectors.

            """

            lon = np.deg2rad(lon)
            colat = np.deg2rad(90 * u.deg - lat)

            cvec = np.empty((3, len(lon)))

            sin_colat = np.sin(colat)

            cvec[0] = sin_colat * np.cos(lon)  # x
            cvec[1] = sin_colat * np.sin(lon)  # y
            cvec[2] = np.cos(colat)            # z

            return cvec

        data_type = self._rsp_diff_eff_area.dtype

        ev = {}
        ev["Em"]  = event_dict['Em']
        ev["Phi"] = event_dict['Phi']

        # convert PsiChi (lon, lat) pair in degrees to a 3-vector
        ev_lon, ev_lat = event_dict['PsiChi']
        ev["cvec"] = polar_to_cart(ev_lon, ev_lat)

        ev["time"] = event_dict['time']

        # temporary for non-accelerated background computation
        events0 = (ev["Em"], ev["Phi"],
                   SkyCoord(b = ev_lat, l = ev_lon, frame = "galactic"))

        # Get the background event rate model
        bkg_model = bkg_model.to_dense(copy=False).project(self.abs_cds_order).astype(data_type, copy=False)

        # FIXME: for now, force this to galactic
        bkg_model.axes["PsiChi"].coordsys = "galactic"

        # Divide out volume of each bkg model pixel to get diff effective area
        bkg_model /= self._get_cds_volume(bkg_model.axes)

        # Using the CDS values for each event, compute bkg_drates array
        # FIXME: accelerate interpolation here (probably not critical)
        # NB: we have to cast to restore type to that of bkg_model;
        # this should be fixed in histpy
        bkg_drates = bkg_model.interp(events0).astype(data_type)

        # For events with zero rate in background model, LLR is undefined.
        # Remove these events before proceeding.
        if np.any(bkg_drates == 0.):
            nz_mask = (bkg_drates > 0.)

            ev = { key : ev[key][..., nz_mask] for key in ev }

            bkg_drates = bkg_drates[nz_mask]

        # Use Ei integration points corresponding to center of each Ei
        # bin of the flux Histogram. For future, these points could be
        # chosen by some other method, e.g., to maximize accuracy of
        # integration for a given spectrum.  They may be chosen
        # separately for effective area and for differential effective
        # area, since the latter often has higher resolution.

        ei_energies = spectral_flux.axes['Ei'].centers
        ei_fluxes = spectral_flux.contents.value.astype(data_type, copy=False)

        ei_data_for_ea = self._prepare_ei_data_for_ea(ei_energies, ei_fluxes,
                                                      self._ea_axes['Ei'])

        ei_data_for_diff_ea = self._prepare_ei_data_for_diff_ea(ei_energies, ei_fluxes,
                                                                self._rsp_axes['Ei'],
                                                                ev["Em"],
                                                                self._rsp_axes['Epsilon'])

        # these can be precomputed independent of source/Ei parameters
        event_cds_intpts_pre = (
            self._interp_weights(self._rsp_axes["Phi"], ev["Phi"]),
        )

        if self._cds_frame == FastTSMap.Frame.LOCAL:

            # compute attitude transforms from galactic to local source
            # dirs at time of each event
            event_attitudes = orientation.interp_attitude(ev["time"])
            self._event_attitudes = event_attitudes.rot.inv().as_matrix()

            # compute orientation time bin into which each event falls,
            # to enable visibility masking later
            self._event_time_bins = np.digitize(ev["time"].unix,
                                                orientation.obstime.unix,
                                                right=False)

            # compute attitude transforms for each orientation time step
            # in history of transient, along with corresponding weights
            # reflecting length of each step
            ns_attitudes = orientation.attitude[:-1] # 0th-order interpolation
            self._ns_attitudes = ns_attitudes.rot.inv().as_matrix()

            ns_ivals = (orientation.obstime[1:] - orientation.obstime[:-1]).to_value(u.s)
            ns_weights = ns_ivals / np.sum(ns_ivals)
            self._ns_weights = ns_weights.astype(data_type, copy=False)

        # keep just the raw per-event values needed for fit_one_direction
        ev = { "Phi" : ev["Phi"], "cvec" : ev["cvec"] }
        return ev, bkg_drates, event_cds_intpts_pre, ei_data_for_ea, ei_data_for_diff_ea


    def _prepare_ei_data_for_ea(self, energies, fluxes, ei_axis):
        """Precompute info needed to convolve effective area with an
        energy (Ei) spectrum defined by a set of discrete energies and
        corresponding fluxes.

        We must evaluate the effective area for a given source
        direction NuLambda at points (NuLambda, Ei) for each Ei value
        in `energies`, then compute a sum of these effective areas
        weighted by the corresponding fluxes.

        The effective area is assumed to be discretized, so that
        evaluating it requires bilinear interpolation on the NuLambda
        and Ei axes. We precompute interpolators for each value in
        `energies` on the Ei axis, so that this doesn't have to be
        done later during convolution, and incorporate the flux
        weights for each Ei into its corresponding interpolator
        weights so that we don't have to apply this weighting
        separately later.

        PARAMETERS
        ----------
        energies : ndarray
           array of source energy values used in convolution
        fluxes : ndarray
           array of source energy fluxes used in convolution
        ei_axis : Axis
           Ei axis of effective area matrix

        RETURNS
        -------
        An immutable structure of type Ei_Data with the following
        data fields:
           energies : ndarray
             the provided array of source energies
           fluxes : ndarray
             the provided array of source fluxes
           ei_int_pts : tuple (bins, weights)
             interpolators on Ei axis for each value in energies,
             whose weights include scale factors for flux; each of
             bins and weights is an array of size |energies| x 2

        """

        # interpolate Ei points onto Ei axis
        ei_bins, ei_weights = self._interp_weights(ei_axis, energies)

        # incorporate flux weights into all Ei interpolation weights,
        # so that we don't have to multiply by them later
        ei_weights *= fluxes[:,None]

        ei_int_pts = (ei_bins, ei_weights)

        return Ei_Data(energies, fluxes,
                       ei_int_pts, None)


    def _prepare_ei_data_for_diff_ea(self, energies, fluxes, ei_axis,
                                     ev_Em, eps_axis):
        """Precompute info needed to convolve differential effective area
        from a relative response with an energy (Ei) spectrum defined
        by a set of discrete energies and corresponding fluxes.

        We must evaluate the differential effective area for a given
        source direction NuLambda at points (NuLambda, Ei, Em, phi,
        PsiChi) for each Ei value in `energies`, then compute a sum of
        these diff_ea values weighted by the corresponding fluxes.
        For each point, it is converted to relative coordinates
        (Nulambda, Ei, epsilon, phi, theta, zeta); these coordinates
        are used to evaluate the diff_ea, which is then scaled by
        the Jacobian of the conversion 1/Ei.

        The differential effective area is assumed to be discretized,
        so that evaluating it requires multiinear interpolation over
        all axes. In addition to precomputing interpolators for the Ei
        axis, we pre-convert the Em value for each event to epsilon
        for each Ei, then compute its interpolator on the epsilon
        axis.  The result is a total of |energies| x |ev_Em| epsilon
        interpolators.  We incorporate the scale factors 1/Ei into the
        Ei interpolator weights so that we don't have to apply this
        weighting separately later.

        PARAMETERS
        ----------
        energies : ndarray
           array of source energy values used in convolution
        fluxes : ndarray
           array of source energy fluxes used in convolution
        ei_axis : Axis
           Ei axis of response
        ev_Em : ndarray
           Em values for each observed event
        eps_axis : Axis
           epsilon axis of reponse

        RETURNS
        -------
        An immutable structure of type Ei_Data with the following
        fields:
           energies : ndarray
             the provided array of source energies
           fluxes : ndarray
             the provided array of source fluxes
           ei_int_pts : tuple (bins, weights)
             interpolators on Ei axis for each value in energies,
             whose weights include scale factors for flux and 1/Ei
           ev_eps_int_pts : tuple (bins, weights)
             interpolators on epsilon axis for each Em value in
             event_Em, for each Ei value in energies; each of
             bins and weights is an array of size
             |energies| x |events| x 2

        """

        ei_data_orig = self._prepare_ei_data_for_ea(energies, fluxes, ei_axis)

        ei_bins, ei_weights = ei_data_orig.ei_int_pts

        # incorporate Jacobian corrections 1/Ei into Ei interpolation
        # weights, so that we don't have to multiply by them later
        ei_weights /= (energies.value)[:,None]

        ei_int_pts = (ei_bins, ei_weights)

        # interpolate Em points onto epsilon axis.  Epsilon values depend
        # on both Em and Ei, so we must do this once per Ei point.
        ev_eps_bins    = np.empty((len(energies), len(ev_Em), 2), dtype=np.uint64)
        ev_eps_weights = np.empty((len(energies), len(ev_Em), 2), dtype=np.float32)
        for j, ei in enumerate(energies):
            ev_eps = (ev_Em - ei)/ei
            bins, weights = self._interp_weights(eps_axis, ev_eps)
            ev_eps_bins[j] = bins
            ev_eps_weights[j] = weights

        eps_int_pts = (ev_eps_bins, ev_eps_weights)

        return Ei_Data(energies, fluxes,
                       ei_int_pts, eps_int_pts)


    def fit(self, ts, te, events, bkg_model, spectral_flux,
            nside = 16, cpu_cores = None):
        """
        Produce a ts map of specified resolution from unbinned events.

        Parameters
        ----------
        ts : float
            start time of transient (UNIX secs)
        te : float
            end time of transient (UNIX secs)
        events : dict
            Observed events for transient and background combined.
        bkg_model : histpy.Histogram
            Model used to estimate background counts in observed data.
            Should give expected *rates* (events/second) for each CDS bin.
        spectral_flux : Histogram
            Integrated spectral flux of source in response's Ei bins
        nside : int, optional
            HEALPix nside of ts map to produce (default 16)
        cpu_cores : int, optional
            Number of processors to use (default: do not restrict)

        Returns
        -------
        results : numpy.ndarray
            Fitted ts values for each hypothesis coordinate

        """

        if cpu_cores is not None:
            numba.set_num_threads(min(cpu_cores,
                                      numba.config.NUMBA_NUM_THREADS))

        if self._cds_frame == FastTSMap.Frame.LOCAL:
            orientation = self._orientation.source_interval(Time(ts, format="unix"),
                                                            Time(te, format="unix"))
            # compute possible source dirs in same frame
            # we will use to translate them to local-frame paths
            hyp_frame = orientation.attitude.frame
        else:
            # galactic frame
            orientation = None
            hyp_frame = "galactic"


        events, bkg_drates, event_cds_intpts_pre, ei_data_for_eff_area, ei_data_for_diff_eff_area = \
            self._prepare_inputs(events, bkg_model, spectral_flux)

        hypothesis_coords = self._get_hypothesis_coords(nside,
                                                        coordsys=hyp_frame)

        results = [
            self._fit_one_direction(source,
                                    events,
                                    orientation,
                                    bkg_drates,
                                    event_cds_intpts_pre,
                                    ei_data_for_eff_area,
                                    ei_data_for_diff_eff_area)[0]
            for source in hypothesis_coords
        ]

        return np.array(results)


    @staticmethod
    def plot_ts(m_ts, skycoord = None, containment = None, scheme="nested",
                save_plot = False, save_dir = "",
                save_name = "ts_map.png", dpi = 300,*, mark_center=True):
        """
        Plot a TS map.

        Parameters
        ----------
        m_ts : numpy.ndarray
            The array of ts values from a ts fit.
        skycoord : astropy.coordinates.SkyCoord, optional
            The true location of the source (default: do not plot)
        containment : float, optional
            Restrict the plotted pixels to the specified containment
            threshold relative to the max ts value (default: plot
            *all* ts values)
        scheme : string, optional
            HEALPix scheme of ts map values ("ring" or "nested";
            default = "nested")
        plot_zenith: bool, optional
            If true, plot and label zenith
        save_plot : bool, optional
            Save the plot to a file (default: False)
        save_dir : string, optional
            Directory in which to save the plot
        save_name : str, optional
            File name under which tos ave the plot
        dpi : int, optional
            DPI used for plotting / saving
        mark_center : bool, optional
        If True, marks the center on the map (default is True)
        """

        fig, ax = plt.subplots(dpi = dpi)
        nest = scheme.startswith("nest")

        if containment is not None:
            critical = FastTSMap.get_chi_critical_value(containment = containment)
            max_ts = np.max(m_ts)
            hp.mollview(m_ts, max = max_ts, min = max_ts - critical,
                        nest=nest,
                        title = f"Containment {containment*100}%",
                        coord = "G",
                        hold = True)
        else:
            hp.mollview(m_ts, nest=nest, coord = "G", hold = True)

        if skycoord is not None:
            lon = skycoord.l.deg
            lat = skycoord.b.deg
            hp.projscatter(lon, lat, marker = "x",
                           linewidths = 0.5,
                           lonlat=True,
                           coord = "G",
                           label = f"True location at l={lon}, b={lat}",
                           color = "fuchsia")

        if mark_center:

            hp.projscatter(0, 0, marker = "o",
                           linewidths = 0.5,
                           lonlat=True,
                           coord = "G",
                           color = "red")

            hp.projtext(350, 0, "(l=0, b=0)",
                        lonlat=True,
                        coord = "G",
                        color = "red")

        if save_plot:
            fig.savefig(Path(save_dir)/save_name, dpi = dpi)

        plt.show()
        plt.close(fig)

    @staticmethod
    def get_chi_critical_value(containment = 0.90):
        """
        Get the critical value of the chi^2 distribution based on the
        confidence level.

        Parameters
        ----------
        containment : float, optional
          The confidence level of the chi^2 distribution (the default is
          `0.9`, which implies that the 90% containment region).

        Returns
        -------
        float
            The critical value corresponding to the confidence level.

        """

        from scipy.stats import chi2

        return chi2.ppf(containment, df=2)


    def _get_cds_volume(self, cds_axes):
        """
        Get volume for each element of one CDS-sized chunk
        of Histogram hist.  We assume that hist has the
        standard CDS axes Epsilon, Phi, Theta, Zeta.

        PARAMETERS
        ----------
        axes : Axes
           CDS Axes

        RETURNS
        -------
        vol - ndarray
            array with volume of each CDS voxel

        """

        from functools import reduce

        widths = []
        for ax in cds_axes:
            if isinstance(ax, HealpixAxis):
                # Area on a HealPix axis is same for every pixel
                # because HEALPix pixels have constant area.
                w = np.full(ax.nbins, np.pi/(3 * ax.nside**2))
            else:
                w = ax.widths
            widths.append(w)

        vol = reduce(np.multiply.outer, widths)

        return vol * u.sr # unit of volume


    def _load_response(self, response):
        """
        Load instrument response into memory and convert to the elements
        needed for mapping.

        PARAMETERS
        ----------
        response : FullDetectorResponse or GalacticResponse
           instrument response object (still on disk)

        RETURNS
        -------
        - response axes
        - differential effective area as raw matrix

        """

        # read the response matrix into memory
        rsp = response.to_dr()

        # FIXME: for now, force NuLambda to galactic
        rsp.axes["NuLambda"].coordsys = "galactic"

        # get voxel volumes for CDS subspace
        vol = self._get_cds_volume(rsp.axes[self.cds_order])

        # Divide each entry of rsp by its CDS voxel volume to obtain
        # differential effective area.
        rsp /= np.broadcast_to(vol, rsp.shape)

        return rsp.axes, rsp.contents.value


    def _load_eff_area(self, eff_area):
        """
        Convert effective area Histogram to the elements needed for
        mapping.

        Note: we could just reconstruct an effective area matrix by
        summing the full response over all dimensions but NuLambda and
        Ei, but loading it separately allows for the possibility that
        it will be discretized at a different resolution than the
        response.

        PARAMETERS
        ----------
        eff_area : Histogram
           effective area matrix

        RETURNS
        -------
        - effective area axes
        - effective area as raw matrix

        """

        # FIXME: for now, force NuLambda to galactic
        eff_area.axes["NuLambda"].coordsys = "galactic"

        # make sure axes are in canonical order
        effective_area = eff_area.project('NuLambda', 'Ei')

        return eff_area.axes, effective_area.contents.value

    @staticmethod
    def _interp_weights(ax, vals):

        bins, weights = ax.interp_weights(vals)

        # FIXME: make weights match dtype of response
        bins    = np.ascontiguousarray(bins.T, dtype=np.uint64)
        weights = np.ascontiguousarray(weights.T, dtype=np.float32)

        return bins, weights

    @staticmethod
    def _interp_weights_hp(hpax, theta, phi, lonlat=True):

        bins, weights = hpax.interp_weights(theta, phi, lonlat)

        # FIXME: make weights match dtype of response
        bins    = np.ascontiguousarray(bins.T, dtype=np.uint64)
        weights = np.ascontiguousarray(weights.T, dtype=np.float32)

        return bins, weights

    @staticmethod
    @numba.jit(nopython=True, fastmath=True, nogil=True, parallel=True)
    def _event_rate_impl(A, ev_intpts, ei_intpts):
        """
        Multilinear interpolation AND summing over Ei for a vector of
        n_pts data points into a relative-coords matrix A, for which
        we've precomputed the interpolators (bins + weights) on each
        axis of A.

        This implementation assumes the following:
          * number of bins per axis of A: (4, 2)
          * Ei is on axis 1

        The interpolators for each axis are given as pairs (bins,
        weights) whose members are produced by the function
        histpy.Axis/HealpixAxis.interp_weights().  Each member is
        assumed to be a *NumPy array*.  All non-energy-dependent axes'
        interpolator pairs are supplied in ev_intpts, and their
        members have common vector length n_pts .  For axis Ei, the
        pair is supplied in ei_pts, and their members' length is
        n_epts.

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
        array of npts interpolated/Ei-averaged values
        """

        # numbers of input points and Ei points
        n_pts = len(ev_intpts[0][0])
        n_epts = len(ei_intpts[0])

        # extract bins/weights from each non-Ei/epsilon dimension
        b_0, w_0 = ev_intpts[0]

        ei_bins, ei_weights = ei_intpts
        res = np.zeros(n_pts, dtype=A.dtype)

        for i in prange(n_pts):
            for e in range(n_epts):
                b_1 = ei_bins[e]
                w_1 = ei_weights[e]
                res[i] += ((A[b_0[i,0], b_1[0]]) * w_1[0] + (A[b_0[i,0], b_1[1]]) * w_1[1]) * w_0[i,0] + ((A[b_0[i,1], b_1[0]]) * w_1[0] + (A[b_0[i,1], b_1[1]]) * w_1[1]) * w_0[i,1] + ((A[b_0[i,2], b_1[0]]) * w_1[0] + (A[b_0[i,2], b_1[1]]) * w_1[1]) * w_0[i,2] + ((A[b_0[i,3], b_1[0]]) * w_1[0] + (A[b_0[i,3], b_1[1]]) * w_1[1]) * w_0[i,3]

        return res

    @staticmethod
    @numba.jit(nopython=True, fastmath=True, nogil=True, parallel=True)
    def _diff_event_rate_impl(A, ev_intpts, ei_intpts, eps_intpts):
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
        histpy.Axis/HealpixAxis.interp_weights().  Each member is
        assumed to be a *NumPy array*.  All non-energy-dependent axes'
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
