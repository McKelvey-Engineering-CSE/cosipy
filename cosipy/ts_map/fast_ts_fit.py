from pathlib import Path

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

from cosipy import SpacecraftHistory

from .fast_norm_fit import FastNormFit as fnf

import logging
logger = logging.getLogger(__name__)


class FastTSMap():

    class Frame(Enum):
        LOCAL = 1
        GALACTIC = 2

    def __init__(self, response, orientation = None):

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
        if not all(ax in ("Em", "Phi", "PsiChi") for ax in self.cds_order):
            raise ValueError("Response CDS axes must be Em/Phi/PsiChi")

        # Load response and its effective area into memory.

        self._rsp_axes, self._rsp_diff_eff_area, self._rsp_eff_area = \
            self._load_response(response)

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
                           bkg_drates, event_cds_intpts_pre,
                           ei_sum_pts):
        """
        Perform a TS fit of data for a single source direction

        Parameters
        ----------
        source : np.ndarray
            source direction as Cartesian 3-vector
        events : tuple of arrays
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
                    events = tuple(dim[event_isvis] for dim in events)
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
            n_s = np.sum(self._event_rate(ns_src_intpts, ei_sum_pts) *
                         self._ns_weights[src_isvis])

            # compute local-frame source directions for each event
            event_src_cart = np.dot(event_attitudes, source).T
            event_src_lon, event_src_colat = self._cart_to_polar(event_src_cart)
            event_src_intpts = self._interp_weights_hp(self._rsp_axes["NuLambda"],
                                                       event_src_colat,
                                                       event_src_lon,
                                                       lonlat=False)

        else: # galactic frame

            # convert single source dir to scalar lon/colat
            # extend to array per coordinate to match local behavior
            src_lon, src_colat = self._cart_to_polar(source[:,None])

            src_intpts = self._interp_weights_hp(self._rsp_axes["NuLambda"],
                                                 src_colat,
                                                 src_lon,
                                                 lonlat=False)

            # filter out any directions not within our partial HEALPix grid
            src_bins, src_weights = src_intpts
            if np.max(src_bins) >= self._rsp_axes["NuLambda"].nbins:
                return (0., 0., 0., False)

            # convert from singleton 1D array to scalar
            n_s = self._event_rate(src_intpts, ei_sum_pts)[0]

            # Replicate fixed source's interpolators for every event
            # If we are running in this mode regularly, we could
            # instead codegen a version of diff_event_rate_impl that
            # only expects a single set of interpolators.  But we
            # expect to use the other branch in general.

            nevents = len(events[0])
            event_src_intpts = (
                np.broadcast_to(src_bins,    (nevents, 4)),
                np.broadcast_to(src_weights, (nevents, 4))
            )

        # compute interpolators for each CDS axis
        event_cds_intpts = event_cds_intpts_pre + (
            self._interp_weights_hp(self._rsp_axes["PsiChi"],
                                    events[2][0],
                                    events[2][1],
                                    lonlat=True),
            )

        src_drates = self._diff_event_rate(event_src_intpts, event_cds_intpts, ei_sum_pts)

        return self._fnf.solve(bkg_drates, src_drates, n_s)


    def _event_rate(self,
                    src_intpts,
                    ei_sum_pts):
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

        _, ei_intpts, ei_fluxes = ei_sum_pts

        rates = self._event_rate_impl(self._rsp_eff_area,
                                      (src_intpts,), ei_intpts, ei_fluxes)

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

    def _diff_event_rate(self, event_src_intpts,
                         event_cds_intpts,
                         ei_sum_pts):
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

        _, ei_intpts, ei_fluxes = ei_sum_pts

        drates = self._diff_event_rate_impl(self._rsp_diff_eff_area,
                                            (event_src_intpts,) + event_cds_intpts,
                                            ei_intpts, ei_fluxes)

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

        data_type = self._rsp_diff_eff_area.dtype

        ev_Em  = event_dict['Em']
        ev_Phi = event_dict['Phi']
        ev_PsiChi = event_dict['PsiChi']

        ev_lon = ev_PsiChi[0]
        ev_lat = ev_PsiChi[1]
        events0 = (ev_Em, ev_Phi,
                   SkyCoord(b = ev_lat, l = ev_lon, frame = "galactic"))

        events = (ev_Em, ev_Phi, ev_PsiChi)
        event_times = event_dict['time']

        # use integration points corresponding to center of each Ei bin
        ei_energies = spectral_flux.axes['Ei'].centers
        ei_intpts = self._interp_weights(self._rsp_axes['Ei'], ei_energies)
        ei_fluxes = spectral_flux.contents.value.astype(data_type, copy=False)
        ei_sum_pts = (ei_energies, ei_intpts, ei_fluxes)

        # Get the background event rate model
        bkg_model = bkg_model.to_dense(copy=False).project(self.cds_order).astype(data_type, copy=False)

        # FIXME: for now, force this to galactic
        bkg_model.axes["PsiChi"].coordsys = "galactic"

        # Divide out volume of each bkg model pixel to get diff effective area
        bkg_model /= self._get_cds_volume(bkg_model)

        # Using the CDS values for each event, compute bkg_drates array
        # FIXME: accelerate interpolation here (probably not critical)
        # NB: we have to cast to restore type to that of bkg_model;
        # this hsould be fixed in histpy
        bkg_drates = bkg_model.interp(events0).astype(data_type)

        # For events with zero rate in background model, LLR is undefined.
        # Remove these events before proceeding.
        if np.any(bkg_drates == 0.):
            nz_mask = (bkg_drates > 0.)

            events = tuple(dim[..., nz_mask] for dim in events)
            event_times = event_times[nz_mask]
            bkg_drates = bkg_drates[nz_mask]

        # these can be precomputed indepednet of source dir
        event_cds_intpts_pre = (
            self._interp_weights(self._rsp_axes["Em"], events[0]),
            self._interp_weights(self._rsp_axes["Phi"], events[1]),
        )

        if self._cds_frame == FastTSMap.Frame.LOCAL:

            # compute attitude transforms from galactic to local source
            # dirs at time of each event
            event_attitudes = orientation.interp_attitude(event_times)
            self._event_attitudes = event_attitudes.rot.inv().as_matrix()

            # compute orientation time bin into which each event falls,
            # to enable visibility masking later
            self._event_time_bins = np.digitize(event_times.unix,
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

        return events, bkg_drates, event_cds_intpts_pre, ei_sum_pts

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


        events, bkg_drates, event_cds_intpts_pre, ei_sum_pts = \
            self._prepare_inputs(events, bkg_model, spectral_flux)

        hypothesis_coords = self._get_hypothesis_coords(nside,
                                                        coordsys=hyp_frame)

        results = [
            self._fit_one_direction(source,
                                    events,
                                    orientation,
                                    bkg_drates,
                                    event_cds_intpts_pre,
                                    ei_sum_pts)[0]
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


    def _get_cds_volume(self, hist):
        """
        Get volume for each element of one CDS-sized chunk
        of Histogram hist.  We assume that hist has the
        standard CDS axes Em, Phi, and PsiChi.

        PARAMETERS
        ----------
        hist - Histogram
           histogram containing CDS as a subspace

        RETURNS
        -------
        vol - array (actually, a view)
            array with volume of each CDS voxel in CDS dimension order

        """

        # Get volume for each voxel in a slice of size (Em x Phi).
        # Area in PsiChi is same for every voxel because HEALPix
        # pixels have constant area.
        vol = np.outer(hist.axes['Em'].widths,
                       hist.axes['Phi'].widths) * \
                       np.pi/(3 * hist.axes['PsiChi'].nside**2)

        # Replicate vol for each PsiChi slice to make up full
        # CDS-sized volume array.
        return np.broadcast_to(vol[:,:,None], hist.axes[self.cds_order].shape) * u.sr


    def _load_response(self, response):
        """
        Load instrument response into memory and convert to the elements
        needed for mapping.

        PARAMETERS
        ----------
        response : FullDetectorResponse or GalacticResponse
           instrument response on disk

        RETURNS
        -------
        - differential effective area (Histogram over all dims)
        - effective area (Histogram over src x Ei)

        """

        # read the response matrix into memory
        rsp = response.to_dr()

        # FIXME: for now, force these to galactic
        rsp.axes["NuLambda"].coordsys = "galactic"
        rsp.axes["PsiChi"].coordsys = "galactic"

        # sum over all but source and Ei dims
        # to get effective area
        effective_area = rsp.project('NuLambda', 'Ei')

        # get voxel volumes for CDS subspace
        vol = self._get_cds_volume(rsp)

        # Divide each entry of rsp by its CDS voxel volume to obtain
        # differential effective area.
        rsp /= np.broadcast_to(vol, rsp.shape)

        return rsp.axes, rsp.contents.value, effective_area.contents.value

    def _interp_weights(self, ax, vals):

        bins, weights = ax.interp_weights(vals)

        # FIXME: make weights match dtype of response
        bins    = np.ascontiguousarray(bins.T, dtype=np.uint64)
        weights = np.ascontiguousarray(weights.T, dtype=np.float32)

        return bins, weights

    def _interp_weights_hp(self, hpax, theta, phi, lonlat=True):

        bins, weights = hpax.interp_weights(theta, phi, lonlat)

        # FIXME: make weights match dtype of response
        bins    = np.ascontiguousarray(bins.T, dtype=np.uint64)
        weights = np.ascontiguousarray(weights.T, dtype=np.float32)

        return bins, weights

    @staticmethod
    @numba.jit(nopython=True, fastmath=True, nogil=True, parallel=True)
    def _event_rate_impl(A, ev_intpts, ei_intpts, ei_flux):
        """
        Multilinear interpolation AND averaging over Ei for a vector of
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
        in ei_intpts.  The resulting interpolated values are
        averaged with the weights in ei_flux to produce a final
        interpolated value for each data point.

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
        ei_flux : array
        flux weighting for each interpolated Ei value

        RETURNS
        -------
        array of npts interpolated/Ei-averaged values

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
                v = ((A[b_0[i,0], b_1[0]]) * w_1[0] + (A[b_0[i,0], b_1[1]]) * w_1[1]) * w_0[i,0] + ((A[b_0[i,1], b_1[0]]) * w_1[0] + (A[b_0[i,1], b_1[1]]) * w_1[1]) * w_0[i,1] + ((A[b_0[i,2], b_1[0]]) * w_1[0] + (A[b_0[i,2], b_1[1]]) * w_1[1]) * w_0[i,2] + ((A[b_0[i,3], b_1[0]]) * w_1[0] + (A[b_0[i,3], b_1[1]]) * w_1[1]) * w_0[i,3]
                res[i] += v * ei_flux[e]

        return res

    @staticmethod
    @numba.jit(nopython=True, fastmath=True, nogil=True, parallel=True)
    def _diff_event_rate_impl(A, ev_intpts, ei_intpts, ei_flux):
        """
        Multilinear interpolation AND averaging over Ei for a vector of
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
        in ei_intpts.  The resulting interpolated values are
        averaged with the weights in ei_flux to produce a final
        interpolated value for each data point.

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
        ei_flux : array
        flux weighting for each interpolated Ei value

        RETURNS
        -------
        array of npts interpolated/Ei-averaged values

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
                v = (((((A[b_0[i,0], b_1[0], b_2[i,0], b_3[i,0], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,0], b_1[0], b_2[i,0], b_3[i,0], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,0], b_1[0], b_2[i,0], b_3[i,0], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,0], b_1[0], b_2[i,0], b_3[i,0], b_4[i,3]]) * w_4[i,3]) * w_3[i,0] + ((A[b_0[i,0], b_1[0], b_2[i,0], b_3[i,1], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,0], b_1[0], b_2[i,0], b_3[i,1], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,0], b_1[0], b_2[i,0], b_3[i,1], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,0], b_1[0], b_2[i,0], b_3[i,1], b_4[i,3]]) * w_4[i,3]) * w_3[i,1]) * w_2[i,0] + (((A[b_0[i,0], b_1[0], b_2[i,1], b_3[i,0], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,0], b_1[0], b_2[i,1], b_3[i,0], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,0], b_1[0], b_2[i,1], b_3[i,0], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,0], b_1[0], b_2[i,1], b_3[i,0], b_4[i,3]]) * w_4[i,3]) * w_3[i,0] + ((A[b_0[i,0], b_1[0], b_2[i,1], b_3[i,1], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,0], b_1[0], b_2[i,1], b_3[i,1], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,0], b_1[0], b_2[i,1], b_3[i,1], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,0], b_1[0], b_2[i,1], b_3[i,1], b_4[i,3]]) * w_4[i,3]) * w_3[i,1]) * w_2[i,1]) * w_1[0] + ((((A[b_0[i,0], b_1[1], b_2[i,0], b_3[i,0], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,0], b_1[1], b_2[i,0], b_3[i,0], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,0], b_1[1], b_2[i,0], b_3[i,0], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,0], b_1[1], b_2[i,0], b_3[i,0], b_4[i,3]]) * w_4[i,3]) * w_3[i,0] + ((A[b_0[i,0], b_1[1], b_2[i,0], b_3[i,1], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,0], b_1[1], b_2[i,0], b_3[i,1], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,0], b_1[1], b_2[i,0], b_3[i,1], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,0], b_1[1], b_2[i,0], b_3[i,1], b_4[i,3]]) * w_4[i,3]) * w_3[i,1]) * w_2[i,0] + (((A[b_0[i,0], b_1[1], b_2[i,1], b_3[i,0], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,0], b_1[1], b_2[i,1], b_3[i,0], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,0], b_1[1], b_2[i,1], b_3[i,0], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,0], b_1[1], b_2[i,1], b_3[i,0], b_4[i,3]]) * w_4[i,3]) * w_3[i,0] + ((A[b_0[i,0], b_1[1], b_2[i,1], b_3[i,1], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,0], b_1[1], b_2[i,1], b_3[i,1], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,0], b_1[1], b_2[i,1], b_3[i,1], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,0], b_1[1], b_2[i,1], b_3[i,1], b_4[i,3]]) * w_4[i,3]) * w_3[i,1]) * w_2[i,1]) * w_1[1]) * w_0[i,0] + (((((A[b_0[i,1], b_1[0], b_2[i,0], b_3[i,0], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,1], b_1[0], b_2[i,0], b_3[i,0], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,1], b_1[0], b_2[i,0], b_3[i,0], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,1], b_1[0], b_2[i,0], b_3[i,0], b_4[i,3]]) * w_4[i,3]) * w_3[i,0] + ((A[b_0[i,1], b_1[0], b_2[i,0], b_3[i,1], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,1], b_1[0], b_2[i,0], b_3[i,1], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,1], b_1[0], b_2[i,0], b_3[i,1], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,1], b_1[0], b_2[i,0], b_3[i,1], b_4[i,3]]) * w_4[i,3]) * w_3[i,1]) * w_2[i,0] + (((A[b_0[i,1], b_1[0], b_2[i,1], b_3[i,0], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,1], b_1[0], b_2[i,1], b_3[i,0], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,1], b_1[0], b_2[i,1], b_3[i,0], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,1], b_1[0], b_2[i,1], b_3[i,0], b_4[i,3]]) * w_4[i,3]) * w_3[i,0] + ((A[b_0[i,1], b_1[0], b_2[i,1], b_3[i,1], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,1], b_1[0], b_2[i,1], b_3[i,1], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,1], b_1[0], b_2[i,1], b_3[i,1], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,1], b_1[0], b_2[i,1], b_3[i,1], b_4[i,3]]) * w_4[i,3]) * w_3[i,1]) * w_2[i,1]) * w_1[0] + ((((A[b_0[i,1], b_1[1], b_2[i,0], b_3[i,0], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,1], b_1[1], b_2[i,0], b_3[i,0], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,1], b_1[1], b_2[i,0], b_3[i,0], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,1], b_1[1], b_2[i,0], b_3[i,0], b_4[i,3]]) * w_4[i,3]) * w_3[i,0] + ((A[b_0[i,1], b_1[1], b_2[i,0], b_3[i,1], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,1], b_1[1], b_2[i,0], b_3[i,1], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,1], b_1[1], b_2[i,0], b_3[i,1], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,1], b_1[1], b_2[i,0], b_3[i,1], b_4[i,3]]) * w_4[i,3]) * w_3[i,1]) * w_2[i,0] + (((A[b_0[i,1], b_1[1], b_2[i,1], b_3[i,0], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,1], b_1[1], b_2[i,1], b_3[i,0], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,1], b_1[1], b_2[i,1], b_3[i,0], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,1], b_1[1], b_2[i,1], b_3[i,0], b_4[i,3]]) * w_4[i,3]) * w_3[i,0] + ((A[b_0[i,1], b_1[1], b_2[i,1], b_3[i,1], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,1], b_1[1], b_2[i,1], b_3[i,1], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,1], b_1[1], b_2[i,1], b_3[i,1], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,1], b_1[1], b_2[i,1], b_3[i,1], b_4[i,3]]) * w_4[i,3]) * w_3[i,1]) * w_2[i,1]) * w_1[1]) * w_0[i,1] + (((((A[b_0[i,2], b_1[0], b_2[i,0], b_3[i,0], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,2], b_1[0], b_2[i,0], b_3[i,0], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,2], b_1[0], b_2[i,0], b_3[i,0], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,2], b_1[0], b_2[i,0], b_3[i,0], b_4[i,3]]) * w_4[i,3]) * w_3[i,0] + ((A[b_0[i,2], b_1[0], b_2[i,0], b_3[i,1], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,2], b_1[0], b_2[i,0], b_3[i,1], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,2], b_1[0], b_2[i,0], b_3[i,1], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,2], b_1[0], b_2[i,0], b_3[i,1], b_4[i,3]]) * w_4[i,3]) * w_3[i,1]) * w_2[i,0] + (((A[b_0[i,2], b_1[0], b_2[i,1], b_3[i,0], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,2], b_1[0], b_2[i,1], b_3[i,0], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,2], b_1[0], b_2[i,1], b_3[i,0], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,2], b_1[0], b_2[i,1], b_3[i,0], b_4[i,3]]) * w_4[i,3]) * w_3[i,0] + ((A[b_0[i,2], b_1[0], b_2[i,1], b_3[i,1], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,2], b_1[0], b_2[i,1], b_3[i,1], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,2], b_1[0], b_2[i,1], b_3[i,1], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,2], b_1[0], b_2[i,1], b_3[i,1], b_4[i,3]]) * w_4[i,3]) * w_3[i,1]) * w_2[i,1]) * w_1[0] + ((((A[b_0[i,2], b_1[1], b_2[i,0], b_3[i,0], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,2], b_1[1], b_2[i,0], b_3[i,0], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,2], b_1[1], b_2[i,0], b_3[i,0], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,2], b_1[1], b_2[i,0], b_3[i,0], b_4[i,3]]) * w_4[i,3]) * w_3[i,0] + ((A[b_0[i,2], b_1[1], b_2[i,0], b_3[i,1], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,2], b_1[1], b_2[i,0], b_3[i,1], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,2], b_1[1], b_2[i,0], b_3[i,1], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,2], b_1[1], b_2[i,0], b_3[i,1], b_4[i,3]]) * w_4[i,3]) * w_3[i,1]) * w_2[i,0] + (((A[b_0[i,2], b_1[1], b_2[i,1], b_3[i,0], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,2], b_1[1], b_2[i,1], b_3[i,0], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,2], b_1[1], b_2[i,1], b_3[i,0], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,2], b_1[1], b_2[i,1], b_3[i,0], b_4[i,3]]) * w_4[i,3]) * w_3[i,0] + ((A[b_0[i,2], b_1[1], b_2[i,1], b_3[i,1], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,2], b_1[1], b_2[i,1], b_3[i,1], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,2], b_1[1], b_2[i,1], b_3[i,1], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,2], b_1[1], b_2[i,1], b_3[i,1], b_4[i,3]]) * w_4[i,3]) * w_3[i,1]) * w_2[i,1]) * w_1[1]) * w_0[i,2] + (((((A[b_0[i,3], b_1[0], b_2[i,0], b_3[i,0], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,3], b_1[0], b_2[i,0], b_3[i,0], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,3], b_1[0], b_2[i,0], b_3[i,0], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,3], b_1[0], b_2[i,0], b_3[i,0], b_4[i,3]]) * w_4[i,3]) * w_3[i,0] + ((A[b_0[i,3], b_1[0], b_2[i,0], b_3[i,1], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,3], b_1[0], b_2[i,0], b_3[i,1], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,3], b_1[0], b_2[i,0], b_3[i,1], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,3], b_1[0], b_2[i,0], b_3[i,1], b_4[i,3]]) * w_4[i,3]) * w_3[i,1]) * w_2[i,0] + (((A[b_0[i,3], b_1[0], b_2[i,1], b_3[i,0], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,3], b_1[0], b_2[i,1], b_3[i,0], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,3], b_1[0], b_2[i,1], b_3[i,0], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,3], b_1[0], b_2[i,1], b_3[i,0], b_4[i,3]]) * w_4[i,3]) * w_3[i,0] + ((A[b_0[i,3], b_1[0], b_2[i,1], b_3[i,1], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,3], b_1[0], b_2[i,1], b_3[i,1], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,3], b_1[0], b_2[i,1], b_3[i,1], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,3], b_1[0], b_2[i,1], b_3[i,1], b_4[i,3]]) * w_4[i,3]) * w_3[i,1]) * w_2[i,1]) * w_1[0] + ((((A[b_0[i,3], b_1[1], b_2[i,0], b_3[i,0], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,3], b_1[1], b_2[i,0], b_3[i,0], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,3], b_1[1], b_2[i,0], b_3[i,0], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,3], b_1[1], b_2[i,0], b_3[i,0], b_4[i,3]]) * w_4[i,3]) * w_3[i,0] + ((A[b_0[i,3], b_1[1], b_2[i,0], b_3[i,1], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,3], b_1[1], b_2[i,0], b_3[i,1], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,3], b_1[1], b_2[i,0], b_3[i,1], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,3], b_1[1], b_2[i,0], b_3[i,1], b_4[i,3]]) * w_4[i,3]) * w_3[i,1]) * w_2[i,0] + (((A[b_0[i,3], b_1[1], b_2[i,1], b_3[i,0], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,3], b_1[1], b_2[i,1], b_3[i,0], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,3], b_1[1], b_2[i,1], b_3[i,0], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,3], b_1[1], b_2[i,1], b_3[i,0], b_4[i,3]]) * w_4[i,3]) * w_3[i,0] + ((A[b_0[i,3], b_1[1], b_2[i,1], b_3[i,1], b_4[i,0]]) * w_4[i,0] + (A[b_0[i,3], b_1[1], b_2[i,1], b_3[i,1], b_4[i,1]]) * w_4[i,1] + (A[b_0[i,3], b_1[1], b_2[i,1], b_3[i,1], b_4[i,2]]) * w_4[i,2] + (A[b_0[i,3], b_1[1], b_2[i,1], b_3[i,1], b_4[i,3]]) * w_4[i,3]) * w_3[i,1]) * w_2[i,1]) * w_1[1]) * w_0[i,3]
                res[i] += v * ei_flux[e]

        return res
