from pathlib import Path

from enum import Enum

import numpy as np

# [SMOOTH BEGIN] bug fix: FastTSMap.fit() calls numba.set_num_threads() when cpu_cores is given, but numba
# was never imported in this module -> NameError for FastTSMap.fit(..., cpu_cores=N). (MOCTSMap.fit is not
# affected: moc_ts_fit.py imports numba itself.)
import numba
# [SMOOTH END]

import matplotlib.pyplot as plt

import healpy as hp
from mhealpy import HealpixBase

from astropy.time import Time
import astropy.units as u
from astropy.coordinates import SkyCoord, CartesianRepresentation

from scoords import SpacecraftFrame

from cosipy import SpacecraftHistory

from .util import cart_to_polar

from .response import Response
from .effarea import EffectiveArea
from .background import Background

from .fast_norm_fit import FastNormFit as fnf

import logging
logger = logging.getLogger(__name__)


class FastTSMap():

    class Frame(Enum):
        LOCAL = 1
        GALACTIC = 2

    def __init__(self, response, eff_area = None, orientation = None):

        """
        Initialize the instance of a TS map fit.

        Parameters
        ----------
        response : FullDetectorResponse or GalacticResponse
            Detector response
        eff_area : Histogram, optional
            Separate effective area matrix (default: infer by
            projecting response)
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

        # [SMOOTH BEGIN] smooth (unbinned) response: response is a SmoothResponse (anything with
        # expected_diff_event_rate) and eff_area a SmoothEffectiveArea -> use them directly.
        # WHY: there is no response histogram to check or load; cds_axes is still set because the
        # binned-background branch of _prepare_inputs projects onto it.
        if hasattr(response, "expected_diff_event_rate"):
            if eff_area is None or not hasattr(eff_area, "expected_event_rate"):
                raise ValueError("a smooth response needs a smooth effective area (SmoothEffectiveArea)")
            self.cds_axes = ("Em", "Phi", "PsiChi")
            self._response, self._eff_area = response, eff_area
            self._fnf = fnf(max_iter=1000)
            return
        # [SMOOTH END]

        labels = response.axes.labels

        # Mapping only works with CDS's consisting of Em/Phi/PsiChi
        # (in any order). The response must map from NuLambda / Ei to
        # the CDS.

        if not all(labels[:2] == ("NuLambda", "Ei")):
            raise ValueError("Response axes must begin with (NuLambda, Ei)")

        # Extract response's CDS dimensions in order -- this must match
        # the assumed order of the code for response evaluation.
        self.cds_axes = tuple(labels[2:])
        if not np.array_equal(self.cds_axes, ("Em", "Phi", "PsiChi")):
            raise ValueError("Response CDS axes must be Em/Phi/PsiChi")

        # Load response and its effective area into memory.
        self._response, self._eff_area = self._load_response(response,
                                                             eff_area)

        self._fnf = fnf(max_iter=1000)

    def _load_response(self, response, eff_area = None):
        """
        Load instrument response into memory and convert to the elements
        needed for mapping.

        PARAMETERS
        ----------
        response : FullDetectorResponse or GalacticResponse
           instrument response on disk
        eff_area : Histogram (optional)
           separate effective area matrix

        RETURNS
        -------
        - Response object
        - EffectiveArea object

        """

        # read the response matrix into memory
        rsp = response.to_dr()

        # FIXME: for now, force these to galactic
        rsp.axes["NuLambda"].coordsys = "galactic"
        rsp.axes["PsiChi"].coordsys = "galactic"

        if eff_area is None:
            # sum over all but source and Ei dims
            # to get effective area
            eff_area = rsp.project('NuLambda', 'Ei')
        else:
            # FIXME: for now, force this to galactic
            eff_area.axes["NuLambda"].coordsys = "galactic"

        return Response(rsp), EffectiveArea(eff_area)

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

    def _fit_one_direction(self, source, orientation, bkg_drates):

        """
        Perform a TS fit of data for a single source direction

        Parameters
        ----------
        source : np.ndarray
            source direction as Cartesian 3-vector
        orientation : SpacecraftHistory
            orientation history during transient
        bkg_drates : array
            background differential rates for each event

        Returns
        -------
        result of TS fitting:
          (ts value, norm, norm_err, failed)

        """

        if self._cds_frame == FastTSMap.Frame.LOCAL:

            # determine whether source is visible in each orientation
            # time bin.  NB: to avoid SkyCoords in performance-critical
            # code, pre-convert each source to a vector in GCRS, which
            # is required by get_source_visibility.
            src_g = SkyCoord(CartesianRepresentation(*source),
                             frame="galactic")

            src_isvis = (orientation.get_source_visibility(src_g) > 0.)

            # determine whether each event is visible
            event_isvis = src_isvis[self._event_time_bins]

            # if not all events are visible...
            if not np.all(event_isvis):
                if np.any(event_isvis):
                    # trim events to just visible subset; invisible
                    # events contribute 0 to ts value
                    # [SMOOTH BEGIN] bug fix: keep ALL events' attitudes here. The per-event source
                    # directions computed from them are passed to expected_diff_event_rate() together with
                    # mask=event_isvis, and the response applies that full-length mask to the directions
                    # itself (Response.expected_diff_event_rate: source_colat[mask]). Trimming the attitudes
                    # here as well masked the directions twice: an array of n_visible directions indexed by
                    # an n_events boolean mask -> IndexError whenever the source is occulted for some but
                    # not all events. Only the directions change; bkg_drates and event_ids are still trimmed.
                    event_attitudes = self._event_attitudes
                    # [SMOOTH END]
                    bkg_drates = bkg_drates[event_isvis]
                    event_ids = self._event_ids[event_isvis]
                else:
                    # no visible events -> return 0 ts value
                    return (0., 0., 0., False)
            else:
                event_attitudes = self._event_attitudes
                event_ids = self._event_ids

            # compute local-frame source directions for each
            # orientation time bin
            ns_src_cart = np.dot(self._ns_attitudes[src_isvis], source).T
            ns_src_lon, ns_src_colat = cart_to_polar(ns_src_cart)

            # compute spectrum-averaged effective area for each time
            # step and average them using weights for each visible
            # time bin of attitude history
            n_s = np.dot(self._eff_area.expected_event_rate(ns_src_colat, ns_src_lon),
                         self._ns_weights[src_isvis])

            # compute local-frame source directions for each event
            event_src_vec = np.dot(event_attitudes, source).T
            event_src_lon, event_src_colat = cart_to_polar(event_src_vec)

        else: # galactic frame

            event_ids = self._event_ids

            # convert single source dir to scalar lon/colat
            src_lon, src_colat = cart_to_polar(source)

            # filter out any directions not within the top hemisphere --
            # these are not covered by our HEALPix grid.
            if src_colat >= 0.5*np.pi:
                return (0., 0., 0., False)

            n_s = self._eff_area.expected_event_rate(src_colat, src_lon)

            event_isvis = None  # no source occultation for galactic response

            # no source frame transformation for galactic response
            event_src_lon = src_lon
            event_src_colat = src_colat

        src_drates = self._response.expected_diff_event_rate(event_src_colat,
                                                             event_src_lon,
                                                             event_isvis)

        # Average drates for events (rings) present from each distinct photon
        # after all filtering.  This is a slightly hackful way to ensure
        # that each photon's rings contribute only one event's worth of
        # weight to the likelihood.

        _, inv, counts = np.unique(event_ids,
                                   return_inverse=True,
                                   return_counts=True)

        src_avg_drates = np.bincount(inv, weights=src_drates) / counts
        bkg_avg_drates = np.bincount(inv, weights=bkg_drates) / counts

        return self._fnf.solve(bkg_avg_drates, src_avg_drates, n_s)

    def _prepare_inputs(self, event_dict, bkg_model, spectral_flux, orientation):
        """
        Prepare the observed events and background model for ts fitting.

        Parameters
        ----------
        event_dict: dict
            Observed events for transient and background combined,
            with one array per measured dimension (Em, Phi, PsiChi)
            and one for event time.  PsiChi is a 2-row array with
            longitude and latitude of center vector.
        bkg_model : Histogram
            Model used to estimate background counts in observed data.
        spectral_flux : Histogram
            Integrated, discretized spectral flux of source vs Ei.

        Returns
        -------
        bkg_drates : array
            Background model differential rates for each event

        """

        data_type = self._response.dtype

        events = {
            "Em"  : event_dict["Em"],
            "Phi" : event_dict["Phi"],
            "PsiChi" : event_dict["PsiChi"], # needed for background
            "id" : event_dict["id"]
        }

        event_times = Time(event_dict['time'], format="unix")

        # Get the background event rate model and make
        # sure its axes order matches response's CDS axes
        # [SMOOTH BEGIN] a smooth background object (anything with diff_event_rate(), e.g.
        # smooth_background.SmoothBackground) is used as-is; a Histogram takes the original binned path.
        # WHY: lets FastTSMap run with an unbinned background density without changing the binned behaviour.
        if hasattr(bkg_model, "diff_event_rate"):
            background = bkg_model
        else:
        # [SMOOTH END]
            bkg_model = bkg_model.to_dense(copy=False).project(self.cds_axes).astype(data_type, copy=False)

            # FIXME: for now, force this to galactic
            bkg_model.axes["PsiChi"].coordsys = "galactic"

            background = Background(bkg_model)

        # Using the CDS values for each event, compute bkg_drates array
        # NB: we have to cast to restore type to that of bkg_model;
        # this should be fixed in histpy
        bkg_drates = background.diff_event_rate(events).astype(data_type)

        # For events with zero rate in background model, LLR is undefined.
        # Remove these events before proceeding.
        if np.any(bkg_drates == 0.):
            nz_mask = (bkg_drates > 0.)

            events = { d : events[d][..., nz_mask] for d in events }
            event_times = event_times[nz_mask]
            bkg_drates = bkg_drates[nz_mask]

        # use integration points corresponding to center of each Ei bin
        # NB: in future, these could be different for response and eff area
        ei_energies = spectral_flux.axes['Ei'].centers
        ei_fluxes = spectral_flux.contents.value.astype(data_type, copy=False)

        self._eff_area.prepare(ei_energies, ei_fluxes)
        self._response.prepare(ei_energies, ei_fluxes, events)

        self._event_ids = events["id"]

        if self._cds_frame == FastTSMap.Frame.LOCAL:

            # compute attitude transforms from galactic to local source
            # dirs at time of each event

            event_attitudes = orientation.interp_attitude(event_times)
            self._event_attitudes = event_attitudes.rot.inv().as_matrix()

            # compute orientation time bin into which each event falls,
            # to enable visibility masking later
            self._event_time_bins = np.digitize(event_times.unix,
                                                orientation.obstime.unix,
                                                right=False) - 1

            # compute attitude transforms for each orientation time step
            # in history of transient, along with corresponding weights
            # reflecting *relative* length of each step
            ns_attitudes = orientation.attitude[:-1] # 0th-order interpolation
            self._ns_attitudes = ns_attitudes.rot.inv().as_matrix()

            ns_ivals = (orientation.obstime[1:] - orientation.obstime[:-1]).to_value(u.s)
            ns_weights = ns_ivals / np.sum(ns_ivals)
            self._ns_weights = ns_weights.astype(data_type, copy=False)

        return bkg_drates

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


        bkg_drates = \
            self._prepare_inputs(events, bkg_model, spectral_flux, orientation)

        hypothesis_coords = self._get_hypothesis_coords(nside,
                                                        coordsys=hyp_frame)

        # [SMOOTH BEGIN] batch-evaluate all directions of this map / refinement level at once when the
        # response supports it (SmoothResponse, galactic frame); a binned Response has no precompute()
        if self._cds_frame == FastTSMap.Frame.GALACTIC and hasattr(self._response, "precompute"):
            self._response.precompute(hypothesis_coords)
        # [SMOOTH END]

        results = [
            self._fit_one_direction(source,
                                    orientation,
                                    bkg_drates)[0]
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
