from astropy.coordinates import SkyCoord

from histpy import Histogram

from .util import (
    get_cds_volume_abs
)

class Background:

    def __init__(self, background : Histogram):

        self.axes = background.axes

        self._bkg = background.copy()

        # Divide each entry of bkg by its CDS voxel volume to obtain
        # differential effective area.
        self._bkg /= get_cds_volume_abs(self._bkg.axes)

    @property
    def dtype(self):
        return self._bkg.dtype

    def diff_event_rate(self, events):
        """
        Compute differential backgrund rates for one or more events.

        PARAMETERS
        ----------
        events : dict
           Per-event CDS parameters (Em, Phi, PsiChi).
           PsiChi stores lon and lat (degrees)

        RETURNS
        -------
        array of differential rates per event

        """

        ev_Em  = events["Em"]
        ev_Phi = events["Phi"]
        ev_lon, ev_lat = events["PsiChi"]

        # NB: this assumes the background's axes are stored in the
        # order (Em, Phi, PsiChi)
        events = (ev_Em, ev_Phi,
                  SkyCoord(b = ev_lat, l = ev_lon, frame = "galactic"))

        return self._bkg.interp(events)
