# [SMOOTH BEGIN]
# Smooth background for the unbinned NF-direct TS map. Drop-in replacement for background.Background
# (same diff_event_rate(events) interface): B_e = rate * p_bkg(E_m, phi, PsiChi), per keV x rad x sr,
# with p_bkg an exported smooth background model (NB, or a small flow) evaluated at the event's EXACT
# coordinates (SmoothModel).
# WHY: the binned Background looks each event up in a background matrix (bins in E_m, phi, PsiChi);
# here nothing is binned. The units are the same as Background's, so FastNormFit and the ring averaging
# are unchanged. Compared on the 36 test bursts' background events: NB agrees with the previous
# R0-sized background flow within +-20% for 68% of events (median ratio 0.99), at ~300x less cost.
# [SMOOTH END]

import copy
import numpy as np
import astropy.units as u

from .smooth_models import SmoothModel, event_features


# [SMOOTH BEGIN]
class SmoothBackground:
    def __init__(self, model_file, rate=1.0, device="cpu"):
        """model_file: exported background artifact (NB.pt or bkg_flow.pt); rate: background rate
        multiplier (the burst's bg_prior)."""
        self.model = SmoothModel(model_file, device=device)
        assert self.model.kind == "background"
        self.rate = float(rate)

    @property
    def dtype(self):
        return np.float64

    def __mul__(self, rate):
        """WHY: drivers pass the binned background as `bkg_model * rate`; supporting the same
        expression lets them pass a SmoothBackground without changes. Returns a scaled copy that
        shares the loaded model."""
        out = copy.copy(self)
        out.rate = self.rate * float(rate)
        return out

    __rmul__ = __mul__

    def diff_event_rate(self, events):
        """B_e for every event (same contract as Background.diff_event_rate)."""
        lon, lat = events["PsiChi"]
        x = event_features(events["Em"].to_value(u.keV), events["Phi"].to_value(u.rad),
                           lon.to_value(u.rad), lat.to_value(u.rad))
        return self.rate * np.exp(self.model.log_density(x))
# [SMOOTH END]
