# [SMOOTH BEGIN]
# Unbinned NF-direct response for FastTSMap. Drop-in replacement for response.Response (same prepare() /
# expected_diff_event_rate() interface). For every event e and source direction s:
#     S_e(s) = sum_k f_k * A(s, Ei_k) * p(e | Ei_k, s)
#   p    smooth response density per keV x rad x sr at the event's EXACT (E_m, phi, PsiChi)  (SmoothModel: N2 or S1)
#   A    smooth effective area [cm^2] at the exact (s, Ei_k)                                  (SmoothEffectiveArea)
#   f_k  flux weight of Ei point k (the Ei points and weights FastTSMap passes to prepare(); now 50 points)
# WHY: the binned Response interpolates a matrix between bin centres in every variable; here nothing is
# binned. Units match Response (differential effective area x flux, per keV x rad x sr), so the background,
# FastNormFit and the ring averaging in FastTSMap are unchanged.
# [SMOOTH END]

import numpy as np
import astropy.units as u

from .smooth_models import SmoothModel, event_features


# [SMOOTH BEGIN]
class SmoothResponse:
    def __init__(self, model_file, eff_area, device="cpu", rows_per_call=262144):
        """model_file: exported response artifact (N2.pt or S1.pt).
        eff_area: the SmoothEffectiveArea used for n_s.
        WHY share it: S_e and n_s must use the SAME area, otherwise the
        source rate and the expected count would disagree."""
        self.model = SmoothModel(model_file, device=device, rows_per_call=rows_per_call)
        assert self.model.kind == "response"
        self.eff_area = eff_area
        self.events = None
        self._cache = {}   # [SMOOTH] S_e per direction from precompute() (galactic-frame batching)

    @property
    def dtype(self):
        # WHY float64: FastTSMap casts the background rates to this dtype; the rates span many decades
        return np.float64

    def prepare(self, ei_energies, ei_fluxes, events):
        """Store the Ei points / weights and compute the events' model inputs ONCE
        (they do not depend on the source direction)."""
        self.ei_kev = np.asarray(ei_energies.to_value(u.keV), dtype=np.float64)
        self.ei_fluxes = np.asarray(ei_fluxes, dtype=np.float64)
        # WHY the check: A(s, Ei_k) comes from eff_area, which FastTSMap prepares first with the same points
        assert self.eff_area.ei_kev is not None and np.allclose(self.eff_area.ei_kev, self.ei_kev)
        lon, lat = events["PsiChi"]
        self.x = event_features(events["Em"].to_value(u.keV), events["Phi"].to_value(u.rad),
                                lon.to_value(u.rad), lat.to_value(u.rad))
        self.log10_ei_mev = np.log10(self.ei_kev / 1000.0)
        self.events = events
        self._cache = {}   # [SMOOTH] a new burst invalidates cached rates

    @staticmethod
    def _unit(colat, lon):
        return np.stack([np.sin(colat) * np.cos(lon), np.sin(colat) * np.sin(lon), np.cos(colat)], axis=-1)

    def expected_diff_event_rate(self, source_colat, source_lon, mask=None):
        """S_e per event (same contract as Response.expected_diff_event_rate)."""
        assert self.events is not None
        x = self.x if mask is None else self.x[mask]
        K = len(self.ei_kev)

        if np.isscalar(source_colat):
            # [SMOOTH] batched rates from precompute(), if this direction was precomputed (identical values)
            if mask is None and (k := self._key(source_colat, source_lon)) in self._cache:
                return self._cache[k]
            # galactic frame: ONE direction for all events -> the K contexts (Ei_k, s) are shared by every event,
            # so use the batched grid evaluation (N2 computes its context terms once per context)
            s = self._unit(source_colat, source_lon)
            ctx = np.column_stack([self.log10_ei_mev, np.repeat(s[None, :], K, 0)])                  # [K, 4]
            dens = np.exp(self.model.log_density_grid(x, ctx))                                       # [K, E]
            w = self.eff_area.area(source_colat, source_lon)[0] * self.ei_fluxes                     # [K]
            return w @ dens                                                                          # [E]

        # local frame: one source direction PER EVENT -> contexts differ per event, evaluate (event, Ei_k) rows
        colat, lon = np.asarray(source_colat), np.asarray(source_lon)
        if mask is not None and len(colat) == len(mask):
            colat, lon = colat[mask], lon[mask]      # WHY: accept per-event directions given masked or unmasked
        E = len(x)
        s = self._unit(colat, lon)                                                                    # [E, 3]
        ctx = np.column_stack([np.tile(self.log10_ei_mev, E), np.repeat(s, K, 0)])                    # [E*K, 4]
        dens = np.exp(self.model.log_density(np.repeat(x, K, 0), ctx)).reshape(E, K)
        w = self.eff_area.area(colat, lon) * self.ei_fluxes[None, :]                                  # [E, K]
        rates = (w * dens).sum(1)
        # WHY: the models were trained on sources above the instrument horizon (s_z > 0); a source below it is
        # outside their domain, so it contributes no source rate (as FastTSMap skips colat >= pi/2 in the
        # galactic frame)
        rates[colat >= 0.5 * np.pi] = 0.0
        return rates

    # [SMOOTH BEGIN] batching (galactic frame)
    # WHY: FastTSMap fits directions one at a time, so each direction is one small model call (K Ei contexts
    # x E events). The per-call fixed cost (Python, many small kernel launches) is repeated for every direction
    # (~24,600 for a full-sky nside-64 map). precompute() evaluates MANY directions per model call and caches S_e
    # per direction; expected_diff_event_rate() then just looks it up. Only the galactic frame can do this: there
    # one direction applies to all events, while in the local frame every event has its own direction.

    def precompute(self, source_vectors, max_densities=4_000_000):
        """Compute and cache S_e for every direction in source_vectors [N, 3] (unit vectors).
        max_densities bounds the densities evaluated per model call (memory; ~3.6 KB each for N2)."""
        from .util import cart_to_polar
        v = np.asarray(source_vectors, dtype=np.float64)
        lon, colat = cart_to_polar(v.T)                     # the same conversion FastTSMap uses per direction
        up = colat < 0.5 * np.pi                            # FastTSMap skips directions below the horizon
        K, E = len(self.ei_kev), len(self.x)
        step = max(1, int(max_densities) // (K * E))
        self._cache = {}
        idx = np.flatnonzero(up)
        for i in range(0, len(idx), step):
            j = idx[i:i + step]; nd = len(j)
            ctx = np.concatenate([np.repeat(self.log10_ei_mev[None, :, None], nd, 0),
                                  np.repeat(v[j, None, :], K, 1)], axis=2).reshape(-1, 4)      # [nd*K, 4]
            dens = np.exp(self.model.log_density_grid(self.x, ctx)).reshape(nd, K, E)
            w = self.eff_area.area(colat[j], lon[j]) * self.ei_fluxes[None, :]                   # [nd, K]
            S = np.einsum("dk,dke->de", w, dens)
            for d, row in zip(j, S):
                self._cache[self._key(colat[d], lon[d])] = row

    @staticmethod
    def _key(colat, lon):
        # WHY rounded: the cache is filled from a vectorized angle conversion and looked up with FastTSMap's
        # per-direction (scalar) conversion; the two can differ in the last bit, so match to 1e-10 rad
        return (round(float(colat), 10), round(float(lon), 10))
    # [SMOOTH END]
# [SMOOTH END]
