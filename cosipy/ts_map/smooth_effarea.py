# [SMOOTH BEGIN]
# Smooth effective area for the unbinned NF-direct TS map. Drop-in replacement for effarea.EffectiveArea
# (same prepare() / expected_event_rate() interface), but the area is a continuous function of the source
# direction and energy: cosipy's own spherical-harmonic x log-energy-polynomial model
# (response.ml.NFResponseModels.UnpolarizedAreaSphericalHarmonicsExpansion) with fitted coefficients.
# WHY: the binned area table is piecewise-bilinear over nside-8 source pixels and constant inside each Ei bin;
# with 50 Ei points (5 per bin) and a continuous response density, the area must also be evaluated at the
# exact (direction, Ei) -- otherwise n_s and S_e see the bin structure again. It is also what the response
# class uses inside S_e, so both use the same area.
# [SMOOTH END]

import numpy as np
import torch
import astropy.units as u

from .util import interp_weights_hp


# [SMOOTH BEGIN]
def load_area_model(path, device="cpu"):
    """cosipy's area model from a file holding {"area_input": {lmax, poly_degree, poly_coeffs}}.
    WHY with_ml: cosipy's [ml] check also requires torch_geometric, which this model does not use."""
    import cosipy
    cosipy.with_ml = True
    from cosipy.response.ml.NFResponseModels import UnpolarizedAreaSphericalHarmonicsExpansion
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return UnpolarizedAreaSphericalHarmonicsExpansion(ck["area_input"], device, 500_000, None)


class SmoothEffectiveArea:
    """n_s(s) = sum_k f_k A(s, Ei_k) G(s, Ei_k)

    A  smooth area [cm^2] at the exact source direction and Ei point
    G  optional in-grid fraction (Histogram over (NuLambda, Ei), e.g. the probability-only response matrix
       projected on those axes), interpolated over the source pixels and taken at the Ei bin containing Ei_k.
       Default None -> G = 1.

    [SMOOTH] WHY G exists at all, and why the smooth chain does not need it:
      * For a BINNED response matrix, n_s must count only the events that land inside the matrix's
        measured-variable grid (its E_m, phi and PsiChi bins). The golden setup does this with
        n_s = area x G, where G(s, Ei) is the fraction of the binned response's probability inside that grid
        (what FastTSMap's EffectiveArea gets by projecting the response matrix).
      * When the smooth area was first tested (aeff_sph, nf_full_chain), only the AREA was replaced and the
        golden n_s recipe was otherwise kept, to change one thing at a time. G was therefore read from the
        existing probability-only golden matrix (response_prob.h5, binned from the golden 8B samples). No new
        grid was generated: it was borrowed from golden. All "best setup" results since (diagnosis, fast
        models, full-sky maps) inherited it.
      * The NF-direct chain does not need it: the smooth response models are normalized over the full
        physical domain (E_m over the data range, phi in [0, pi], the whole sphere for the cone axis; N2
        integrates to 1 there, S1 to 0.9996), so their "in-domain fraction" is ~1 by construction. Measured
        on one burst over 350 directions incl. the horizon: G lowers the flux-weighted n_s by 0.13% (median),
        0.19% at most, even though the per-bin G reaches 0.92 near the horizon. Use ingrid=None (default)
        for a fully matrix-free map; pass G only to reproduce the earlier best-setup numbers exactly.
      * Not to be confused with a SELECTION EFFICIENCY: if events are cut to a narrower region than the
        models' domain (an E_m range, ARM or field-of-view cut, a phi limit), n_s should include the fraction
        of the response density passing the cut. For NF models that is an integral of the density over the
        selected region, not a matrix grid; it is not implemented here.
    """

    def __init__(self, area_file, ingrid=None, device="cpu"):
        self.model = load_area_model(area_file, device)
        self.ingrid = ingrid
        # cached by prepare()
        self.ei_kev = None
        self.ei_fluxes = None
        self.ingrid_ei_bin = None

    @property
    def dtype(self):
        return np.float32

    def prepare(self, ei_energies, ei_fluxes):
        """Store the Ei points [keV] and flux weights, as EffectiveArea.prepare()."""
        self.ei_kev = np.asarray(ei_energies.to_value(u.keV), dtype=np.float64)
        self.ei_fluxes = np.asarray(ei_fluxes, dtype=np.float64)
        if self.ingrid is not None:
            # WHY: G is binned in Ei; each Ei point uses the bin that contains it
            edges = self.ingrid.axes["Ei"].edges.to_value(u.keV)
            self.ingrid_ei_bin = np.clip(np.searchsorted(edges, self.ei_kev, side="right") - 1, 0, len(edges) - 2)

    def area(self, source_colat, source_lon):
        """[n_dir, n_Ei] smooth area [cm^2] at each direction and Ei point (also used by the response)."""
        colat = np.atleast_1d(np.asarray(source_colat, dtype=np.float64))
        lon = np.atleast_1d(np.asarray(source_lon, dtype=np.float64))
        n, k = len(colat), len(self.ei_kev)
        t = lambda a: torch.as_tensor(a).float()
        a = self.model.evaluate_effective_area(t(np.repeat(lon, k)), t(np.repeat(colat, k)), t(np.tile(self.ei_kev, n)))
        return a.double().cpu().numpy().reshape(n, k)

    def _ingrid_at(self, colat, lon):
        """[n_dir, n_Ei] in-grid fraction, or ones."""
        if self.ingrid is None:
            return 1.0
        bins, w = interp_weights_hp(self.ingrid.axes["NuLambda"], colat, lon, lonlat=False)
        G = self.ingrid.contents.value
        return np.einsum("nk,nki->ni", np.asarray(w, dtype=np.float64), G[np.asarray(bins, dtype=int)])[:, self.ingrid_ei_bin]

    def expected_event_rate(self, source_colat, source_lon):
        """Flux-weighted n_s per source direction; scalar if one direction (as EffectiveArea)."""
        is_scalar = np.isscalar(source_colat)
        colat = np.atleast_1d(source_colat); lon = np.atleast_1d(source_lon)
        rates = (self.area(colat, lon) * self._ingrid_at(colat, lon) * self.ei_fluxes[None, :]).sum(1)
        return rates[0] if is_scalar else rates
# [SMOOTH END]
