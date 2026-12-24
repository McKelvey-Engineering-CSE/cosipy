# [SMOOTH BEGIN]
# Loader for the "smooth" learned models used by the unbinned NF-direct TS map:
#   response  : p(event | Ei, source direction)   -- S1 (normalizing flow) or N2 (fast normalized model)
#   background: p(event)                           -- NB (fast normalized model) or a small flow
# WHY: FastTSMap needs per-event densities at exact (unbinned) event coordinates instead of binned
# matrix lookups. The models are shipped as self-contained files (TorchScript or a pickled normflows
# module) that carry their own metadata, so NO model architecture code lives in cosipy: this module
# only loads a file, applies the stored input scaling, and converts the output to the units the
# TS map uses (per keV of E_m x per rad of phi x per sr of the cone axis -- the same units as the
# binned Background / Response differential rates).
# [SMOOTH END]

import json
import math
import numpy as np
import torch


# [SMOOTH BEGIN]
def event_features(em_kev, phi_rad, psichi_lon, psichi_lat):
    """Event variables -> model inputs x = (log10 E_m/MeV, phi, cos psi, chi).
    WHY: every smooth model (response and background) was trained on this chart of the cone axis:
    cos psi = c_z and chi = atan2(c_y, c_x) mod 2 pi is an equal-area chart, so a density per unit
    (cos psi, chi) is directly a density per steradian. Defined once so response and background agree."""
    c = np.stack([np.cos(psichi_lat) * np.cos(psichi_lon),
                  np.cos(psichi_lat) * np.sin(psichi_lon),
                  np.sin(psichi_lat)], axis=1)
    return np.column_stack([np.log10(np.asarray(em_kev, dtype=np.float64) / 1000.0),
                            np.asarray(phi_rad, dtype=np.float64),
                            np.clip(c[:, 2], -1.0, 1.0),
                            np.mod(np.arctan2(c[:, 1], c[:, 0]), 2 * np.pi)])


class SmoothModel:
    """One exported smooth model (response or background).

    log_density(x, c=None) -> log p per keV x rad x sr, one value per row
    log_density_grid(x[E], c[C]) -> [C, E] (response only): every event at every context; N2 computes
        its context-only terms once per context (the fast path for TS maps), a flow falls back to rows.
    Inputs are RAW (physical) model inputs: x from event_features(), c = (log10 Ei/MeV, s_x, s_y, s_z).
    """

    def __init__(self, path, device="cpu", rows_per_call=262144):
        self.device = device
        self.rows_per_call = int(rows_per_call)   # WHY: bounds GPU/CPU memory per call
        # WHY two formats: TorchScript (N2, NB: our own classes, compiled so no code is needed) or a
        # pickled normflows module (S1, bkg_flow: pure normflows, loads with cosipy's normflows dependency).
        try:
            extra = {"meta.json": ""}
            self.model = torch.jit.load(str(path), _extra_files=extra, map_location=device)
            self.meta = json.loads(extra["meta.json"])
        except RuntimeError:
            d = torch.load(path, map_location=device, weights_only=False)   # trusted file only (pickle)
            self.model, self.meta = d["model"], d["meta"]
        self.model = self.model.to(device).eval()
        self.kind = self.meta["kind"]                  # "response" | "background"
        self.is_script = self.meta["format"] == "torchscript"
        # WHY float64: inputs are standardized in float64 and only then cast to float32, exactly as during
        # training and export; standardizing in float32 changes the inputs by ~1e-7, which the steep ring
        # densities of a flow amplify to ~1e-3 in log p.
        t = lambda k: np.asarray(self.meta[k], dtype=np.float64)
        self.x_mean, self.x_scale = t("x_mean"), t("x_scale")
        if self.kind == "response":
            self.y_mean, self.y_scale = t("y_mean"), t("y_scale")
        # WHY: the models return log density per unit STANDARDIZED x; subtracting sum(log x_scale)
        # gives per dex E_m x rad phi x sr.
        self.log_scale_sum = float(np.log(np.asarray(self.meta["x_scale"])).sum())

    def _per_kev(self, x_raw):
        # WHY: the TS map works per keV of E_m (like the binned models); dE_m/d(log10 E_m) = E_m ln 10
        return np.log(10.0 ** (x_raw[:, 0] + 3.0) * math.log(10.0))

    def _std(self, a, mean, scale):
        return torch.as_tensor((np.asarray(a, dtype=np.float64) - mean) / scale, dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def _raw_logp(self, xs, cs):
        """log p per unit standardized x for standardized inputs, chunked."""
        out = []
        for i in range(0, len(xs), self.rows_per_call):
            x = xs[i:i + self.rows_per_call]
            if self.kind == "response":
                c = cs[i:i + self.rows_per_call]
                out.append(self.model(x, c) if self.is_script else self.model.log_prob(x, context=c))
            elif self.is_script:
                out.append(self.model(x))
            else:   # unconditional flow trained with one constant zero context channel
                out.append(self.model.log_prob(x, context=torch.zeros(len(x), self.meta["dummy_context_channels"],
                                                                      device=self.device)))
        return torch.cat(out).double().cpu().numpy()

    def log_density(self, x_raw, c_raw=None):
        xs = self._std(x_raw, self.x_mean, self.x_scale)
        cs = None if c_raw is None else self._std(c_raw, self.y_mean, self.y_scale)
        return self._raw_logp(xs, cs) - self.log_scale_sum - self._per_kev(x_raw)

    @torch.no_grad()
    def log_density_grid(self, x_raw, c_raw):
        """[C, E]: every event (E rows of x_raw) at every context (C rows of c_raw)."""
        assert self.kind == "response"
        xs = self._std(x_raw, self.x_mean, self.x_scale)
        cs = self._std(c_raw, self.y_mean, self.y_scale)
        E = len(xs)
        if self.is_script:   # N2: batched path, context terms once per context
            lp = self.model.log_prob_grid(xs, cs).double().cpu().numpy()
        else:                # flow: no shared terms, evaluate rows
            lp = self._raw_logp(xs.repeat(len(cs), 1), cs.repeat_interleave(E, 0)).reshape(len(cs), E)
        return lp - self.log_scale_sum - self._per_kev(x_raw)[None, :]
# [SMOOTH END]
