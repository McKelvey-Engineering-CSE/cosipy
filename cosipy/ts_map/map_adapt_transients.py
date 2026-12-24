#
# USAGE:
# map_adapt_transients <burst_path> <length-method> <output_path>
#
#  burst_path : where to read burst data from
#  length_method : method to determine the length of each burst
#     Options include
#       gt         -- use the ground truth burst length
#       nodeadline -- guess based on how high the event count is
#                     above the background mean every second
#       <number>   -- use utility-based estimation with a deadline of
#                      <number> seconds
#  output_path : where to write output maps (if any are being written)
#
# [SMOOTH BEGIN] optional flags for the unbinned NF-direct ("smooth") mapping path:
#   --smooth-response FILE   exported response model (N2.pt or S1.pt); enables the smooth path
#   --smooth-bkg FILE        exported background model (NB.pt or bkg_flow.pt)
#   --aeff-sph FILE          smooth effective-area coefficients (cosipy spherical-harmonic area model)
#   --device DEV             torch device for the smooth models (default cpu; e.g. cuda)
#   --spectrum split|hist    Ei flux weights: 'split' = 10-bin E_m counts repeated over the 5 sub-bins
#                            (upstream default); 'hist' = 50-bin E_m histogram (used in the smooth-model tests)
# WHY flags: the binned path and its positional usage stay exactly as before; the smooth path is opt-in.
# [SMOOTH END]

from pathlib import Path
import time
import sys

import numpy as np
from scipy.stats import chi2

from astropy.table import Table
import astropy.units as u

import mhealpy as hp

import h5py as h5
import hdf5plugin # for compressed response

from histpy import Histogram, Axis

from cosipy import FastTSMap, MOCTSMap
from cosipy.response import GalacticResponse
from cosipy.response.functions import get_integrated_spectral_model

from cosipy.ts_map.read_dc3_data import (
    read_transient_params,
    read_unbinned_events,
    combine_unbinned_events,
)

from cosipy.ts_map.mapping_time import choose_mapping_start_time

from sphdist import moc_expected_angdist

###################################
# CONFIG

model_dir = Path("/project/cassini/adapt_grbs")

bkg_model_path = model_dir / "adapt_bkg_model.h5"

response_path = model_dir / "adapt_response_w_area.h5"

eff_area_path = model_dir / "adapt_eff_area.h5"

# draw a sample of this size from the source set
# set to None to use entire source set
#SAMPLE_SIZE = 10000
SAMPLE_SIZE = None

# number of CPU cores to use in mapping
NUM_CPUS = 8

# max resolution of map
MAP_NSIDE = 64

# seed for Numpy randomization
RANDOM_SEED = 1957

# time resolution to use for endpoint detection estimation
ENDPOINT_RESOLUTION = 1

# produce an image for each map
GEN_MAP_IMAGE = False

# produce a data file for each map
GEN_MAP_DATA = False

# We run a few warmup iterations to make sure the JIT runs and avoid
# other startup transients.  This should always be at least 1 but
# should be a bit more to get timings to stabilize.
N_WARMUP = 3

###################################

def moc_llr_to_prob(llrs, uniq_pix):

    # Let i* be the ML pixel. We want to compute
    # Pr(src in i | data) for each pixel i.
    #
    # We get LLR(i) =
    #  log( Pr(data | src in i) / Pr(data | bg) )
    #
    # So we can compute
    #
    # Pr(src in i | data)
    #   propto Pr(data | src in i) * Pr(src in i)
    #   propto exp(LLR(i)) * Pr(src in i)
    #   propto exp(LLR(i) - LLR(i*)) * Pr(src in i)
    #
    # and we can normalize the last term to sum to over all pixels.
    # The -LLR(i*) prevents us from working with very small numbers.

    max_llr = np.max(llrs)
    scaled_likelihood = np.exp(llrs - max_llr)

    # prior Pr(src in i) is proportional to the fraction
    # of the sphere occupied by pixel i.  In a multires
    # map, these priors need not be the same for all pixels!
    prior_prob = 1. / hp.nside2npix(hp.uniq2nside(uniq_pix))

    probs = scaled_likelihood * prior_prob
    probs /= np.sum(probs) # normalize to sum to 1

    return probs

def save_moc_map(llrs, uniq_pix, out_nside,
                 true_src_loc, n_src_events, n_bkg_events,
                 save_name, save_dir):

    probs = moc_llr_to_prob(llrs, uniq_pix)

    # Save only the 99.9% confidence region, i.e.,
    # all pixels whose llr score is no more than
    # max_diff below the max llr
    max_diff = chi2.ppf(0.999, df=2)
    save_mask = (llrs >= np.max(llrs) - max_diff)

    uniq_pix = uniq_pix[save_mask]
    probs    = probs[save_mask]

    # Expand each multiresolution pixel to the maximum
    # nside.  Divide the probability equally among all
    # higher-level pixels expanded from a lower-level one.
    los, his = hp.uniq2range(out_nside, uniq_pix)
    allpix = []
    allprobs = []
    for lo, hi, p in zip(los, his, probs):
        npix = hi - lo
        pnew = p / npix
        allpix.append(np.arange(lo, hi, dtype=int))
        allprobs.append(np.full(npix, pnew))
    pix = np.concatenate(allpix)
    probs = np.concatenate(allprobs)

    lons, lats = hp.pix2ang(out_nside, pix, nest=True, lonlat=True)

    with h5.File(save_dir / (save_name + ".h5"), "w") as f:
        f.attrs["source"] = np.array([true_src_loc.b.deg, true_src_loc.l.deg],
                                     dtype=np.float32)
        f.attrs["n_src_events"] = n_src_events
        f.attrs["n_bkg_events"] = n_bkg_events

        f.create_dataset("pixel",       data=pix,
                         dtype=np.int32,
                         compression=hdf5plugin.Bitshuffle())
        f.create_dataset("latitude",    data=lats,
                         dtype=np.float32,
                         compression=hdf5plugin.Bitshuffle())
        f.create_dataset("longitude",   data=lons,
                         dtype=np.float32,
                         compression=hdf5plugin.Bitshuffle())
        f.create_dataset("probability", data=probs,
                         dtype=np.float32,
                         compression=hdf5plugin.Bitshuffle())


def angular_error(nside, ml_pix, true_src_loc):

    ml_center = np.array(hp.pix2vec(ipix=ml_pix, nside=nside, nest=True))
    src_loc   = true_src_loc.cartesian.xyz.value # unit vector

    best_src_dist = np.rad2deg(np.arccos(np.dot(ml_center, src_loc)))

    return best_src_dist

def moc_angular_error(ml_pix, true_src_loc):

    ml_nside, ml_nest = hp.uniq2nest(ml_pix)

    ml_center = np.array(hp.pix2vec(ipix=ml_nest, nside=ml_nside, nest=True))
    src_loc   = true_src_loc.cartesian.xyz.value # unit vector

    best_src_dist = np.rad2deg(np.arccos(np.dot(ml_center, src_loc)))

    return best_src_dist

def get_bkg_prior_rate(bkg_path):
    with h5.File(bkg_path, "r") as f:
        return f.attrs["bg_prior"]

###############################################################

np.random.seed(RANDOM_SEED)

# [SMOOTH BEGIN] parse the optional smooth-path flags and remove them from sys.argv, so the positional
# arguments below are read exactly as before
import argparse
_smooth_parser = argparse.ArgumentParser(add_help=False)
_smooth_parser.add_argument("--smooth-response", default=None)
_smooth_parser.add_argument("--smooth-bkg", default=None)
_smooth_parser.add_argument("--aeff-sph", default=None)
_smooth_parser.add_argument("--device", default="cpu")
_smooth_parser.add_argument("--spectrum", choices=("split", "hist"), default="split")
SMOOTH, _positional = _smooth_parser.parse_known_args()
sys.argv = [sys.argv[0]] + _positional
USE_SMOOTH = SMOOTH.smooth_response is not None
if USE_SMOOTH and (SMOOTH.smooth_bkg is None or SMOOTH.aeff_sph is None):
    print("ERROR: --smooth-response also needs --smooth-bkg and --aeff-sph", file=sys.stderr)
    exit(1)
# [SMOOTH END]

transient_path = Path(sys.argv[1])

ed = sys.argv[2]
if ed == "gt":
    # use "cheating" burst endpoint detection (ground truth)
    # rather than estimating
    ENDPOINT_CHEAT = True
else:
    ENDPOINT_CHEAT = False
    if ed == "nodeadline":
        ENDPOINT_DEADLINE = None
    else:
        # overall deadline to use for endpoint detection estimation
        ENDPOINT_DEADLINE = float(ed)

if GEN_MAP_IMAGE or GEN_MAP_DATA:
    output_dir = Path(sys.argv[3])
    output_path = output_dir
    output_path.mkdir(parents=True, exist_ok=True)
else:
    print("WARNING: map and image output disabled!", file=sys.stderr)

sources = list(transient_path.glob("adapt_*_source.h5"))
if len(sources) == 0:
    print(f"ERROR: no sources read from {transient_path}", file=sys.stderr)
    exit(1)
else:
    print(f"Found {len(sources)} sources at {transient_path}", file=sys.stderr)

if SAMPLE_SIZE is not None:
    if SAMPLE_SIZE >= len(sources):
        print(f"WARNING: sample size {SAMPLE_SIZE} >= {len(sources)}; using all sources", file=sys.stderr)
    else:
        sources = [sources[i]
                   for i in np.random.choice(len(sources),
                                             size=SAMPLE_SIZE,
                                             replace=False)]
sources.sort()

if N_WARMUP < 1:
    print(f"WARNING: no warm-up iterations; times will be inaccurate", file=sys.stderr)

sources = [sources[0]]*N_WARMUP + sources

# [SMOOTH BEGIN] smooth path: response, effective area and background are smooth learned models
# (FastTSMap/MOCTSMap accept these objects through the [SMOOTH] hooks in fast_ts_fit.py); the golden
# Ei bin edges (10 log bins, 100 keV - 10 MeV) are still needed for the 'split' spectrum weights.
if USE_SMOOTH:
    from cosipy.ts_map.smooth_effarea import SmoothEffectiveArea
    from cosipy.ts_map.smooth_response import SmoothResponse
    from cosipy.ts_map.smooth_background import SmoothBackground

    print("Loading smooth response, effective area and background models...", file=sys.stderr)
    eff_area = SmoothEffectiveArea(SMOOTH.aeff_sph, device=SMOOTH.device)
    response = SmoothResponse(SMOOTH.smooth_response, eff_area, device=SMOOTH.device)
    bkg_model = SmoothBackground(SMOOTH.smooth_bkg, device=SMOOTH.device)
    ei_bin_edges = 10**np.linspace(2, 4, num=10+1) * u.keV
else:
# [SMOOTH END]
    print("Opening detector response and background model...", file=sys.stderr)
    response = GalacticResponse.open(response_path, dtype=np.float32)

    eff_area = Histogram.open(eff_area_path).project(("NuLambda", "Ei"))

    bkg_model = Histogram.open(bkg_model_path).project(("Em", "Phi", "PsiChi"))

    ei_bin_edges = response.axes["Ei"].edges   # [SMOOTH] named, so the spectrum code below serves both paths


# create mapping object
mapper = MOCTSMap(response, eff_area = eff_area, orientation = None)

moc_strategy = \
    MOCTSMap.PaddingStrategy(
        MOCTSMap.ContainmentStrategy(0.999)
    )

print("fluence,length,alt,az,transient_id,est_length,n_src,n_bkg,alt_ml,az_ml,err,exp_angdist,conf,wait_time,mapping_time", flush=True)

results = []
for i, signal_path in enumerate(sources):

    # extract source info from name
    # expected name: adapt_p{polar}_a{azimuthal}_{inst}_...
    fields = signal_path.name.split("_")
    inst = fields[3]

    prefix = "_".join(fields[:4])
    params_path = transient_path / f"{prefix}_params.txt"

    # WARNING: do not use any of these values (except maybe ts)
    # in mapping! Doing so is "cheating"
    _, true_src_loc, (ts, true_te), fluence = \
        read_transient_params(params_path)

    background_path = transient_path / f"{prefix}_background.h5"

    # get estimate of background rate from prior data
    bkg_rate = get_bkg_prior_rate(background_path)

    # scale background model to estimated rate
    bkg_model_scaled = bkg_model * bkg_rate

    # retrieve and combine the unbinned events
    signal_events = read_unbinned_events(signal_path)
    bkg_events = read_unbinned_events(background_path)
    events = combine_unbinned_events(signal_events, bkg_events)

    # we leave compute time to determine te outside our timing
    # region, assuming that cost to determine it is negligible
    # compared to the wait time we incur before we choose it

    if ENDPOINT_CHEAT:
        # CHEAT: keep only events during the transient
        te = true_te
        wait_time = te - ts # wait until the burst ends to map it
    else:
        te, wait_time = choose_mapping_start_time(events, ts, bkg_rate,
                                                  ENDPOINT_DEADLINE,
                                                  ENDPOINT_RESOLUTION)

    # keep only events occurring before te
    e_end = np.searchsorted(events["time"].value, te, side='right')
    for key in events:
        events[key] = events[key][..., :e_end]

    timer_start = time.time()

    # compute (rough!) Ei spectral flux approximation as a histogram of the
    # Em values in the observed events
    bin_edges = 10**np.linspace(2, 4, num=50+1)* u.keV

    #spectral_flux, _ = np.histogram(events["Em"],
    #                                bins = bin_edges) # response.axes["Ei"].edges)
    # [SMOOTH BEGIN] Ei flux weights: 'split' (default, as before) or 'hist' (50-bin E_m histogram,
    # used in the smooth-model tests); ei_bin_edges replaces response.axes["Ei"].edges, which a smooth
    # response does not have
    if SMOOTH.spectrum == "hist":
        spectral_flux, _ = np.histogram(events["Em"], bins = bin_edges)
    else:
        spectral_flux0, _ = np.histogram(events["Em"],
                                         bins = ei_bin_edges)
        spectral_flux = np.repeat(spectral_flux0, 5)
    # [SMOOTH END]

    ax = Axis(bin_edges, label="Ei", scale="log", unit=u.keV)
    spectral_flux = Histogram(ax, # response.axes["Ei"],
                              spectral_flux,
                              unit=1/(u.s * u.cm**2),
                              dtype=np.float32)

    #m_llrs = mapper.fit(ts, te, events, bkg_model_scaled,
    #                    spectral_flux,
    #                    nside = MAP_NSIDE,
    #                    cpu_cores = NUM_CPUS,
    #m_pix = hp.nest2uniq(nside=MAP_NSIDE,
    #                     ipix=np.arange(len(m_llrs), dtype=int))

    m_llrs, m_pix = mapper.fit(ts, te, events, bkg_model_scaled,
                               spectral_flux,
                               max_nside = MAP_NSIDE,
                               strategy = moc_strategy,
                               cpu_cores = NUM_CPUS)
    timer_end = time.time()

    mapping_time = timer_end - timer_start

    if i >= N_WARMUP:

        # deduce actual numbers of signal and bg events in transient
        # -- requires knowledge of at least one of signal, bg labels
        src_mask = (signal_events["time"] <= te * u.s)
        n_src = np.count_nonzero(src_mask)
        n_bkg = len(events["time"]) - n_src

        if GEN_MAP_IMAGE:
            mapper.plot_ts(m_llrs, m_pix,
                           skycoord = true_src_loc,
                           grid_lines = True,
                           plot_zenith = False,
                           dpi = 300,
                           save_plot = True,
                           save_dir = output_path,
                           save_name = f"{prefix}_map.png")

        if GEN_MAP_DATA:
            save_moc_map(m_llrs, m_pix,
                         out_nside = 64,
                         true_src_loc = true_src_loc,
                         n_src_events = n_src,
                         n_bkg_events = n_bkg,
                         save_dir = output_path,
            save_name = f"{prefix}_map")

        # maximum likelihood pixel and LLR
        ml_idx = np.argmax(m_llrs)
        ml_pix = m_pix[ml_idx]
        ml_llr = m_llrs[ml_idx]

        # source pixel and LLR
        b = hp.HealpixBase(uniq=m_pix, scheme="NUNIQ", coordsys="G")
        src_pix = b.vec2pix(*true_src_loc.cartesian.xyz.value)
        src_llr = m_llrs[src_pix]

        # angular distance from ML pixel center to true source
        err = moc_angular_error(ml_pix, true_src_loc)

        # expected angular distance from *all* pixels to true source
        m_probs = moc_llr_to_prob(m_llrs, m_pix)
        exp_angdist = moc_expected_angdist(np.pi/2 - true_src_loc.b.rad, # src colatitude
                                           true_src_loc.l.rad,           # src longitude
                                           m_pix, m_probs)
        exp_angdist = np.rad2deg(exp_angdist)

        # confidence (containment) score of source pixel
        conf = chi2.cdf(np.max(m_llrs) - src_llr, df=2)

        ml_az, ml_alt = b.pix2ang(ml_idx, lonlat=True)
        true_alt = true_src_loc.b.deg
        true_az  = true_src_loc.l.deg

        print(f"{fluence:.3f},{(true_te - ts):.3f},{true_alt:.3f},{true_az:.3f},{inst},{(te - ts):.1f},{n_src},{n_bkg},{ml_alt:.3f},{ml_az:.3f},{err:.3f},{exp_angdist:.3f},{conf:.4f},{wait_time:.3f},{mapping_time:.3f}", flush=True)
