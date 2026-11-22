from functools import reduce

import numpy as np

from histpy import Histogram, Axes, HealpixAxis

def interp_weights(ax, vals):

    bins, weights = ax.interp_weights(vals)

    # FIXME: make weights match dtype of response
    bins    = np.ascontiguousarray(bins.T, dtype=np.uint64)
    weights = np.ascontiguousarray(weights.T, dtype=np.float32)

    return bins, weights


def interp_weights_hp(hpax, theta, phi, lonlat=True):

    bins, weights = hpax.interp_weights(theta, phi, lonlat)

    # FIXME: make weights match dtype of response
    bins    = np.ascontiguousarray(bins.T, dtype=np.uint64)
    weights = np.ascontiguousarray(weights.T, dtype=np.float32)

    return bins, weights


def get_cds_volume(cds_axes : Axes):
    """
    Get volume for each element of space defined
    by a set of CDS axes (absolute or relative).

    PARAMETERS
    ----------
    axes : Axes
        CDS Axes

    RETURNS
    -------
    vol - ndarray with shape of CDS axes
        array with volume of each CDS voxel

    """

    widths = []
    for ax in cds_axes:
        if isinstance(ax, HealpixAxis):
            # Area on a HEALPix axis is same for every pixel
            # because HEALPix pixels have constant area.
            w = np.full(ax.nbins, np.pi/(3 * ax.nside**2))
        else:
            w = ax.widths.value
            if ax.label == "Theta":
                # apply spherical area correction for Theta/Zeta
                w = w * -np.diff(np.cos(ax.edges))

        widths.append(w)

    return reduce(np.multiply.outer, widths)
