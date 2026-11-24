from functools import reduce

import numpy as np

from histpy import Histogram, Axes, HealpixAxis

def cart_to_polar(v):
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
    x, y, z = v

    lon   = np.arctan2(y, x)
    colat = np.arccos(z)

    return lon, colat

def polar_to_cart(lon, lat):
    """
    Convert directions specified by lon and lat arrays in
    degrees to a [3 x n] array of Cartesian 3-vectors.

    """

    lon = np.deg2rad(lon)
    colat = np.deg2rad(90. - lat)

    cvec = np.empty((3, len(lon)))

    sin_colat = np.sin(colat)

    cvec[0] = sin_colat * np.cos(lon)  # x
    cvec[1] = sin_colat * np.sin(lon)  # y
    cvec[2] = np.cos(colat)            # z

    return cvec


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
