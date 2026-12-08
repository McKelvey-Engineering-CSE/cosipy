from functools import reduce

import numpy as np

import astropy.units as u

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


def get_cds_volume_abs(cds_axes : Axes):
    """
    Get volume for each element of space defined by a set of CDS axes
    (absolute, assuming that PsiChi is represented by a HEALpix axis).

    PARAMETERS
    ----------
    axes : Axes
        CDS Axes

    RETURNS
    -------
    vol - ndarray with shape of CDS axes
        array with volume of each CDS voxel

    """

    widths = (
        cds_axes["Em"].widths.to_value(u.keV),
        cds_axes["Phi"].widths.to_value(u.rad),
        np.full(cds_axes["PsiChi"].nbins,
                cds_axes["PsiChi"].pixarea().to_value(u.sr)),
    )

    return reduce(np.multiply.outer, widths)
