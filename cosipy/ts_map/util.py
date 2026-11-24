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

    widths = []
    for ax in cds_axes:
        if isinstance(ax, HealpixAxis):
            # Area on a HEALPix axis is same for every pixel
            # because HEALPix pixels have constant area.
            w = np.full(ax.nbins, np.pi/(3 * ax.nside**2))
        else:
            w = ax.widths.value

        widths.append(w)

    return reduce(np.multiply.outer, widths)


def get_cds_volume_rel(cds_axes : Axes):
    """
    Get volume for each element of space defined by a set of
    relative CDS axes.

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
        cds_axes["Epsilon"].widths.value,
        _get_phi_theta_vol(cds_axes["Phi"].edges,
                           cds_axes["Theta"].edges),
        cds_axes["Zeta"].widths.value,
        )

    return reduce(np.multiply.outer, widths)


def _get_phi_theta_vol(phi, theta):
    """
    Compute voxel volumes across Phi and Theta axes for relative
    coordinates.  The volume is defined by the spherical surface:

      vol = Int_phi Int_theta sin(phi + theta) dtheta dphi

    In general, we have that (in degrees)
        0 <= phi         <= 180
     -180 <= theta       <= 180
        0 <= phi + theta <= 180

    Hence, for a given phi, there are Phi-dependent limits on the
    range of possible theta values over which we can integrate, and
    some voxels may have zero volume if phi + theta falls outside the
    allowed range for every point in the voxel.

    PARAMETERS
    ----------
    phi : Quantity array
      Angles corresponding to each bin edge on Phi axis
    theta : Quantity array
      Angles corresponding to each bin edge on Theta axis

    RETURNS
    -------
    2D ndarray with volumes per voxel

    """

    def f_int(phi_min, phi_max, theta_min, theta_max):
        # compute the actual integral in closed form

        f = np.zeros(phi_min.shape)

        # voxels with nonzero volume
        mask = (theta_min < theta_max)

        f[mask] = (np.sin(theta_min[mask] + phi_max[mask])  - \
                   np.sin(theta_max[mask] + phi_max[mask])) - \
                   (np.sin(theta_min[mask] + phi_min[mask])  - \
                    np.sin(theta_max[mask] + phi_min[mask]))

        return f

    grid_size = (len(phi) - 1, len(theta) - 1)
    phi_min = np.broadcast_to(phi[:-1,None], grid_size, subok=True)
    phi_max = np.broadcast_to(phi[1:, None], grid_size, subok=True)

    theta_min = np.maximum(-phi[:-1,None],             theta[:-1])
    theta_max = np.minimum(180 * u.deg - phi[1:,None], theta[1:])

    return f_int(phi_min, phi_max, theta_min, theta_max)
