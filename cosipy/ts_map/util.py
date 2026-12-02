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

    The third constraint defines the "physical" region of the
    phi/theta space; points outside this region are "unphysical".

    For some voxels, obeying the third constraint means we must
    integrate over only the physical part of the voxel, which is a
    triangular or trapezoidal subregion. Moreover, some voxels may
    have zero volume if phi + theta falls outside the allowed range
    for every point in the voxel.

    This calculation is adapted from the cosipy library, with
    simplifications and documentation for clarity.

    PARAMETERS
    ----------
    phi : Quantity array
      Angles corresponding to each bin edge on Phi axis
    theta : Quantity array
      Angles corresponding to each bin edge on Theta axis

    RETURNS
    -------
    2D ndarray with physical volume within each voxel

    """

    # Force input theta and phi to radians, since some computed
    # integrals use them directly rather than just their sines.

    theta = theta.to_value(u.rad)
    phi   = phi.to_value(u.rad)

    grid_size = (len(phi) - 1, len(theta) - 1)

    theta_min = np.broadcast_to(theta[:-1], grid_size)
    theta_max = np.broadcast_to(theta[1:],  grid_size)

    phi_min = np.broadcast_to(phi[:-1, None], grid_size)
    phi_max = np.broadcast_to(phi[1:,  None], grid_size)

    # Step 1: clip each voxel's boundaries to the *smallest*
    # sub-rectangle that includes all of its physical area.  This
    # sub-rectangle may include non-physical *triangles* in its
    # upper-right and lower-left corners, but it cannot have
    # a non-physical *trapezoid* because clipping removes any
    # entirely non-physical sub-rectangle(s) from the voxel.

    theta_min = np.maximum(theta_min, 0     - phi_max)
    theta_max = np.minimum(theta_max, np.pi - phi_min)

    phi_min = np.maximum(phi_min, 0     - theta_max)
    phi_max = np.minimum(phi_max, np.pi - theta_min)

    # mask of all voxels with non-zero physical area
    phys_mask = ((theta_min < theta_max) & (phi_min < phi_max))

    integral = np.zeros(grid_size)

    # Step 2: add the area of each non-fully-unphysical
    # sub-rectangle.

    def rect_int(theta_min, theta_max,
                 phi_min, phi_max):

        # Int {phi, phi_min, phi_max},
        #     {theta, theta_min, theta_max}
        #   sin(phi + theta)
        return \
            np.sin(theta_max + phi_min) - \
            np.sin(theta_max + phi_max) + \
            np.sin(theta_min + phi_max) - \
            np.sin(theta_min + phi_min)

    integral[phys_mask] = rect_int(theta_min[phys_mask], theta_max[phys_mask],
                                   phi_min[phys_mask], phi_max[phys_mask])

    # Step 3: remove any non-empty unphysical triangle from
    # sub-rectangle's lower left corner.

    def ll_int(theta_min, phi_min):

        phih = 0 - theta_min

        # Int {phi, phi_min, phih},
        #     {theta, theta_min, 0 - phi}
        #   sin(phi + theta)
        #
        # We remove sin(theta_min + phih) term in result that is
        # always 0.
        return phi_min - phih - np.sin(theta_min + phi_min)

    unphys_ll_mask = phys_mask & (theta_min + phi_min < 0)
    integral[unphys_ll_mask] -= ll_int(theta_min[unphys_ll_mask],
                                       phi_min[unphys_ll_mask])

    # Step 4: remove any non-empty unphysical triangle from
    # sub-rectangle's upper right corner.

    def ur_int(theta_max, phi_max):

        phil = np.pi - theta_max

        # Int {phi, phil, phi_max},
        #     {theta, pi - phi, theta_max}
        #   sin(phi + theta)
        #
        # We remove sin(theta_max + phil) term in result that is
        # always 0.
        return phil - phi_max - np.sin(theta_max + phi_max)

    unphys_ur_mask = phys_mask & (theta_max + phi_max > np.pi)
    integral[unphys_ur_mask] -= ur_int(theta_max[unphys_ur_mask],
                                       phi_max[unphys_ur_mask])

    return integral

"""
def get_relative_cds_phase_space(phi_min, phi_max,
                                 arm_min, arm_max):

        phi_min, phi_max, arm_min, arm_max = np.broadcast_arrays(phi_min, phi_max, arm_min, arm_max)

        # Handle cases in between the physical boundaries
        # Integrate excluding unphysical corners
        # Remove unphysical rectangles
        arm_min = np.choose((arm_min < -phi_max) & (-phi_max < arm_max), [arm_min, -phi_max])
        arm_max = np.choose((arm_min < np.pi - phi_min) & (np.pi - phi_min < arm_max), [arm_max, np.pi - phi_min])

        phi_min = np.choose((phi_min < -arm_max) & (-arm_max < phi_max), [phi_min, -arm_max])
        phi_max = np.choose((phi_min < np.pi - arm_min) & (np.pi - arm_min < phi_max), [phi_max, np.pi - arm_min])

        integral_rect = -np.sin(arm_min + phi_min) + np.sin(arm_max + phi_min) + np.sin(arm_min + phi_max) - np.sin(arm_max + phi_max)

        # Remove unphysical corners (triangles or trapezoids)
        # Note the (phi1 + arm1) and (phi2 + arm2) masks in front

        # Lower left corner (low phi, low arm)
        # Integrate[Sin[phi+arm],{phi,phi1,phi2},{arm,arm1, -phi}]
        #     //FullSimplify
        phil = np.maximum(-arm_max, phi_min)
        phih = np.minimum(-arm_min, phi_max)
        unphys_lowerleft_integral = -phih + phil + np.sin(arm_min + phih) - np.sin(arm_min + phil)
        unphys_lowerleft_integral *= (phil + arm_min < 0)
        integral = integral_rect - unphys_lowerleft_integral

        # Upper right corner (high phi, high arm)
        # Integrate[Sin[phi+arm],{phi,phi1,phi2}, {arm, Pi-phi, arm2}]
        #     //FullSimplify
        phil = np.maximum(np.pi - arm_max, phi_min)
        phih = np.minimum(np.pi - arm_min, phi_max)
        unphys_upperright_integral = phil - phih + np.sin(arm_max + phil) - np.sin(arm_max + phih)
        unphys_upperright_integral *= (phih + arm_max > np.pi)
        integral -= unphys_upperright_integral

        # Handle fully physical or fully unphysical
        fully_phys = (phi_min + arm_min >= 0) & (phi_max + arm_max <= np.pi)
        fully_unphys = (phi_max + arm_max <= 0) | (phi_min + arm_min >= np.pi)

        # Mathematica: Integrate[Sin[phi+arm], {phi,phi1,phi2} , {arm,arm1,arm2}]//FullSimplify
        integral_full = -np.sin(arm_min + phi_min) + np.sin(arm_max + phi_min) + np.sin(arm_min + phi_max) - np.sin(arm_max + phi_max)

        integral[fully_phys] = integral_full[fully_phys]
        integral[fully_unphys] = 0

        return integral
"""
