# Note: convert bin arrays to unsigned; ideally, this would
# happen inside per-axis interpolation code

# what are perf impacts on large interpolation of
#  - signed vs unsigned bins
#  - ordering of axes
#  - hand-coded unrolled loop?

import io
import textwrap

import numpy as np

def gen_ml_interp_expr(arr, nbins, is_vector=None, idx_var="i"):
    """Generate an expression for multilinear interpolation given an
    array into which to interpolate, plus arrays of bins and weights.

    PARAMETERS
    ----------
    arr: string
      name of array into which we are interpolating
    nbins: tuple of ints
      number of bins/weights to interpolate in each dimension;
       |nbins| must equal the dimension of "arr"
    is_vector : tuple of bool (optional)
      if not None, indicates whether the bins/weights for each
      dimension of interpolation are treated as scalar or
      vector.  If kth entry is False, that dimension's bins and
      weights are not sub-indexed (e.g., b_0[j]); if True, they
      are subindexed (e.g., b_0[j,i]).  By default, no dimensions
      are sub-indexed.  The sub-indexing variable is the value of
      idx_var.

      If no dimension is sub-indexed, the expression can be used to
      interpolate a single value, or an array of values using NumPy
      implicit vectorization.  If at least one dimension is
      sub-indexed, the expression should be wrapped in a loop over i;
      the loop will iterate over every sub-indexed dimension while
      using a single fixed interpolant for non-sub-indexed dimensions.
    idx_var : string (optional)
      Name of index variable for sub-indexed dimensions.  Default "i".

    RETURNS
    -------
    string containing the interpolation expression

    """

    if is_vector is None:
        per_elt_str = ("",) * len(nbins)
    else:
        per_elt_str = tuple(f",{idx_var}" if isv else "" for isv in is_vector)

    def gen_r(idim, prev_bins):

        if idim == len(nbins):
            index = ", ".join(prev_bins)
            return f"{arr}[{index}]"
        else:
            terms = []
            for j in range(nbins[idim]):

                bins = (prev_bins + (f"b_{idim}[{j}{per_elt_str[idim]}]",))
                weight = f"w_{idim}[{j}{per_elt_str[idim]}]"

                expr = gen_r(idim + 1, bins)
                terms.append(f"({expr}) * {weight}")

            return " + ".join(terms)

    return gen_r(0, ())


def gen_ml_interp_fun(fname, nbins, is_vector = None):
    """
    Generate a function to perform multilinear interpolation.  The
    function takes an n-dimensional array A and n-tuples of bins
    (integers) and weights (floats).  The numbers of bins/weights for
    each dimension are given by the tuple nbins.  Each bin/weight array
    may be a vector (all must be of the same length).  The function
    returns a vector of the same size with the interpolated values.

    PARAMETERS
    ----------
    fname : string
      name of the function
    nbins: tuple of ints
      number of bins/weights to interpolate in each dimension;
       |nbins| must equal the dimension of A

    RETURNS
    -------
    function code as a string

    """

    indent = "   "

    ndims = len(nbins)

    oss = io.StringIO()

    oss.write(f"@numba.jit(nopython=True, fastmath=True, nogil=True)\n")
    oss.write(f"def {fname}(A, n_pts, intpts):\n")

    indexed_axes = 'None' if is_vector is None else np.nonzero(is_vector)[0]

    docstring = \
        f"""
        Multilinear interpolation for a vector of n_pts points into a matrix
        A, for which we've precomputed the interpolants (bins and weights)
        on each axis of A.

        This implementation assumes the following:
           * number of bins per axis of A: {nbins}
           * axes for which bins/weights are given per point: {indexed_axes}

        PARAMETERS
        ----------
        A    : array
           {len(nbins)}-dimensional NumPy array
        npts : int
           number of data points to interpolate
        intpts : tuple
           tuple of pairs (bins, weights) per dimension of A, as returned
           by histpy.Axis.interp_weights()

        RETURNS
        -------
        array of npts interpolated values
        """

    oss.write(indent + '"""\n')
    oss.write(textwrap.indent(textwrap.dedent(docstring).lstrip('\n'), indent) + "\n")
    oss.write(indent + '"""\n')
    oss.write(indent + "\n")

    oss.write(indent + "# extract bins/weights from each dimension\n")
    for j in range(ndims):
        oss.write(indent + f"b_{j}, w_{j} = intpts[{j}]\n")
    oss.write(indent + "\n")


    oss.write(indent + "v = np.empty(npts, dtype=A.dtype)\n")
    oss.write(indent + "\n")

    oss.write(indent + "for i in range(npts):\n")
    oss.write(indent*2 + "v[i] = " +
              gen_ml_interp_expr("A", nbins, is_vector) +
              "\n")

    oss.write(indent + "\n")

    oss.write(indent + "return v\n")

    return oss.getvalue()

def gen_ml_interp_fun_with_ei_avg(fname, nbins, ei_pos = 1):

    # insert Ei into bin specification; it always has 2 bins/weights
    # per input value
    nbins = nbins[:ei_pos] + (2,) + nbins[ei_pos:]
    ndims = len(nbins)

    # assume all input dims to each interpolation operation receive
    # vectors of npts bins/weights, except for Ei, which gets a single
    # set of bins/weights at a time
    is_vector = list([True] * ndims)
    is_vector[ei_pos] = False

    oss = io.StringIO()
    indent = "   "

    oss.write(f"@numba.jit(nopython=True, fastmath=True, nogil=True)\n")
    oss.write(f"def {fname}(A, ev_intpts, ei_intpts, ei_flux):\n")

    docstring = \
        f"""
        Multilinear interpolation AND averaging over Ei for a vector of
        n_pts data points into a matrix A, for which we've precomputed
        the interpolators (bins + weights) on each axis of A.

        This implementation assumes the following:
           * number of bins per axis of A: {nbins}
           * Ei is on axis {ei_pos}

        The interpolators for each axis are given as pairs (bins,
        weights) whose members are produced by the function
        histpy.Axis/HealpixAxis.interp_weights().  Each member is
        assumed to be a *NumPy array*.  For all axes except Ei, the
        pairs are supplied in ev_intpts, and their members have common
        vector length n_pts .  For axis Ei, the pair is supplied in
        ei_pts, and their members' length is n_epts. We also
        supply n_epts real weights in ei_flux.

        This function performs one multilinear interpolation into A
        for all data points of ev_intpts for *each* of the Ei points
        in ei_intpts.  The resulting interpolated values are
        averaged with the weights in ei_flux to produce a final
        interpolated value for each data point.

        PARAMETERS
        ----------
        A    : array
           {len(nbins)}-dimensional NumPy array
        npts : int
           number of data points to interpolate
        ev_intpts : tuple
           tuple of pairs (bins, weights) per dimension of A *other* than
           Ei, as returned by histpy.Axis.interp_weights()
        ei_intpts : tuple
           tuple (bins, weights) for Ei dimension of A as returend by
               histpy.Axis.interp_weights()
        ei_flux : array
           flux weighting for each interpolated Ei value

        RETURNS
        -------
        array of npts interpolated/Ei-averaged values
        """

    oss.write(indent + '"""\n')
    oss.write(textwrap.indent(textwrap.dedent(docstring).lstrip('\n'), indent) + "\n")
    oss.write(indent + '"""\n')
    oss.write(indent + "\n")

    oss.write(indent + "# numbers of input points and Ei points\n")
    oss.write(indent + "n_pts = ev_intpts[0][0].shape[-1]\n")
    oss.write(indent + "n_epts = ei_intpts[0].shape[-1]\n")
    oss.write(indent + "\n")

    oss.write(indent + "# extract bins/weights from each non-Ei dimension\n")
    for j in range(ndims):
        if j != ei_pos:
            ev_pos = (j - 1 if j > ei_pos else j)
            oss.write(indent + f"b_{j}, w_{j} = ev_intpts[{ev_pos}]\n")
    oss.write(indent + "\n")

    oss.write(indent + "ei_bins, ei_weights = ei_intpts\n")
    oss.write(indent + "res = np.zeros(n_pts, dtype=A.dtype)\n")
    oss.write(indent + "\n")

    oss.write(indent   + "for i in range(n_pts):\n")
    oss.write(indent*2 +  "for e in range(n_epts):\n")
    oss.write(indent*3 +   f"b_{ei_pos} = ei_bins[:,e]\n")
    oss.write(indent*3 +   f"w_{ei_pos} = ei_weights[:,e]\n")
    oss.write(indent*3 +   "v = " +
              gen_ml_interp_expr("A", nbins, is_vector) +
              "\n")
    oss.write(indent*3 + "res[i] += v * ei_flux[e]\n")

    oss.write(indent + "\n")

    oss.write(indent + "return res\n")

    return oss.getvalue()

s = gen_ml_interp_fun("interp_bkg", (2,2,4), is_vector=(True, True, True))
print(s)

s = gen_ml_interp_fun_with_ei_avg("_event_rate_impl", (4,), ei_pos = 1)
print(s)

s = gen_ml_interp_fun_with_ei_avg("_diff_event_rate_impl", (4,2,2,4), ei_pos = 1)
print(s)
