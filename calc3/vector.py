"""Vector operations and vector calculus operators for Calc III."""

from __future__ import annotations

from typing import Callable, Sequence, Tuple, Union

import numpy as np
import sympy as sp

Number = Union[int, float, complex, sp.Expr]
VectorLike = Union[Sequence[Number], np.ndarray, sp.Matrix]


_DEFAULT_VARS_2D = sp.symbols("x y")
_DEFAULT_VARS_3D = sp.symbols("x y z")


def _as_sympy_vector(v: VectorLike) -> sp.Matrix:
    return sp.Matrix(v)


def _coerce_scalar_field(
    f: Union[Callable[..., Number], Number], vars_: Sequence[sp.Symbol]
) -> sp.Expr:
    if callable(f):
        return sp.sympify(f(*vars_))
    return sp.sympify(f)


def _coerce_vector_field(
    F: Union[Callable[..., VectorLike], VectorLike], vars_: Sequence[sp.Symbol]
) -> sp.Matrix:
    if callable(F):
        return _as_sympy_vector(F(*vars_))
    return _as_sympy_vector(F)


def dot(a: VectorLike, b: VectorLike) -> Number:
    """Compute the dot product a·b.

    Mathematical definition:
        a·b = Σ_i a_i b_i

    Inputs:
        a, b: vectors in R^n (list/tuple/ndarray/SymPy Matrix).

    Output:
        Scalar (symbolic or numeric).

    Assumptions:
        a and b have equal finite dimension.
    """

    return _as_sympy_vector(a).dot(_as_sympy_vector(b))


def cross(a: VectorLike, b: VectorLike) -> sp.Matrix:
    """Compute the cross product a×b in R^3.

    Mathematical definition:
        a×b is the vector orthogonal to a and b with right-hand orientation.

    Inputs:
        a, b: vectors in R^3.

    Output:
        SymPy Matrix of shape (3, 1).

    Assumptions:
        Inputs represent 3D vectors.
    """

    return _as_sympy_vector(a).cross(_as_sympy_vector(b))


def scalar_triple(a: VectorLike, b: VectorLike, c: VectorLike) -> Number:
    """Compute scalar triple product a·(b×c).

    Mathematical definition:
        a·(b×c) equals signed volume of the parallelepiped.

    Inputs:
        a, b, c: vectors in R^3.

    Output:
        Scalar (symbolic or numeric).

    Assumptions:
        Inputs represent 3D vectors.
    """

    return dot(a, cross(b, c))


def norm(v: VectorLike) -> Number:
    """Compute Euclidean norm ||v||.

    Mathematical definition:
        ||v|| = sqrt(v·v)

    Inputs:
        v: vector in R^n.

    Output:
        Scalar magnitude (symbolic or numeric).

    Assumptions:
        Standard Euclidean metric.
    """

    vv = _as_sympy_vector(v)
    return sp.sqrt(vv.dot(vv))


def projection(u: VectorLike, v: VectorLike) -> sp.Matrix:
    """Project vector u onto vector v.

    Mathematical definition:
        proj_v(u) = (u·v / v·v) v

    Inputs:
        u, v: vectors in R^n.

    Output:
        SymPy Matrix projection vector.

    Assumptions:
        v is non-zero.
    """

    uu, vv = _as_sympy_vector(u), _as_sympy_vector(v)
    return (uu.dot(vv) / vv.dot(vv)) * vv


def line_from_point_direction(point: VectorLike, direction: VectorLike) -> Callable[[Number], sp.Matrix]:
    """Return parametric line r(t)=p+t d in R^3.

    Inputs:
        point: point vector p.
        direction: direction vector d.

    Output:
        Callable r(t) -> SymPy Matrix point on line.

    Assumptions:
        direction is non-zero.
    """

    p = _as_sympy_vector(point)
    d = _as_sympy_vector(direction)
    return lambda t: p + sp.sympify(t) * d


def plane_from_point_normal(point: VectorLike, normal: VectorLike) -> sp.Expr:
    """Return implicit plane equation n·(x-p)=0.

    Inputs:
        point: point p on plane in R^3.
        normal: normal vector n in R^3.

    Output:
        SymPy expression in symbols x,y,z equal to zero.

    Assumptions:
        normal is non-zero.
    """

    x, y, z = _DEFAULT_VARS_3D
    p = _as_sympy_vector(point)
    n = _as_sympy_vector(normal)
    return sp.expand(n.dot(sp.Matrix([x, y, z]) - p))


def distance_points(a: VectorLike, b: VectorLike) -> Number:
    """Compute Euclidean distance between two points.

    Mathematical definition:
        d(a,b)=||a-b||.

    Inputs:
        a, b: points in R^n.

    Output:
        Scalar distance.

    Assumptions:
        Euclidean space.
    """

    return norm(_as_sympy_vector(a) - _as_sympy_vector(b))


def distance_point_line(point: VectorLike, line_point: VectorLike, line_dir: VectorLike) -> Number:
    """Compute distance from point to line in R^3.

    Mathematical definition:
        d = ||(P-P0)×d|| / ||d||.

    Inputs:
        point: point P.
        line_point: point P0 on line.
        line_dir: line direction vector d.

    Output:
        Scalar distance.

    Assumptions:
        line_dir is non-zero; vectors in R^3.
    """

    p = _as_sympy_vector(point)
    p0 = _as_sympy_vector(line_point)
    d = _as_sympy_vector(line_dir)
    return norm((p - p0).cross(d)) / norm(d)


def distance_point_plane(point: VectorLike, plane_point: VectorLike, plane_normal: VectorLike) -> Number:
    """Compute distance from point to plane in R^3.

    Mathematical definition:
        d = |n·(P-P0)| / ||n||.

    Inputs:
        point: point P.
        plane_point: point P0 on plane.
        plane_normal: plane normal n.

    Output:
        Scalar distance.

    Assumptions:
        plane_normal is non-zero; vectors in R^3.
    """

    p = _as_sympy_vector(point)
    p0 = _as_sympy_vector(plane_point)
    n = _as_sympy_vector(plane_normal)
    return sp.Abs(n.dot(p - p0)) / norm(n)


def gradient(
    f: Union[Callable[..., Number], Number],
    vars_: Sequence[sp.Symbol] = _DEFAULT_VARS_3D,
    point: Sequence[float] | None = None,
    h: float = 1e-6,
):
    """Compute gradient ∇f.

    Mathematical definition:
        ∇f = (∂f/∂x_1, ..., ∂f/∂x_n).

    Inputs:
        f: SymPy expression or Python callable f(*vars).
        vars_: coordinate symbols.
        point: optional numerical point for finite-difference fallback.
        h: finite-difference step size.

    Output:
        SymPy Matrix gradient, or NumPy array if point provided for numerical mode.

    Assumptions:
        f is differentiable on region of interest.
    """

    vars_ = tuple(vars_)
    try:
        expr = _coerce_scalar_field(f, vars_)
        grad = sp.Matrix([sp.diff(expr, v) for v in vars_])
        if point is not None:
            return np.array([float(g.subs(dict(zip(vars_, point)))) for g in grad], dtype=float)
        return grad
    except Exception:
        if point is None:
            raise
        if not callable(f):
            f = sp.lambdify(vars_, _coerce_scalar_field(f, vars_), "numpy")
        point = np.asarray(point, dtype=float)
        result = np.zeros(len(vars_))
        for i in range(len(vars_)):
            e = np.zeros(len(vars_))
            e[i] = h
            result[i] = (f(*(point + e)) - f(*(point - e))) / (2 * h)
        return result


def divergence(
    F: Union[Callable[..., VectorLike], VectorLike],
    vars_: Sequence[sp.Symbol] = _DEFAULT_VARS_3D,
    point: Sequence[float] | None = None,
    h: float = 1e-6,
):
    """Compute divergence ∇·F.

    Mathematical definition:
        ∇·F = Σ_i ∂F_i/∂x_i.

    Inputs:
        F: vector field as SymPy vector/expression tuple or callable.
        vars_: coordinate symbols.
        point: optional numerical point for finite-difference fallback.
        h: finite-difference step size.

    Output:
        SymPy scalar, or float if point provided.

    Assumptions:
        F has same dimension as vars_.
    """

    vars_ = tuple(vars_)
    try:
        vec = _coerce_vector_field(F, vars_)
        div = sp.simplify(sum(sp.diff(vec[i], vars_[i]) for i in range(len(vars_))))
        if point is not None:
            return float(div.subs(dict(zip(vars_, point))))
        return div
    except Exception:
        if point is None:
            raise
        if not callable(F):
            expr = _coerce_vector_field(F, vars_)
            F = sp.lambdify(vars_, expr, "numpy")
        point = np.asarray(point, dtype=float)
        total = 0.0
        for i in range(len(vars_)):
            e = np.zeros(len(vars_))
            e[i] = h
            fp = np.asarray(F(*(point + e)), dtype=float).reshape(-1)
            fm = np.asarray(F(*(point - e)), dtype=float).reshape(-1)
            total += (fp[i] - fm[i]) / (2 * h)
        return float(total)


def curl(
    F: Union[Callable[..., VectorLike], VectorLike],
    vars_: Sequence[sp.Symbol] = _DEFAULT_VARS_3D,
    point: Sequence[float] | None = None,
    h: float = 1e-6,
):
    """Compute curl ∇×F in R^3.

    Mathematical definition:
        ∇×F = (∂F_z/∂y-∂F_y/∂z, ∂F_x/∂z-∂F_z/∂x, ∂F_y/∂x-∂F_x/∂y).

    Inputs:
        F: vector field in R^3 as callable or symbolic vector.
        vars_: usually (x,y,z).
        point: optional point for finite-difference fallback.
        h: finite-difference step.

    Output:
        SymPy Matrix (3x1) or NumPy array of length 3.

    Assumptions:
        3D vector field with sufficient smoothness.
    """

    vars_ = tuple(vars_)
    if len(vars_) != 3:
        raise ValueError("curl is defined here for 3D fields only")

    try:
        Fx, Fy, Fz = _coerce_vector_field(F, vars_)
        x, y, z = vars_
        c = sp.Matrix([
            sp.diff(Fz, y) - sp.diff(Fy, z),
            sp.diff(Fx, z) - sp.diff(Fz, x),
            sp.diff(Fy, x) - sp.diff(Fx, y),
        ])
        if point is not None:
            return np.array([float(ci.subs(dict(zip(vars_, point)))) for ci in c], dtype=float)
        return c
    except Exception:
        if point is None:
            raise
        if not callable(F):
            expr = _coerce_vector_field(F, vars_)
            F = sp.lambdify(vars_, expr, "numpy")
        p = np.asarray(point, dtype=float)

        def comp(j, i):
            e = np.zeros(3)
            e[i] = h
            fp = np.asarray(F(*(p + e)), dtype=float).reshape(-1)
            fm = np.asarray(F(*(p - e)), dtype=float).reshape(-1)
            return (fp[j] - fm[j]) / (2 * h)

        return np.array([
            comp(2, 1) - comp(1, 2),
            comp(0, 2) - comp(2, 0),
            comp(1, 0) - comp(0, 1),
        ])
