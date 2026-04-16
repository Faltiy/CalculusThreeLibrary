"""Line, double, and triple integrals with symbolic and numerical fallback."""

from __future__ import annotations

from typing import Callable, Sequence, Union

import numpy as np
import sympy as sp

try:
    from scipy import integrate as sci_integrate
except Exception:  # pragma: no cover
    sci_integrate = None

from .curves import ParametricCurve

Number = Union[int, float, sp.Expr]


def line_integral_scalar(
    f,
    curve: ParametricCurve,
    t_bounds,
    numeric_fallback: bool = True,
):
    """Compute scalar line integral ∫_C f ds.

    Mathematical definition:
        ∫_{t0}^{t1} f(r(t)) ||r'(t)|| dt.

    Inputs:
        f: scalar field f(x,y,z) as callable or SymPy expression.
        curve: ParametricCurve r(t).
        t_bounds: tuple (t0,t1).

    Output:
        Symbolic value or float.

    Assumptions:
        Curve is smooth and parametrized on [t0,t1].
    """

    x, y, z = sp.symbols("x y z")
    t0, t1 = t_bounds
    pos = curve.position()
    if callable(f):
        field = sp.sympify(f(x, y, z))
    else:
        field = sp.sympify(f)
    integrand = sp.simplify(field.subs({x: pos[0], y: pos[1], z: pos[2]}) * curve.speed())
    try:
        return sp.integrate(integrand, (curve.t, t0, t1))
    except Exception:
        if not numeric_fallback:
            raise
        g = sp.lambdify(curve.t, integrand, "numpy")
        if sci_integrate:
            val, _ = sci_integrate.quad(lambda tt: float(g(tt)), float(t0), float(t1))
            return val
        grid = np.linspace(float(t0), float(t1), 4000)
        return float(np.trapz(g(grid), grid))


def line_integral_vector(
    F,
    curve: ParametricCurve,
    t_bounds,
    numeric_fallback: bool = True,
):
    """Compute vector line integral (work) ∫_C F·dr.

    Mathematical definition:
        ∫_{t0}^{t1} F(r(t))·r'(t) dt.

    Inputs:
        F: vector field F(x,y,z) callable or symbolic vector length 3.
        curve: ParametricCurve instance.
        t_bounds: tuple (t0,t1).

    Output:
        Symbolic value or float.

    Assumptions:
        F and r are smooth on interval.
    """

    x, y, z = sp.symbols("x y z")
    t0, t1 = t_bounds
    pos = curve.position()
    vel = curve.velocity()
    if callable(F):
        vec = sp.Matrix(F(x, y, z))
    else:
        vec = sp.Matrix(F)
    vec = vec.subs({x: pos[0], y: pos[1], z: pos[2]})
    integrand = sp.simplify(vec.dot(vel))
    try:
        return sp.integrate(integrand, (curve.t, t0, t1))
    except Exception:
        if not numeric_fallback:
            raise
        g = sp.lambdify(curve.t, integrand, "numpy")
        if sci_integrate:
            val, _ = sci_integrate.quad(lambda tt: float(g(tt)), float(t0), float(t1))
            return val
        grid = np.linspace(float(t0), float(t1), 4000)
        return float(np.trapz(g(grid), grid))


def double_integral(f, x_bounds, y_bounds, numeric_fallback: bool = True):
    """Compute double integral ∬_R f(x,y) dA.

    Inputs:
        f: scalar function of x,y as callable or SymPy expression.
        x_bounds: (x, x0, x1) or (x0, x1).
        y_bounds: (y, y0, y1) or (y0, y1), constants or symbolic functions of x.

    Output:
        Symbolic expression or float.

    Assumptions:
        Integrand is integrable over specified region.
    """

    x, y = sp.symbols("x y")
    if callable(f):
        expr = sp.sympify(f(x, y))
    else:
        expr = sp.sympify(f)

    xb = x_bounds if len(x_bounds) == 3 else (x, x_bounds[0], x_bounds[1])
    yb = y_bounds if len(y_bounds) == 3 else (y, y_bounds[0], y_bounds[1])
    try:
        return sp.integrate(expr, yb, xb)
    except Exception:
        if not numeric_fallback:
            raise
        if sci_integrate is None:
            raise RuntimeError("SciPy is required for numerical double integral fallback")
        xvar, x0, x1 = xb
        yvar, y0, y1 = yb
        g = sp.lambdify((xvar, yvar), expr, "numpy")

        def y0f(xx):
            return float(y0.subs({xvar: xx}) if hasattr(y0, "subs") else y0)

        def y1f(xx):
            return float(y1.subs({xvar: xx}) if hasattr(y1, "subs") else y1)

        val, _ = sci_integrate.dblquad(lambda yy, xx: float(g(xx, yy)), float(x0), float(x1), y0f, y1f)
        return val


def triple_integral(f, x_bounds, y_bounds, z_bounds, numeric_fallback: bool = True):
    """Compute triple integral ∭_V f(x,y,z) dV.

    Inputs:
        f: scalar field as callable or SymPy expression.
        x_bounds, y_bounds, z_bounds: bounds in SymPy integrate style.

    Output:
        Symbolic expression or float.

    Assumptions:
        Integrand is integrable over region.
    """

    x, y, z = sp.symbols("x y z")
    if callable(f):
        expr = sp.sympify(f(x, y, z))
    else:
        expr = sp.sympify(f)

    xb = x_bounds if len(x_bounds) == 3 else (x, x_bounds[0], x_bounds[1])
    yb = y_bounds if len(y_bounds) == 3 else (y, y_bounds[0], y_bounds[1])
    zb = z_bounds if len(z_bounds) == 3 else (z, z_bounds[0], z_bounds[1])
    try:
        return sp.integrate(expr, zb, yb, xb)
    except Exception:
        if not numeric_fallback:
            raise
        if sci_integrate is None:
            raise RuntimeError("SciPy is required for numerical triple integral fallback")
        xvar, x0, x1 = xb
        yvar, y0, y1 = yb
        zvar, z0, z1 = zb
        g = sp.lambdify((xvar, yvar, zvar), expr, "numpy")

        def y0f(xx):
            return float(y0.subs({xvar: xx}) if hasattr(y0, "subs") else y0)

        def y1f(xx):
            return float(y1.subs({xvar: xx}) if hasattr(y1, "subs") else y1)

        def z0f(xx, yy):
            if hasattr(z0, "subs"):
                return float(z0.subs({xvar: xx, yvar: yy}))
            return float(z0)

        def z1f(xx, yy):
            if hasattr(z1, "subs"):
                return float(z1.subs({xvar: xx, yvar: yy}))
            return float(z1)

        val, _ = sci_integrate.tplquad(
            lambda zz, yy, xx: float(g(xx, yy, zz)),
            float(x0),
            float(x1),
            y0f,
            y1f,
            z0f,
            z1f,
        )
        return val
