"""Line, double, and triple integrals with symbolic and numerical fallback."""

from __future__ import annotations

from typing import Union

import sympy as sp

from ._integrate import integrate_field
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
        f: scalar field as callable or SymPy expression in x,y (planar curve) or x,y,z.
        curve: ParametricCurve r(t).
        t_bounds: tuple (t0,t1).

    Output:
        Symbolic value or float.

    Assumptions:
        Curve is smooth and parametrized on [t0,t1].
    """

    t0, t1 = t_bounds
    return integrate_field(
        f, curve.position(), curve.speed(), (curve.t, t0, t1), numeric_fallback=numeric_fallback
    )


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
        F: vector field, callable or symbolic, with as many components as the curve.
        curve: ParametricCurve instance.
        t_bounds: tuple (t0,t1).

    Output:
        Symbolic value or float.

    Assumptions:
        F and r are smooth on interval.
    """

    t0, t1 = t_bounds
    return integrate_field(
        F, curve.position(), curve.velocity(), (curve.t, t0, t1), numeric_fallback=numeric_fallback
    )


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
    xb = x_bounds if len(x_bounds) == 3 else (x, *x_bounds)
    yb = y_bounds if len(y_bounds) == 3 else (y, *y_bounds)
    if not callable(f):
        f = sp.Lambda((xb[0], yb[0]), sp.sympify(f))
    return integrate_field(f, (xb[0], yb[0]), sp.Integer(1), yb, xb, numeric_fallback=numeric_fallback)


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
    xb = x_bounds if len(x_bounds) == 3 else (x, *x_bounds)
    yb = y_bounds if len(y_bounds) == 3 else (y, *y_bounds)
    zb = z_bounds if len(z_bounds) == 3 else (z, *z_bounds)
    variables = (xb[0], yb[0], zb[0])
    if not callable(f):
        f = sp.Lambda(variables, sp.sympify(f))
    return integrate_field(f, variables, sp.Integer(1), zb, yb, xb, numeric_fallback=numeric_fallback)
