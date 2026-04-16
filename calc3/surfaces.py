"""Parametric surfaces and surface integrals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence, Tuple, Union

import numpy as np
import sympy as sp

Number = Union[int, float, sp.Expr]


@dataclass
class ParametricSurface:
    """Represent a parametric surface r(u,v) in R^3.

    Inputs:
        r: callable returning (x(u,v), y(u,v), z(u,v)).
        u, v: SymPy parameters.

    Output:
        Object with tangent, normal, area, and integral routines.

    Assumptions:
        Surface is smooth and regular where used.
    """

    r: Callable[[Number, Number], Sequence[Number] | sp.Matrix]
    u: sp.Symbol = sp.symbols("u")
    v: sp.Symbol = sp.symbols("v")

    def position(self, uval=None, vval=None):
        expr = sp.Matrix(self.r(self.u, self.v))
        if uval is None or vval is None:
            return expr
        return expr.subs({self.u: uval, self.v: vval})

    def tangent_vectors(self):
        """Return partial tangent vectors r_u and r_v."""
        pos = self.position()
        return sp.diff(pos, self.u), sp.diff(pos, self.v)

    def normal(self, unit: bool = False):
        """Compute oriented normal vector n = r_u × r_v.

        Inputs:
            unit: if True returns unit normal n/||n||.

        Output:
            SymPy vector normal.

        Assumptions:
            r_u × r_v ≠ 0.
        """

        ru, rv = self.tangent_vectors()
        n = sp.simplify(ru.cross(rv))
        if not unit:
            return n
        return sp.simplify(n / sp.sqrt(n.dot(n)))

    def surface_area(self, ubounds: Tuple[Number, Number], vbounds: Tuple[Number, Number], numeric_fallback=True):
        """Compute area ∬ ||r_u × r_v|| dudv over parameter rectangle."""
        n = self.normal(unit=False)
        integrand = sp.sqrt(n.dot(n))
        (u0, u1), (v0, v1) = ubounds, vbounds
        try:
            return sp.integrate(integrand, (self.u, u0, u1), (self.v, v0, v1))
        except Exception:
            if not numeric_fallback:
                raise
            f = sp.lambdify((self.u, self.v), integrand, "numpy")
            ug = np.linspace(float(u0), float(u1), 300)
            vg = np.linspace(float(v0), float(v1), 300)
            U, V = np.meshgrid(ug, vg, indexing="ij")
            values = f(U, V)
            return float(np.trapz(np.trapz(values, vg, axis=1), ug))


def surface_integral_scalar(
    f,
    surface: ParametricSurface,
    ubounds,
    vbounds,
    numeric_fallback: bool = True,
):
    """Compute scalar surface integral ∬_S f dS via parameterization.

    Mathematical definition:
        ∬_D f(r(u,v)) ||r_u × r_v|| dudv.

    Inputs:
        f: scalar field f(x,y,z), callable or SymPy expression.
        surface: ParametricSurface instance.
        ubounds, vbounds: parameter bounds.

    Output:
        Symbolic expression or float.

    Assumptions:
        Surface parameterization is smooth and regular.
    """

    x, y, z = sp.symbols("x y z")
    pos = surface.position()
    n = surface.normal(unit=False)
    jac = sp.sqrt(n.dot(n))
    if callable(f):
        field_expr = sp.sympify(f(x, y, z))
    else:
        field_expr = sp.sympify(f)
    integrand = sp.simplify(field_expr.subs({x: pos[0], y: pos[1], z: pos[2]}) * jac)
    (u0, u1), (v0, v1) = ubounds, vbounds
    try:
        return sp.integrate(integrand, (surface.u, u0, u1), (surface.v, v0, v1))
    except Exception:
        if not numeric_fallback:
            raise
        g = sp.lambdify((surface.u, surface.v), integrand, "numpy")
        ug = np.linspace(float(u0), float(u1), 250)
        vg = np.linspace(float(v0), float(v1), 250)
        U, V = np.meshgrid(ug, vg, indexing="ij")
        return float(np.trapz(np.trapz(g(U, V), vg, axis=1), ug))


def surface_integral_flux(
    F,
    surface: ParametricSurface,
    ubounds,
    vbounds,
    orientation: str = "outward",
    numeric_fallback: bool = True,
):
    """Compute flux integral ∬_S F·n dS through parameterized surface.

    Mathematical definition:
        ∬_D F(r(u,v))·(r_u×r_v) dudv.

    Inputs:
        F: vector field F(x,y,z), callable or length-3 symbolic vector.
        surface: ParametricSurface.
        ubounds, vbounds: parameter bounds.
        orientation: "outward" (default) or "inward" (sign flip).

    Output:
        Symbolic expression or float.

    Assumptions:
        Chosen parameter orientation corresponds to desired normal direction.
    """

    x, y, z = sp.symbols("x y z")
    pos = surface.position()
    normal = surface.normal(unit=False)
    if orientation.lower() == "inward":
        normal = -normal

    if callable(F):
        vec = sp.Matrix(F(x, y, z))
    else:
        vec = sp.Matrix(F)
    vec = vec.subs({x: pos[0], y: pos[1], z: pos[2]})
    integrand = sp.simplify(vec.dot(normal))
    (u0, u1), (v0, v1) = ubounds, vbounds
    try:
        return sp.integrate(integrand, (surface.u, u0, u1), (surface.v, v0, v1))
    except Exception:
        if not numeric_fallback:
            raise
        g = sp.lambdify((surface.u, surface.v), integrand, "numpy")
        ug = np.linspace(float(u0), float(u1), 250)
        vg = np.linspace(float(v0), float(v1), 250)
        U, V = np.meshgrid(ug, vg, indexing="ij")
        return float(np.trapz(np.trapz(g(U, V), vg, axis=1), ug))
