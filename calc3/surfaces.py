"""Parametric surfaces and surface integrals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence, Tuple, Union

import sympy as sp

from ._integrate import integrate, integrate_field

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
        return integrate(
            integrand, (self.u, u0, u1), (self.v, v0, v1), numeric_fallback=numeric_fallback
        )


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

    n = surface.normal(unit=False)
    return integrate_field(
        f,
        surface.position(),
        sp.sqrt(n.dot(n)),
        (surface.u, *ubounds),
        (surface.v, *vbounds),
        numeric_fallback=numeric_fallback,
    )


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

    normal = surface.normal(unit=False)
    if orientation.lower() == "inward":
        normal = -normal
    return integrate_field(
        F,
        surface.position(),
        normal,
        (surface.u, *ubounds),
        (surface.v, *vbounds),
        numeric_fallback=numeric_fallback,
    )
