"""Vector-field analysis: conservative checks, potentials, and theorem verifiers."""

from __future__ import annotations

from typing import Sequence

import sympy as sp

from ._integrate import coordinate_subs, integrate
from .integrals import double_integral, line_integral_vector, triple_integral
from .surfaces import ParametricSurface, surface_integral_flux
from .vector import curl, divergence

_DEFAULT_VARS_3D = sp.symbols("x y z")


def is_conservative(F, vars_: Sequence[sp.Symbol] = _DEFAULT_VARS_3D):
    """Check if F is conservative by testing ∂F_i/∂x_j=∂F_j/∂x_i (simply connected heuristic).

    Inputs:
        F: vector field as callable or symbolic vector.
        vars_: coordinate symbols.

    Output:
        bool; in 2D/3D this is the zero-curl test.

    Assumptions:
        Domain is simply connected for equivalence with existence of potential.
    """

    vars_ = tuple(vars_)
    vec = sp.Matrix(F(*vars_)) if callable(F) else sp.Matrix(F)
    if len(vec) != len(vars_):
        raise ValueError(f"F has {len(vec)} components but {len(vars_)} variables were given")
    J = vec.jacobian(vars_)
    return all(sp.simplify(entry) == 0 for entry in J - J.T)


def potential_function(F, vars_: Sequence[sp.Symbol] = _DEFAULT_VARS_3D):
    """Construct potential function φ such that ∇φ=F when possible.

    Inputs:
        F: symbolic vector field in same dimension as vars_.
        vars_: variable symbols.

    Output:
        SymPy expression φ(vars_).

    Raises:
        ValueError: if F is not conservative, so no potential exists.

    Assumptions:
        Field is conservative; integration constants are merged symbolically.
    """

    vars_ = tuple(vars_)
    vec = sp.Matrix(F(*vars_)) if callable(F) else sp.Matrix(F)
    if not is_conservative(vec, vars_):
        raise ValueError("F is not conservative, so it has no potential function")
    phi = sp.integrate(vec[0], vars_[0])
    for i in range(1, len(vars_)):
        corr = sp.simplify(vec[i] - sp.diff(phi, vars_[i]))
        phi += sp.integrate(corr, vars_[i])
    return sp.simplify(phi)


def conservative_line_integral(F, start, end, vars_: Sequence[sp.Symbol] = _DEFAULT_VARS_3D):
    """Evaluate ∫_C F·dr via potential difference φ(end)-φ(start).

    Inputs:
        F: conservative vector field.
        start, end: coordinate points.
        vars_: variable symbols.

    Output:
        Symbolic value of line integral.

    Assumptions:
        F is conservative on domain containing curve endpoints.
    """

    phi = potential_function(F, vars_)
    sub_start = dict(zip(vars_, start))
    sub_end = dict(zip(vars_, end))
    return sp.simplify(phi.subs(sub_end) - phi.subs(sub_start))


def verify_green(P, Q, boundary_curve, t_bounds, region_bounds):
    """Verify Green's theorem on a planar region numerically/symbolically.

    Computes:
        line circulation ∮_C P dx + Q dy
        area integral ∬_R (∂Q/∂x - ∂P/∂y) dA

    Inputs:
        P, Q: scalar field components of planar vector field (P,Q).
        boundary_curve: ParametricCurve with z-component omitted/constant.
        t_bounds: bounds for boundary parameter.
        region_bounds: tuple (x_bounds, y_bounds) for double integral.

    Returns:
        dict with both values and difference.
    """

    x, y = sp.symbols("x y")
    Pexpr = sp.sympify(P(x, y) if callable(P) else P)
    Qexpr = sp.sympify(Q(x, y) if callable(Q) else Q)

    t = boundary_curve.t
    pos = boundary_curve.position()
    x_t, y_t = pos[0], pos[1]
    dxdt = sp.diff(x_t, t)
    dydt = sp.diff(y_t, t)
    integrand = sp.simplify(coordinate_subs(Pexpr, pos) * dxdt + coordinate_subs(Qexpr, pos) * dydt)
    line_val = integrate(integrand, (t, t_bounds[0], t_bounds[1]))

    curl2d = sp.simplify(sp.diff(Qexpr, x) - sp.diff(Pexpr, y))
    area_val = double_integral(curl2d, region_bounds[0], region_bounds[1])
    return {"line_circulation": sp.N(line_val), "double_integral_curl": sp.N(area_val), "difference": sp.N(line_val - area_val)}


def verify_stokes(F, boundary_curve, t_bounds, surface: ParametricSurface, ubounds, vbounds):
    """Numerically/symbolically verify Stokes' theorem.

    Computes:
        line integral ∮_{∂S} F·dr
        flux integral ∬_S (curl F)·n dS

    Returns:
        dict with both values and their difference.
    """

    vars_ = sp.symbols("x y z")
    cF = curl(F, vars_)
    lhs = line_integral_vector(F, boundary_curve, t_bounds)
    rhs = surface_integral_flux(lambda x, y, z: cF.subs(dict(zip(vars_, (x, y, z)))), surface, ubounds, vbounds)
    return {"line_integral": sp.N(lhs), "surface_curl_flux": sp.N(rhs), "difference": sp.N(lhs - rhs)}


def verify_divergence_theorem(F, closed_surface, ubounds, vbounds, volume_bounds):
    """Numerically/symbolically verify Divergence theorem.

    Computes:
        surface flux ∬_∂V F·n dS (single patch or sum over multiple patches)
        volume integral ∭_V div(F) dV

    Returns:
        dict with both values and difference.
    """

    vars_ = sp.symbols("x y z")
    divF = divergence(F, vars_)
    if isinstance(closed_surface, ParametricSurface):
        flux = surface_integral_flux(F, closed_surface, ubounds, vbounds)
    else:
        flux = 0
        for surface, u_b, v_b in zip(closed_surface, ubounds, vbounds, strict=True):
            flux += surface_integral_flux(F, surface, u_b, v_b)
    vol = triple_integral(divF, *volume_bounds)
    return {"surface_flux": sp.N(flux), "volume_divergence": sp.N(vol), "difference": sp.N(flux - vol)}
