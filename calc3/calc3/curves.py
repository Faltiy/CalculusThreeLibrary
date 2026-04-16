"""Vector-valued curves: kinematics, Frenet frame, and arc length."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence, Union

import numpy as np
import sympy as sp

Number = Union[int, float, sp.Expr]


@dataclass
class ParametricCurve:
    """Represent a parametric curve r(t) in R^n.

    Mathematical object:
        r:[a,b]→R^n, differentiable as needed.

    Inputs:
        r: callable returning coordinate sequence or SymPy Matrix in t.
        t: SymPy parameter symbol.

    Output:
        Utility object supporting velocity, acceleration, TNB frame, and integrals.

    Assumptions:
        r is sufficiently smooth for requested operations.
    """

    r: Callable[[Number], Sequence[Number] | sp.Matrix]
    t: sp.Symbol = sp.symbols("t")

    def position(self, tval=None):
        """Return position vector r(t) or evaluated at t=tval."""
        expr = sp.Matrix(self.r(self.t))
        if tval is None:
            return expr
        return expr.subs({self.t: tval})

    def velocity(self, tval=None):
        """Return velocity r'(t) or numerical/symbolic value at tval."""
        v = sp.diff(self.position(), self.t)
        if tval is None:
            return v
        return v.subs({self.t: tval})

    def acceleration(self, tval=None):
        """Return acceleration r''(t) or value at tval."""
        a = sp.diff(self.velocity(), self.t)
        if tval is None:
            return a
        return a.subs({self.t: tval})

    def speed(self, tval=None):
        """Return speed ||r'(t)||."""
        s = sp.sqrt(self.velocity().dot(self.velocity()))
        if tval is None:
            return sp.simplify(s)
        return sp.N(s.subs({self.t: tval}))

    def arc_length(self, t0, t1, numeric_fallback=True):
        """Compute arc length ∫_{t0}^{t1} ||r'(t)|| dt.

        Inputs:
            t0, t1: integration bounds.
            numeric_fallback: use numerical quadrature if symbolic integration fails.

        Output:
            SymPy expression or float.

        Assumptions:
            Curve is rectifiable on [t0,t1].
        """
        integrand = self.speed()
        try:
            return sp.integrate(integrand, (self.t, t0, t1))
        except Exception:
            if not numeric_fallback:
                raise
            f = sp.lambdify(self.t, integrand, "numpy")
            grid = np.linspace(float(t0), float(t1), 4001)
            return float(np.trapz(f(grid), grid))

    def unit_tangent(self, tval=None):
        """Compute unit tangent T = r'/||r'||."""
        T = sp.simplify(self.velocity() / self.speed())
        if tval is None:
            return T
        return T.subs({self.t: tval})

    def unit_normal(self, tval=None):
        """Compute principal unit normal N = T'/||T'||."""
        T = self.unit_tangent()
        dT = sp.diff(T, self.t)
        N = sp.simplify(dT / sp.sqrt(dT.dot(dT)))
        if tval is None:
            return N
        return N.subs({self.t: tval})

    def unit_binormal(self, tval=None):
        """Compute unit binormal B = T × N for 3D curves."""
        T = self.unit_tangent()
        N = self.unit_normal()
        B = sp.simplify(T.cross(N))
        if tval is None:
            return B
        return B.subs({self.t: tval})

    def curvature(self, tval=None):
        """Compute curvature κ = ||r'×r''|| / ||r'||^3 (3D) or ||T'||/||r'||.

        Inputs:
            tval: optional parameter value.

        Output:
            Symbolic expression or numeric value.

        Assumptions:
            r'(t) ≠ 0.
        """
        v = self.velocity()
        a = self.acceleration()
        if len(v) == 3:
            k = sp.simplify(sp.sqrt(v.cross(a).dot(v.cross(a))) / self.speed() ** 3)
        else:
            T = self.unit_tangent()
            dT = sp.diff(T, self.t)
            k = sp.simplify(sp.sqrt(dT.dot(dT)) / self.speed())
        if tval is None:
            return k
        return sp.N(k.subs({self.t: tval}))
