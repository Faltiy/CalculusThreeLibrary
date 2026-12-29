"""Shared integration engine: exact SymPy result first, SciPy quadrature second."""

from __future__ import annotations

import sympy as sp
from scipy import integrate as sci_integrate


def coordinate_subs(expr, position):
    """Replace the coordinates x, y, z in expr by the components of position.

    Coordinates are matched by name, so symbols declared with assumptions
    (e.g. real=True) work too. Substitution is simultaneous, so a curve or
    surface may itself use x, y or z as a parameter.
    """

    components = dict(zip("xyz", position))
    mapping = {s: components[s.name] for s in expr.free_symbols if s.name in components}
    return expr.subs(mapping, simultaneous=True)


def field_on(f, position, vector: bool = False):
    """Evaluate a scalar or vector field (callable or expression) at position."""

    coerce = sp.Matrix if vector else sp.sympify
    if callable(f):
        return coerce(f(*position))
    return coordinate_subs(coerce(f), position)


def integrate(expr, *limits, numeric_fallback: bool = True):
    """Integrate expr over limits (var, lower, upper), innermost first.

    If SymPy finds no closed form, a float from quadrature is returned. With
    numeric_fallback=False, or when free symbols remain, the unevaluated
    SymPy Integral is returned instead.
    """

    # Integration variables are real; telling SymPy so lets it reduce
    # sqrt(sin(u)**2) to Abs(sin(u)) instead of searching indefinitely.
    real = {var: sp.Dummy(var.name, real=True) for var, _, _ in limits}
    back = {dummy: var for var, dummy in real.items()}
    expr = sp.simplify(sp.sympify(expr).subs(real, simultaneous=True))
    limits = [
        (real[var], sp.sympify(a).subs(real, simultaneous=True), sp.sympify(b).subs(real, simultaneous=True))
        for var, a, b in limits
    ]

    try:
        result = sp.integrate(expr, *limits)
    except Exception:
        result = sp.Integral(expr, *limits)
    if not result.has(sp.Integral):
        return result
    if numeric_fallback and not result.free_symbols:
        variables = [var for var, _, _ in limits]
        return quadrature(sp.lambdify(variables, expr, "numpy"), *limits)
    return result.subs(back)


def quadrature(func, *limits):
    """Numerically integrate func(*vars) over limits, innermost first."""

    ranges = []
    for i, (_, a, b) in enumerate(limits):
        outer = [var for var, _, _ in limits[i + 1 :]]
        bounds = sp.lambdify(outer, (a, b), "numpy")
        ranges.append(lambda *args, bounds=bounds: tuple(float(e) for e in bounds(*args)))
    value, _ = sci_integrate.nquad(lambda *args: float(func(*args)), ranges)
    return value


def integrate_field(f, position, weight, *limits, numeric_fallback: bool = True):
    """Integrate f(position)*weight, or f(position)·weight for a vector weight.

    A callable that only accepts numbers (e.g. one built on math.exp) is
    integrated by quadrature.
    """

    vector = isinstance(weight, sp.MatrixBase)
    try:
        field = field_on(f, position, vector)
    except (TypeError, AttributeError, sp.SympifyError):
        if not (callable(f) and numeric_fallback):
            raise
        variables = [var for var, _, _ in limits]
        pos_at = sp.lambdify(variables, list(position), "numpy")
        weight_at = sp.lambdify(variables, list(weight) if vector else [weight], "numpy")

        def func(*args):
            value = f(*(float(c) for c in pos_at(*args)))
            components = value if vector else [value]
            return sum(float(c) * float(w) for c, w in zip(components, weight_at(*args), strict=True))

        return quadrature(func, *limits)
    integrand = field.dot(weight) if vector else field * weight
    return integrate(integrand, *limits, numeric_fallback=numeric_fallback)
