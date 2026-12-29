"""Optimization tools: critical points, Hessian test, and Lagrange multipliers."""

from __future__ import annotations

from typing import Sequence

import sympy as sp

from .scalar import hessian
from .vector import gradient


def critical_points(f, vars_):
    """Find critical points by solving ∇f=0.

    Inputs:
        f: scalar field expression/callable.
        vars_: variables tuple.

    Output:
        List of solution dictionaries.

    Assumptions:
        Symbolic solve succeeds for requested system.
    """

    vars_ = tuple(vars_)
    grad = gradient(f, vars_)
    eqs = [sp.Eq(g, 0) for g in grad]
    return sp.solve(eqs, vars_, dict=True)


def second_derivative_test(f, vars_, point):
    """Classify a critical point via Hessian eigenvalue signs.

    Inputs:
        f: scalar field.
        vars_: variable symbols.
        point: tuple coordinates.

    Output:
        str: "local_min", "local_max", "saddle", or "inconclusive".

    Assumptions:
        Hessian is evaluable at point.
    """

    H = hessian(f, vars_)
    H0 = H.subs(dict(zip(vars_, point)))
    # H0 is symmetric, so every root of its characteristic polynomial is real and
    # Descartes' rule of signs counts the positive eigenvalues exactly.
    coeffs = [sp.simplify(c) for c in H0.charpoly().all_coeffs()]
    n = H0.rows
    zero = 0
    while zero < n and coeffs[-1 - zero] == 0:
        zero += 1
    signs = [bool(c > 0) for c in coeffs if c != 0]
    positive = sum(a != b for a, b in zip(signs, signs[1:]))
    negative = n - zero - positive
    if positive == n:
        return "local_min"
    if negative == n:
        return "local_max"
    if positive and negative:
        return "saddle"
    return "inconclusive"


def lagrange_multipliers(f, constraints, vars_):
    """Solve constrained extrema using Lagrange multipliers.

    Mathematical definition:
        ∇f = Σ_i λ_i ∇g_i with g_i(x)=0.

    Inputs:
        f: objective scalar expression/callable.
        constraints: list of constraint expressions g_i=0.
        vars_: optimization variables.

    Output:
        List of solutions for vars and multipliers.

    Assumptions:
        Constraints are differentiable and solvable symbolically.
    """

    vars_ = tuple(vars_)
    lambdas = sp.symbols(f"lambda0:{len(constraints)}")
    fexpr = sp.sympify(f(*vars_)) if callable(f) else sp.sympify(f)
    gexprs = [sp.sympify(g(*vars_)) if callable(g) else sp.sympify(g) for g in constraints]

    eqs = []
    for i, var in enumerate(vars_):
        lhs = sp.diff(fexpr, var)
        rhs = sum(lambdas[j] * sp.diff(gexprs[j], var) for j in range(len(gexprs)))
        eqs.append(sp.Eq(lhs, rhs))
    eqs.extend(sp.Eq(g, 0) for g in gexprs)
    return sp.solve(eqs, (*vars_, *lambdas), dict=True)
