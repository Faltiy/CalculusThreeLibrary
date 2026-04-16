"""Scalar-field operations for multivariable calculus."""

from __future__ import annotations

from typing import Callable, Sequence, Union

import numpy as np
import sympy as sp

from .vector import gradient

Number = Union[int, float, complex, sp.Expr]
_DEFAULT_VARS_3D = sp.symbols("x y z")


def _coerce_scalar_field(f, vars_):
    if callable(f):
        return sp.sympify(f(*vars_))
    return sp.sympify(f)


def partial_derivative(
    f: Union[Callable[..., Number], Number],
    var: sp.Symbol,
    order: int = 1,
    vars_: Sequence[sp.Symbol] = _DEFAULT_VARS_3D,
):
    """Compute an n-th order partial derivative ∂^n f/∂var^n.

    Inputs:
        f: scalar field callable or SymPy expression.
        var: differentiation variable.
        order: derivative order (positive integer).
        vars_: symbols used for callable coercion.

    Output:
        SymPy expression.

    Assumptions:
        f is differentiable to requested order.
    """

    expr = _coerce_scalar_field(f, tuple(vars_))
    return sp.diff(expr, var, order)


def hessian(
    f: Union[Callable[..., Number], Number], vars_: Sequence[sp.Symbol] = _DEFAULT_VARS_3D
) -> sp.Matrix:
    """Compute Hessian matrix H(f).

    Mathematical definition:
        H_ij = ∂²f / (∂x_i ∂x_j).

    Inputs:
        f: scalar field callable or SymPy expression.
        vars_: variable sequence.

    Output:
        SymPy Matrix of second partial derivatives.

    Assumptions:
        f is C² in region of interest.
    """

    vars_ = tuple(vars_)
    expr = _coerce_scalar_field(f, vars_)
    return sp.hessian(expr, vars_)


def directional_derivative(
    f: Union[Callable[..., Number], Number],
    direction,
    vars_: Sequence[sp.Symbol] = _DEFAULT_VARS_3D,
    point: Sequence[float] | None = None,
):
    """Compute directional derivative D_u f = ∇f·u_hat.

    Inputs:
        f: scalar field callable or SymPy expression.
        direction: direction vector u.
        vars_: variable symbols.
        point: optional point for numerical evaluation.

    Output:
        Symbolic expression or float.

    Assumptions:
        direction is non-zero; f differentiable.
    """

    u = sp.Matrix(direction)
    uhat = u / sp.sqrt(u.dot(u))
    g = gradient(f, vars_)
    expr = sp.simplify(g.dot(uhat))
    if point is None:
        return expr
    return float(expr.subs(dict(zip(vars_, point))))


def tangent_plane(
    f: Union[Callable[..., Number], Number],
    point: Sequence[float],
    vars_: Sequence[sp.Symbol] = sp.symbols("x y"),
) -> sp.Expr:
    """Compute tangent plane z = L(x,y) for z=f(x,y) at (x0,y0).

    Mathematical definition:
        L(x,y)=f(a,b)+f_x(a,b)(x-a)+f_y(a,b)(y-b).

    Inputs:
        f: scalar function of two variables.
        point: (a,b).
        vars_: coordinate symbols (x,y).

    Output:
        SymPy expression L(x,y).

    Assumptions:
        f is differentiable near (a,b).
    """

    x, y = vars_
    a, b = point
    expr = _coerce_scalar_field(f, vars_)
    fx, fy = sp.diff(expr, x), sp.diff(expr, y)
    return sp.simplify(expr.subs({x: a, y: b}) + fx.subs({x: a, y: b}) * (x - a) + fy.subs({x: a, y: b}) * (y - b))


def laplacian(
    f: Union[Callable[..., Number], Number], vars_: Sequence[sp.Symbol] = _DEFAULT_VARS_3D, point=None
):
    """Compute Laplacian Δf = ∇·∇f.

    Inputs:
        f: scalar field callable or SymPy expression.
        vars_: coordinate symbols.
        point: optional numerical point for evaluation.

    Output:
        SymPy expression or float.

    Assumptions:
        f is twice continuously differentiable.
    """

    vars_ = tuple(vars_)
    expr = _coerce_scalar_field(f, vars_)
    lap = sp.simplify(sum(sp.diff(expr, v, 2) for v in vars_))
    if point is None:
        return lap
    return float(lap.subs(dict(zip(vars_, point))))


def linear_approximation(
    f: Union[Callable[..., Number], Number],
    point: Sequence[float],
    vars_: Sequence[sp.Symbol] = _DEFAULT_VARS_3D,
):
    """Compute linearization L(p)=f(a)+∇f(a)·(x-a).

    Inputs:
        f: scalar field.
        point: base point a.
        vars_: variable symbols.

    Output:
        SymPy expression linear approximation.

    Assumptions:
        f differentiable near base point.
    """

    vars_ = tuple(vars_)
    expr = _coerce_scalar_field(f, vars_)
    subs = dict(zip(vars_, point))
    base = expr.subs(subs)
    grad = sp.Matrix([sp.diff(expr, v).subs(subs) for v in vars_])
    x = sp.Matrix(vars_)
    a = sp.Matrix(point)
    return sp.simplify(base + grad.dot(x - a))
