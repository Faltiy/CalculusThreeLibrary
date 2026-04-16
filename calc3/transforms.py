"""Coordinate transformations and Jacobians for Calc III coordinate systems."""

from __future__ import annotations

from typing import Tuple

import sympy as sp


def cartesian_to_polar(x, y):
    """Convert Cartesian (x,y) to polar (r,theta).

    Definition:
        r=sqrt(x^2+y^2), theta=atan2(y,x).
    """

    return sp.sqrt(x**2 + y**2), sp.atan2(y, x)


def polar_to_cartesian(r, theta):
    """Convert polar (r,theta) to Cartesian (x,y)."""

    return r * sp.cos(theta), r * sp.sin(theta)


def cartesian_to_cylindrical(x, y, z):
    """Convert Cartesian (x,y,z) to cylindrical (r,theta,z)."""

    r, theta = cartesian_to_polar(x, y)
    return r, theta, z


def cylindrical_to_cartesian(r, theta, z):
    """Convert cylindrical (r,theta,z) to Cartesian (x,y,z)."""

    x, y = polar_to_cartesian(r, theta)
    return x, y, z


def cartesian_to_spherical(x, y, z):
    """Convert Cartesian (x,y,z) to spherical (rho,theta,phi).

    Convention:
        rho radial distance, theta azimuth, phi angle from +z axis.
    """

    rho = sp.sqrt(x**2 + y**2 + z**2)
    theta = sp.atan2(y, x)
    phi = sp.acos(z / rho)
    return rho, theta, phi


def spherical_to_cartesian(rho, theta, phi):
    """Convert spherical (rho,theta,phi) to Cartesian (x,y,z)."""

    x = rho * sp.sin(phi) * sp.cos(theta)
    y = rho * sp.sin(phi) * sp.sin(theta)
    z = rho * sp.cos(phi)
    return x, y, z


def jacobian_determinant(from_vars, to_exprs):
    """Compute Jacobian determinant for transformation x= x(u), ...

    Inputs:
        from_vars: source variables (u,v,...) as symbols.
        to_exprs: target expressions in source vars.

    Output:
        Determinant |∂(to_exprs)/∂(from_vars)|.
    """

    J = sp.Matrix(to_exprs).jacobian(sp.Matrix(from_vars))
    return sp.simplify(sp.det(J))


def jacobian_polar():
    """Return Jacobian determinant for polar -> Cartesian (x,y)."""

    r, th = sp.symbols("r theta")
    x, y = polar_to_cartesian(r, th)
    return jacobian_determinant((r, th), (x, y))


def jacobian_cylindrical():
    """Return Jacobian determinant for cylindrical -> Cartesian."""

    r, th, z = sp.symbols("r theta z")
    x, y, zc = cylindrical_to_cartesian(r, th, z)
    return jacobian_determinant((r, th, z), (x, y, zc))


def jacobian_spherical():
    """Return Jacobian determinant for spherical -> Cartesian."""

    rho, th, ph = sp.symbols("rho theta phi")
    x, y, z = spherical_to_cartesian(rho, th, ph)
    return jacobian_determinant((rho, th, ph), (x, y, z))
