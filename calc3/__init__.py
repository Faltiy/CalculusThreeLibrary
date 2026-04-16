"""calc3: Multivariable and vector calculus toolkit (symbolic + numerical)."""

try:
    from .curves import ParametricCurve
    from .integrals import double_integral, line_integral_scalar, line_integral_vector, triple_integral
    from .optimization import critical_points, lagrange_multipliers, second_derivative_test
    from .scalar import directional_derivative, hessian, laplacian, linear_approximation, partial_derivative, tangent_plane
    from .surfaces import ParametricSurface, surface_integral_flux, surface_integral_scalar
    from .transforms import (
        cartesian_to_cylindrical,
        cartesian_to_polar,
        cartesian_to_spherical,
        cylindrical_to_cartesian,
        jacobian_cylindrical,
        jacobian_determinant,
        jacobian_polar,
        jacobian_spherical,
        polar_to_cartesian,
        spherical_to_cartesian,
    )
    from .vector import (
        cross,
        curl,
        distance_point_line,
        distance_point_plane,
        distance_points,
        divergence,
        dot,
        gradient,
        line_from_point_direction,
        norm,
        plane_from_point_normal,
        projection,
        scalar_triple,
    )
    from .vector_fields import (
        conservative_line_integral,
        is_conservative,
        potential_function,
        verify_divergence_theorem,
        verify_green,
        verify_stokes,
    )
except ModuleNotFoundError as exc:
    missing = exc.name or "a required package"
    raise ModuleNotFoundError(
        "calc3 requires optional runtime dependencies that are not installed. "
        f"Missing package: {missing}. Install with: pip install calc3[sci] "
        "or pip install sympy numpy scipy"
    ) from exc

__all__ = [
    "ParametricCurve",
    "ParametricSurface",
    "dot",
    "cross",
    "scalar_triple",
    "norm",
    "projection",
    "line_from_point_direction",
    "plane_from_point_normal",
    "distance_points",
    "distance_point_line",
    "distance_point_plane",
    "gradient",
    "divergence",
    "curl",
    "partial_derivative",
    "hessian",
    "directional_derivative",
    "tangent_plane",
    "laplacian",
    "linear_approximation",
    "critical_points",
    "second_derivative_test",
    "lagrange_multipliers",
    "line_integral_scalar",
    "line_integral_vector",
    "double_integral",
    "triple_integral",
    "surface_integral_scalar",
    "surface_integral_flux",
    "is_conservative",
    "potential_function",
    "conservative_line_integral",
    "verify_green",
    "verify_stokes",
    "verify_divergence_theorem",
    "cartesian_to_polar",
    "polar_to_cartesian",
    "cartesian_to_cylindrical",
    "cylindrical_to_cartesian",
    "cartesian_to_spherical",
    "spherical_to_cartesian",
    "jacobian_determinant",
    "jacobian_polar",
    "jacobian_cylindrical",
    "jacobian_spherical",
]
