import math
import unittest

import sympy as sp

from calc3 import (
    ParametricCurve,
    ParametricSurface,
    conservative_line_integral,
    double_integral,
    is_conservative,
    line_integral_scalar,
    line_integral_vector,
    potential_function,
    second_derivative_test,
    surface_integral_flux,
    surface_integral_scalar,
    triple_integral,
    verify_divergence_theorem,
    verify_green,
    verify_stokes,
)

x, y, z, t, u, v = sp.symbols("x y z t u v")
CIRCLE = ParametricCurve(lambda a: (sp.cos(a), sp.sin(a)), t=t)
SEGMENT = ParametricCurve(lambda a: (a, 0, 0), t=t)
SPHERE = ParametricSurface(
    lambda a, b: (sp.sin(a) * sp.cos(b), sp.sin(a) * sp.sin(b), sp.cos(a)), u=u, v=v
)
SPHERE_BOUNDS = ((0, sp.pi), (0, 2 * sp.pi))


class TestIntegration(unittest.TestCase):
    def test_numeric_fallback_without_closed_form(self):
        # Reference values from mpmath quadrature.
        sine = ParametricCurve(lambda a: (a, sp.sin(a), 0), t=t)
        expected = float(sp.Integral(sp.sqrt(1 + sp.cos(t) ** 2), (t, 0, 1)).evalf())
        self.assertAlmostEqual(sine.arc_length(0, 1), expected, places=9)

        expected = float(sp.Integral(sp.exp(sp.sin(t)), (t, 0, 1)).evalf())
        self.assertAlmostEqual(line_integral_scalar(sp.exp(sp.sin(x)), SEGMENT, (0, 1)), expected, places=9)

    def test_numeric_double_integral_with_variable_bounds(self):
        f = lambda a, b: math.exp(a) * b
        exact = float(double_integral(sp.exp(x) * y, (0, 1), (0, x)))
        self.assertAlmostEqual(double_integral(f, (0, 1), (0, x)), exact, places=9)

    def test_numeric_triple_integral_with_variable_bounds(self):
        f = lambda a, b, c: math.exp(a) * b * c
        exact = float(triple_integral(sp.exp(x) * y * z, (0, 1), (0, x), (0, x + y)))
        self.assertAlmostEqual(triple_integral(f, (0, 1), (0, x), (0, x + y)), exact, places=8)

    def test_fallback_can_be_disabled(self):
        result = line_integral_scalar(sp.exp(sp.sin(x)), SEGMENT, (0, 1), numeric_fallback=False)
        self.assertTrue(result.has(sp.Integral))

    def test_numeric_only_callables(self):
        self.assertAlmostEqual(
            line_integral_scalar(lambda a, b, c: math.exp(a), SEGMENT, (0, 1)), math.e - 1, places=9
        )
        self.assertAlmostEqual(
            line_integral_vector(lambda a, b, c: (math.exp(a), 0, 0), SEGMENT, (0, 1)), math.e - 1, places=9
        )

    def test_planar_curves(self):
        self.assertEqual(line_integral_vector((-y, x), CIRCLE, (0, 2 * sp.pi)), 2 * sp.pi)
        self.assertEqual(line_integral_scalar(x**2, CIRCLE, (0, 2 * sp.pi)), sp.pi)

    def test_symbols_with_assumptions(self):
        xr, yr = sp.symbols("x y", real=True)
        self.assertEqual(line_integral_vector((-yr, xr), CIRCLE, (0, 2 * sp.pi)), 2 * sp.pi)

    def test_sphere(self):
        self.assertEqual(SPHERE.surface_area(*SPHERE_BOUNDS), 4 * sp.pi)
        self.assertEqual(sp.simplify(surface_integral_scalar(z**2, SPHERE, *SPHERE_BOUNDS)), 4 * sp.pi / 3)
        self.assertEqual(surface_integral_flux((x, y, z), SPHERE, *SPHERE_BOUNDS), 4 * sp.pi)
        self.assertEqual(
            surface_integral_flux((x, y, z), SPHERE, *SPHERE_BOUNDS, orientation="inward"), -4 * sp.pi
        )

    def test_surface_parameters_named_like_coordinates(self):
        swapped = ParametricSurface(lambda a, b: (b, a, 0), u=x, v=y)
        self.assertEqual(surface_integral_scalar(x**2, swapped, (0, 1), (0, 2)), sp.Rational(8, 3))


class TestFieldsAndOptimization(unittest.TestCase):
    def test_conservative(self):
        self.assertTrue(is_conservative((2 * x * y, x**2), (x, y)))
        self.assertFalse(is_conservative((-y, x), (x, y)))
        self.assertTrue(is_conservative((y * z, x * z, x * y)))
        self.assertEqual(conservative_line_integral((2 * x * y, x**2), (0, 0), (2, 3), (x, y)), 12)

    def test_potential(self):
        phi = potential_function((y * z, x * z, x * y + 1))
        self.assertEqual([sp.diff(phi, s) for s in (x, y, z)], [y * z, x * z, x * y + 1])
        with self.assertRaises(ValueError):
            potential_function((-y, x, 0))

    def test_second_derivative_test(self):
        at = (0, 0, 0)
        q = x**2 + y**2 + z**2 + x * y / 2 + y * z / 3 + x * z / 5
        self.assertEqual(second_derivative_test(q, (x, y, z), at), "local_min")
        self.assertEqual(second_derivative_test(-q, (x, y, z), at), "local_max")
        self.assertEqual(second_derivative_test(q - 5 * z**2, (x, y, z), at), "saddle")
        self.assertEqual(second_derivative_test(x**2 - y**2, (x, y, z), at), "saddle")
        self.assertEqual(second_derivative_test(x**2 + y**4, (x, y), (0, 0)), "inconclusive")
        self.assertEqual(second_derivative_test(x**4 + y**4, (x, y), (0, 0)), "inconclusive")

    def test_integral_theorems(self):
        half = sp.sqrt(1 - x**2)
        green = verify_green(-y, x, CIRCLE, (0, 2 * sp.pi), ((-1, 1), (-half, half)))
        self.assertAlmostEqual(float(green["line_circulation"]), 2 * math.pi, places=9)
        self.assertAlmostEqual(float(green["difference"]), 0, places=9)

        disk = ParametricSurface(lambda a, b: (a * sp.cos(b), a * sp.sin(b), 0), u=u, v=v)
        rim = ParametricCurve(lambda a: (sp.cos(a), sp.sin(a), 0), t=t)
        stokes = verify_stokes((-y, x, z), rim, (0, 2 * sp.pi), disk, (0, 1), (0, 2 * sp.pi))
        self.assertAlmostEqual(float(stokes["line_integral"]), 2 * math.pi, places=9)
        self.assertAlmostEqual(float(stokes["difference"]), 0, places=9)

        def face(r):
            return ParametricSurface(r, u=u, v=v)

        cube = [
            face(lambda a, b: (1, a, b)), face(lambda a, b: (0, b, a)),
            face(lambda a, b: (b, 1, a)), face(lambda a, b: (a, 0, b)),
            face(lambda a, b: (a, b, 1)), face(lambda a, b: (b, a, 0)),
        ]
        unit = [(0, 1)] * 6
        gauss = verify_divergence_theorem((x**2, y, z), cube, unit, unit, ((0, 1), (0, 1), (0, 1)))
        self.assertAlmostEqual(float(gauss["surface_flux"]), 3, places=9)
        self.assertAlmostEqual(float(gauss["difference"]), 0, places=9)


if __name__ == "__main__":
    unittest.main()
