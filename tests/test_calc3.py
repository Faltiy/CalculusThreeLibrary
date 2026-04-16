import importlib.util
import unittest

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_SYMPY = importlib.util.find_spec("sympy") is not None


@unittest.skipUnless(HAS_NUMPY and HAS_SYMPY, "numpy/sympy not installed")
class TestCalc3Symbolic(unittest.TestCase):
    def setUp(self):
        import sympy as sp

        self.sp = sp
        self.x, self.y, self.z, self.t, self.u, self.v = sp.symbols("x y z t u v")

    def test_vector_operators(self):
        from calc3 import curl, divergence, gradient, laplacian

        sp = self.sp
        x, y, z = self.x, self.y, self.z
        f = x**2 * y + z**3
        F = (x * y, y * z, z * x)

        self.assertEqual(gradient(f, (x, y, z)), sp.Matrix([2 * x * y, x**2, 3 * z**2]))
        self.assertEqual(divergence(F, (x, y, z)), x + y + z)
        self.assertEqual(curl(F, (x, y, z)), sp.Matrix([-y, -z, -x]))
        self.assertEqual(laplacian(f, (x, y, z)), 2 * y + 6 * z)

    def test_line_and_surface_integrals(self):
        from calc3 import ParametricCurve, ParametricSurface, line_integral_vector, surface_integral_flux

        sp = self.sp
        t, u, v, x, y, z = self.t, self.u, self.v, self.x, self.y, self.z
        curve = ParametricCurve(lambda tt: (sp.cos(tt), sp.sin(tt), 0), t=t)
        work = line_integral_vector((-y, x, 0), curve, (0, 2 * sp.pi))
        self.assertEqual(sp.simplify(work), 2 * sp.pi)

        unit_square = ParametricSurface(lambda uu, vv: (uu, vv, 0), u=u, v=v)
        flux = surface_integral_flux((x, y, 1), unit_square, (0, 1), (0, 1))
        self.assertEqual(sp.simplify(flux), 1)

    def test_transforms_and_optimization(self):
        from calc3 import (
            cartesian_to_spherical,
            critical_points,
            jacobian_cylindrical,
            lagrange_multipliers,
            second_derivative_test,
        )

        sp = self.sp
        x, y = self.x, self.y
        rho, theta, phi = cartesian_to_spherical(1, 1, 1)
        self.assertEqual(sp.simplify(rho), sp.sqrt(3))
        self.assertEqual(sp.simplify(theta), sp.pi / 4)
        self.assertEqual(sp.simplify(jacobian_cylindrical()), self.sp.symbols("r"))

        f = x**2 + y**2
        cps = critical_points(f, (x, y))
        self.assertEqual(cps, [{x: 0, y: 0}])
        self.assertEqual(second_derivative_test(f, (x, y), (0, 0)), "local_min")

        sol = lagrange_multipliers(f, [x + y - 1], (x, y))
        # Min on x+y=1 occurs at (1/2,1/2)
        self.assertTrue(any(s.get(x) == sp.Rational(1, 2) and s.get(y) == sp.Rational(1, 2) for s in sol))


if __name__ == "__main__":
    unittest.main()
