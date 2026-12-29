# CalculusThreeLibrary

`calc3` is a university-level Calculus III toolkit covering multivariable calculus and vector calculus with both symbolic (SymPy) and numerical fallbacks.

## Install dependencies

### From source (recommended)

```bash
pip install -e .
```

### Or with requirements file

```bash
pip install -r requirements.txt
```

## Library layout

```text
calc3/
    __init__.py
    _integrate.py
    vector.py
    scalar.py
    curves.py
    surfaces.py
    integrals.py
    vector_fields.py
    transforms.py
    optimization.py
```

## Quick examples

```python
import sympy as sp
from calc3 import gradient, divergence, curl, laplacian

x, y, z = sp.symbols('x y z')
f = x**2 * y + sp.sin(z)
F = (x*y, y*z, z*x)

print(gradient(f, (x, y, z)))
print(divergence(F, (x, y, z)))
print(curl(F, (x, y, z)))
print(laplacian(f, (x, y, z)))
```

```python
import sympy as sp
from calc3 import ParametricCurve, line_integral_vector

x, y, z, t = sp.symbols('x y z t')
curve = ParametricCurve(lambda tt: (sp.cos(tt), sp.sin(tt), tt), t=t)
F = (y, -x, z)
print(line_integral_vector(F, curve, (0, 2*sp.pi)))
```

```python
import sympy as sp
from calc3 import ParametricSurface, surface_integral_flux

u, v, x, y, z = sp.symbols('u v x y z')
sphere_patch = ParametricSurface(lambda uu, vv: (
    sp.sin(uu)*sp.cos(vv),
    sp.sin(uu)*sp.sin(vv),
    sp.cos(uu)
), u=u, v=v)

F = (x, y, z)
flux = surface_integral_flux(F, sphere_patch, (0, sp.pi), (0, 2*sp.pi))
print(flux)
```

## Notes

- Most APIs accept either SymPy expressions or Python callables.
- Symbolic execution is attempted first, then numerical fallback is used when enabled.
- Integral-theorem verification helpers are provided in `calc3.vector_fields`.
- If imports fail due to missing dependencies, `calc3` raises a clear installation hint.

## Quality gates

```bash
python -m unittest discover -s tests -v
```

CI is configured in `.github/workflows/tests.yml` to run the unit suite on push/PR.

## Acknowledgments

Built with help from OpenAI Codex and Claude Code.
