#!/usr/bin/env python3
"""Exact checks for focusing Davey-Stewartson II. Requires Python 3 and SymPy.

The first suite also uses the half-potential convention explained in
Appendix C. The sparse polynomial checks use the physical field.

These checks do not certify the analytic estimates or the theorems.
Run this file directly. Failures raise even when Python optimization is on.
"""

import sys
from collections import Counter
from fractions import Fraction as F

import sympy as sp

I = sp.I
pi = sp.pi
x, y, t = sp.symbols("x y t", real=True)
r, rho = sp.symbols("r rho", positive=True)
nchecks = 0


def zero(label, expression):
    global nchecks
    entries = list(expression) if isinstance(expression, sp.MatrixBase) else [expression]
    for entry in entries:
        residual = sp.cancel(sp.expand(entry))
        if residual != 0:
            residual = sp.simplify(residual)
        if residual != 0:
            raise AssertionError(f"{label} failed with residual {residual}")
    nchecks += 1


def H(f):
    return sp.diff(f, x, 2) - sp.diff(f, y, 2)


def lap(f):
    return sp.diff(f, x, 2) + sp.diff(f, y, 2)


def dsii_checks():
    u = 2 * rho / (rho**2 + x**2 + y**2)
    potential = sp.log(rho**2 + x**2 + y**2)
    zero("elliptic potential", lap(potential) - u**2)
    zero("focusing stationary wave", H(u) + 2 * u * H(potential))
    # A sign error must be detectable even though H vanishes on x = y.
    opposite = (H(u) - 2 * u * H(potential)).subs({x: 1, y: 0, rho: 1})
    zero("opposite sign control", opposite - 4)
    radial_density = 2 * pi * r * (2 * rho / (rho**2 + r**2)) ** 2
    zero("lump mass", sp.integrate(radial_density, (r, 0, sp.oo)) - 4 * pi)
    zero("mass inside width", sp.integrate(radial_density, (r, 0, rho)) - 2 * pi)
    zeta, eta = sp.symbols("zeta eta", real=True)
    zero("order zero multiplier",
         (zeta - I * eta)/(zeta + I * eta) + (zeta + I * eta)/(zeta - I * eta)
         - 2 * (zeta**2 - eta**2) / (zeta**2 + eta**2))
    # Differentiate the entire moving profile, including its phase.
    phase = zeta * x + eta * y - t * (zeta**2 - eta**2)
    a, b = x - 2 * t * zeta, y + 2 * t * eta
    moved = u.subs({x: a, y: b})
    wave = moved * sp.exp(I * phase)
    residual = (I * sp.diff(wave, t) + H(wave)) / sp.exp(I * phase)
    zero("Galilean wave", residual + 2 * moved * H(potential).subs({x: a, y: b}))


def conformal_checks():
    b, ax, ay = sp.symbols("b ax ay", real=True, nonzero=True)
    L = 1 + b * t
    s = t / L
    h = x**2 - y**2
    chi = b * h / (4 * L)
    zero("time change", sp.diff(s, t) - L**-2)
    zero("endpoint", s - 1/b + 1/(b * L))
    # Check a basis spanning the value, first time and spatial derivatives
    # and all second spatial derivatives of a general test function at a point.
    for j, poly in enumerate([1, t, x, y, x**2, x*y, y**2]):
        v = sp.sympify(poly)
        subs = {t: s, x: x/L, y: y/L}
        w = v.subs(subs, simultaneous=True) * sp.exp(I * chi)/L
        res = (I * sp.diff(w, t) + H(w)) / sp.exp(I * chi)
        expected = (I * sp.diff(v, t) + H(v)).subs(subs, simultaneous=True) / L**3
        zero(f"conformal derivative {j}", res - expected)
    ell_x, ell_y = b * ax / 2, -b * ay / 2
    zero("moving phase", chi - (ell_x*x + ell_y*y - t*(ell_x**2-ell_y**2)
         - b*(ax**2-ay**2)/4 + b*((x-L*ax)**2-(y-L*ay)**2)/(4*L)))
    zero("radiation Fourier phase", (chi - h/(4*t)).subs({x: 2*t*ax, y: -2*t*ay})
         + s * (ax**2 - ay**2))
    zero("transverse limit", L**2*(s-1/b)**2 - 1/b**2)
    zero("quadratic contact", L*(s-1/b)**2 - 1/(b**2 * L))
    source_phase = b*(ax**2-ay**2)/4
    pulled = chi + ((x/L-ax)**2-(y/L-ay)**2)/(4*s)
    free = ((x-ax)**2-(y-ay)**2)/(4*t) + source_phase
    zero("free propagator across the coordinate change", pulled-free)
    zero("absolute prefactor squared", (L*s)**2-t**2)
    zero("negative dilation sign",
         (sp.Abs(L)*sp.Abs(s) - sp.Abs(t)).subs({b: 2, t: -1}))


def dirac_checks():
    # The independent symbols with subscript c stand for complex conjugates.
    f, g, fc, gc, a, ac, da = sp.symbols("f g fc gc a ac da")
    v, vc, w, wc, h, hc = sp.symbols("v vc w wc h hc")
    zf, zg, zfc, zgc = sp.symbols("zf zg zfc zgc")
    W, Wstar = sp.Matrix([f, g]), sp.Matrix([[fc, gc]])
    ZW, ZWstar = sp.Matrix([zf, zg]), sp.Matrix([[zfc, zgc]])
    BW = a * sp.Matrix([gc, -fc])
    ZBW = da * sp.Matrix([gc, -fc]) - a*ac*W
    norm = (Wstar*W)[0]
    zero("orthogonality", (Wstar*BW)[0])
    lhs = ((ZWstar*ZW)[0] + (Wstar*ZBW)[0]) / norm
    lhs -= (Wstar*ZW)[0]*((ZWstar*W)[0] + (Wstar*BW)[0])/norm**2
    projection = sp.eye(2) - W*Wstar/norm
    zero("log norm curvature", lhs - (ZWstar*projection*ZW)[0]/norm + a*ac)
    # Here (f,g) is the original column, with g no longer conjugated.
    delta = -vc*h*g + wc*hc*f
    delta_c = -v*hc*gc + w*h*fc
    zero("adjoint collinearity", sp.diff(delta+delta_c, hc) - (f*wc - gc*v))
    beta = sp.Matrix([[v, -wc], [w, vc]])
    beta_star = sp.Matrix([[vc, wc], [-w, v]])
    zero("quaternionic singular values", beta_star*beta - (v*vc + w*wc)*sp.eye(2))
    # Independent variables for the two spatial Wirtinger jets of e1.
    e1, et, eb, ebb, ezz, A1b, BA1b, ZA1 = sp.symbols("e1 et eb ebb ezz A1b BA1b ZA1")
    Be2 = -I*ebb + eb*A1b + e1*BA1b
    residual = et - 2*I*ezz + 2*I*ebb + 4*Be2 - 4*ZA1*e1 - 4*eb*A1b
    zero("time coefficient", residual - (et - 2*I*(ezz+ebb) + 4*e1*(BA1b-ZA1)))
    k, kc, z, zc = sp.symbols("k kc z zc")
    logA = -I*(k*z + kc*zc) + 2*I*t*(k**2+kc**2)
    for diff, m1, m2 in [(z,I*k,0), (zc,0,-I*kc), (t,-2*I*k**2,2*I*kc**2)]:
        zero(f"d-bar product rule {diff}", sp.diff(logA,diff) - m2 + m1)
        zero(f"d-bar commutation {diff}", sp.Matrix([sp.diff(m1,kc), sp.diff(m2,k)]))
    # The uncut lump's exceptional spinor at zero spectral parameter.
    q = 1 / (1 + x*x + y*y)
    g0 = -(x + I*y)*q
    zero("threshold B equation", (sp.diff(q,x) + I*sp.diff(q,y))/2 - q*g0)
    zero("threshold Z equation", (sp.diff(g0,x) - I*sp.diff(g0,y))/2 + q*q)


def radial_checks():
    alpha = sp.Function("alpha")(r)
    l = sp.Function("l")(r)
    c, s = sp.cos(alpha), sp.sin(alpha)
    p = (sp.diff(alpha, r) + s*c/r)/2
    def derivative(f):
        return sp.diff(f,r).subs(sp.diff(l,r), -l*s**2/r)
    f, g = l*c, -l*s
    zero("radial first equation", sp.trigsimp(derivative(f)/2 - p*g))
    zero("radial second equation", sp.trigsimp((derivative(g) + g/r)/2 + p*f))
    zero("uncut radial potential", p.subs(alpha, sp.atan(r)).doit() - 1/(1+r**2))
    theta = sp.Symbol("theta", real=True)
    for j in [1,2]:
        main = sp.cos(2*theta)**j * sp.cos(2*j*theta)
        zero(f"shell response {j}", sp.integrate(main,(theta,0,2*pi))-pi/2**(j-1))
    zero("shell separation",
         sp.integrate(sp.cos(2*theta)*sp.cos(4*theta),(theta,0,2*pi)))
    exterior = sp.exp(-3*I*theta)
    zero("third moment response",
         sp.integrate(exterior*sp.exp(2*I*theta)*sp.exp(I*theta),(theta,0,2*pi))-2*pi)
    zero("third moment angular separation",
         sp.integrate(exterior*sp.cos(2*theta),(theta,0,2*pi)))


def determinant_checks():
    # A disjoint pair of grids keeps the Cauchy commutator exact.
    # This tests matrix algebra, without treating a quadrature as a proof.
    X = [1+I, -2+I]
    Y = [-1-I, 2+3*I, 3-I]
    m, n = len(X), len(Y)
    C = sp.Matrix(m, n, lambda i,j: 1/(X[i] - Y[j]))
    Cc = sp.Matrix(n, m, lambda j,i: 1/sp.conjugate(Y[j] - X[i]))
    Xd, Yd = sp.diag(*X), sp.diag(*Y)
    zero("Cauchy commutator", Xd*C-C*Yd-sp.ones(m,n))
    zero("conjugate commutator",
         Yd.conjugate()*Cc-Cc*Xd.conjugate()-sp.ones(n,m))
    # Formal first and mixed derivatives in k and bar(k).
    A = sp.diag(I, 1-I, 2+I) / 3
    B = sp.diag(2, 1+I) / 4
    Ak, Ab = -I*Yd*A, -I*Yd.conjugate()*A
    Bk, Bb = I*Xd*B, I*Xd.conjugate()*B
    Akb, Bkb = -Yd*Yd.conjugate()*A, -Xd*Xd.conjugate()*B
    S = -C*A*Cc*B
    Sk = -C*(Ak*Cc*B + A*Cc*Bk)
    Sb = -C*(Ab*Cc*B + A*Cc*Bb)
    Skb = -C*(Akb*Cc*B + Ak*Cc*Bb + Ab*Cc*Bk + A*Cc*Bkb)
    arow = sp.ones(1,n)*A
    brow = sp.ones(1,m)*B
    one, other = sp.ones(m,1), sp.ones(n,1)
    zero("rank one spectral derivative", Sb - I*C*A*other*brow)
    P = (sp.eye(m)-S).inv()
    zero("regularized log derivative",
         sp.trace((sp.eye(m)-P)*Sb) + I*(brow*(P-sp.eye(m))*C*A*other)[0])
    # The two grid factors are independent in this finite identity.
    joint = -sp.trace(P*Sk*P*Sb) + sp.trace((sp.eye(m)-P)*Skb)
    dual = (sp.eye(n) + Cc*B*C*A).inv()
    core = (brow*P*one)[0] * (arow*dual*other)[0]
    linear = (brow*one)[0] * (arow*other)[0]
    zero("mixed log derivative including subtraction", joint - core + linear)
    # Independent exact determinant test through a singular matrix.
    a,b,c,d = sp.symbols("a b c d", real=True)
    T = sp.Matrix([[a+I*b, c-I*d],[-1+I*d, 2*a+I*c]])
    block = sp.eye(2).row_join(-T).col_join(T.conjugate().row_join(sp.eye(2)))
    scalar = sp.eye(2)+T*T.conjugate()
    zero("two block determinant", block.det() - scalar.det())
    zero("two by two trace correction",
         scalar.det() - 1 - sp.trace(T*T.conjugate()) - T.det()*T.det().conjugate())
    J = sp.Matrix([[0, 1], [-1, 0]])
    zero("singular focusing block", sp.eye(2) + J*J.conjugate())

    e = sp.Symbol("e")
    B0 = sp.Matrix([[a,b],[c,d]])
    varying = B0 + e * sp.ones(2,1)*sp.Matrix([[2,I]])
    zero("first Fredholm minor", sp.diff(varying.det(), e)
         - (sp.Matrix([[2,I]])*B0.adjugate()*sp.ones(2,1))[0])


def profile_checks():
    r2 = x**2+y**2
    # Algebraic models of the rescaled curvature equation, with no assertion of dynamic realization.
    for degree in range(1,6):
        P = 1 + r2**degree
        normM = degree**2 * r2**(degree-1)
        zero(f"polynomial curvature {degree}",
             P*lap(P) - sp.diff(P,x)**2 - sp.diff(P,y)**2 - 4*normM)
        mass_up_to_r = pi*degree*r**(2*degree)/(1+r**(2*degree))
        density = 2*pi*r*normM.subs({x:r,y:0}) / P.subs({x:r,y:0})**2
        zero(f"polynomial radial density {degree}", sp.diff(mass_up_to_r,r) - density)
        zero(f"integer mass {degree}", sp.limit(mass_up_to_r,r,sp.oo)-pi*degree)
        shifted = r2**degree
        for _ in range(degree-1):
            shifted = lap(shifted)
        zero(f"centering matrix {degree}",
             sp.hessian(shifted,(x,y)) - 2*4**(degree-1)*sp.factorial(degree)**2*sp.eye(2))
    # A parent with one child of order 2 and two remaining units of mass.
    base = ((x-1)**2 + y*y)**2
    P = base * (1 + r2**2)
    zero("mass balance with a child",
         P*lap(P)-sp.diff(P,x)**2-sp.diff(P,y)**2-16*base**2*r2)
    # Verify the smooth radial determinant numerator identity for an exact scale.
    D = r2 + rho**2
    zero("simple minimum", D*lap(D)-sp.diff(D,x)**2-sp.diff(D,y)**2-4*rho**2)


def symbolic_checks():
    start = nchecks
    for run, expected in [(dsii_checks, 7), (conformal_checks, 16),
                          (dirac_checks, 13), (radial_checks, 8),
                          (determinant_checks, 9), (profile_checks, 22)]:
        before = nchecks
        run()
        count = nchecks - before
        if count != expected:
            raise AssertionError(f"{run.__name__}: expected {expected}, ran {count}")
        print(f"PASS  {run.__name__}  ({count})")
    total = nchecks - start
    if total != 75:
        raise AssertionError(f"expected 75 core checks, ran {total}")
    print(f"PASS  {total}/75 core symbolic checks, SymPy {sp.__version__}")


def normalization_checks():
    # Convert determinant identities in the half-potential convention
    # into those for the unitary Fourier normalization of the paper.
    u, v, c, length = sp.symbols("u v c length", positive=True)
    xi, eta = sp.symbols("xi eta", real=True)
    kx, ky = xi/2, -eta/2
    zero("complex and real modulation",
         2*(kx*x - ky*y) - xi*x - eta*y)
    zero("quadratic multiplier",
         4*(kx**2 - ky**2) - (xi**2 - eta**2))
    zero("area factor", sp.det(sp.Matrix([2*x, -2*y]).jacobian([x,y])) + 4)
    test = sp.Function("D")
    zero("curvature conversion", lap(test(2*x, -2*y)) -
         4*(sp.diff(test(u,v),u,2)+sp.diff(test(u,v),v,2)).subs({u:2*x,v:-2*y}))
    s = -1/(4*t)
    zero("reciprocal derivative", sp.diff(s,t) - 1/(4*t**2))
    zero("profile velocity phase", (x*x-y*y)/(4*t)
         - (xi*x+eta*y - t*(xi**2-eta**2) + ((x-2*t*xi)**2-(y+2*t*eta)**2)/(4*t)))
    zero("physical squared width", (2*t)**2 * (c*s)**2 - c**2/4)
    zero("physical quadratic contact", (2*t)**2 * (c*s**2)**2 - c**2/(64*t**2))
    D = c * (length**2 + x*x + y*y)
    zero("physical numerator", D*lap(D)-sp.diff(D,x)**2-sp.diff(D,y)**2
         - (2*c*length)**2)


# Independent sparse polynomial arithmetic for the physical normalization.
class Poly:
    """Sparse Q[i] polynomials. e and E denote inverse plane waves."""
    def __init__(self, terms=0):
        if isinstance(terms, dict):
            self.d = {k: v for k, v in terms.items() if v}
        elif isinstance(terms, Poly):
            self.d = terms.d
        else:
            self.d = {(): F(terms)} if terms else {}

    def __add__(self, other):
        out = self.d.copy()
        for key, value in Poly(other).d.items():
            out[key] = out.get(key, 0) + value
        return Poly(out)

    __radd__ = __add__

    def __neg__(self):
        return Poly({k: -v for k, v in self.d.items()})

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    def __mul__(self, other):
        out = {}
        right = Poly(other).d
        for left, s in self.d.items():
            for r, t in right.items():
                terms = list(left + r)
                value = s * t
                if terms.count("i") == 2:
                    terms.remove("i")
                    terms.remove("i")
                    value = -value
                while "E" in terms and "e" in terms:
                    terms.remove("E")
                    terms.remove("e")
                key = tuple(sorted(terms))
                out[key] = out.get(key, 0) + value
        return Poly(out)

    __rmul__ = __mul__

    def __pow__(self, n):
        if not isinstance(n, int) or n < 0:
            raise ValueError("only nonnegative powers")
        out = Poly(1)
        for _ in range(n):
            out *= self
        return out

    def deriv(self, values):
        """Product rule, values contains derivatives of generators."""
        out = Poly()
        for key, coef in self.d.items():
            for j, name in enumerate(key):
                if name in values:
                    out += Poly({key[:j] + key[j+1:]: coef}) * values[name]
        return out

    def subst(self, table):
        out = Poly()
        for key, coef in self.d.items():
            term = Poly(coef)
            for name in key:
                term *= table.get(name, var(name))
            out += term
        return out


def var(name):
    return Poly({(name,): F(1)})


def symbols(names):
    return tuple(var(name) for name in names.split())


checks = Counter()


def check(group, name, left, right=0, equal=True):
    diff = Poly(left) - right
    if (not diff.d) != equal:
        raise AssertionError((group, name, diff.d))
    checks[group] += 1


i, z, Z, k, K, E, e = symbols("i z Z k K E e")
conj_vars = {"i": -i, "z": Z, "Z": z, "k": K, "K": k, "E": e, "e": E}


def bar(p):
    return Poly(p).subst(conj_vars)


def a(p):
    return Poly(p).deriv({"Z": 2, "E": -i*k*E, "e": i*k*e})


def b(p):
    return Poly(p).deriv({"z": 2, "E": -i*K*E, "e": i*K*e})


def quotient_d(num, den, op):
    """Numerator of op(num/den), with denominator den squared."""
    num, den = Poly(num), Poly(den)
    return op(num)*den - num*op(den)


def controls():
    s = var("s")
    for n in range(1, 13):
        h = 1 + (z*Z)**n
        q, f, g = 2*n*Z**(n-1), Poly(1), -z**n
        tag = str(n)
        check("finite", tag+" row 1", quotient_d(f, h, a), q*g)
        check("finite", tag+" row 2", quotient_d(g, h, b), -bar(q)*f)
        primitive_num, den = 4*n*s**n, 1+s**n
        radial = quotient_d(primitive_num, den, lambda v: v.deriv({"s": 1}))
        check("finite", tag+" mass density", radial.subst({"s": z*Z}), q*bar(q))
        # The numerator has no constant term and is 4n times (den-1).
        check("finite", tag+" endpoints", primitive_num, 4*n*(den-1))
        check("reject", tag+" wrong row sign", quotient_d(g, h, b), bar(q)*f, False)
    h, d = 1+z*Z, F(1, 2)*(z**2+Z**2)
    lap_log = quotient_d(b(h), h, a)
    d_log = F(1, 2)*(quotient_d(a(h), h, a)+quotient_d(b(h), h, b))
    # Numerator of op^2(2/h), with denominator h^3.
    def second(op):
        p = quotient_d(2, h, op)
        return op(p)*h - 2*p*op(h)
    d_q = F(1, 2)*(second(a)+second(b))
    check("stationary", "Delta log", lap_log, 4)
    check("stationary", "D log", d_log, -4*d)
    check("stationary", "DQ", d_q, 16*d)
    check("stationary", "PDE", d_q+4*d_log)
    check("reject", "opposite cubic sign", d_q-4*d_log, 0, False)


def geometric_checks():
    u, U, v, V, l, L, m, M = symbols("u U v V l L m M")
    conj_vars.update(dict(zip("u U v V l L m M".split(), (U, u, V, v, L, l, M, m))))
    # H=(u,v)+(l,m) conjugate(z), P=H/|H|^2.
    x, y = u+l*Z, v+m*Z
    r = x*bar(x)+y*bar(y)
    determinant = v*l-u*m
    check("geometry", "affine first row", quotient_d(x, r, a), 2*determinant*bar(y))
    check("geometry", "affine second row", quotient_d(y, r, a), -2*determinant*bar(x))
    check("geometry", "Gram determinant",
          (u*U+v*V)*(l*L+m*M)-(U*l+V*m)*(u*L+v*M),
          determinant*bar(determinant))
    check("geometry", "full kernel length", r.subst({"l": V, "L": v, "m": -U, "M": -u}),
          (u*U+v*V)*(1+z*Z))
    check("geometry", "full kernel phase", determinant.subst({"l": V, "m": -U}), u*U+v*V)
    # A formal first jet, with bP=(l,m), aP=q J P.
    q, Q, q_b = symbols("q Q q_b")
    rr = u*U+v*V
    av = {"u": q*V, "v": -q*U, "U": L, "V": M,
          "l": q_b*V-q*Q*u, "m": -q_b*U-q*Q*v}
    bv = {"u": l, "v": m, "U": Q*v, "V": -Q*u}
    br = rr.deriv(bv)
    check("geometry", "radial derivative", br, U*l+V*m)
    check("geometry", "log curvature numerator", br.deriv(av), l*L+m*M-q*Q*rr)
    check("geometry", "nonnegative remainder",
          rr*(l*L+m*M)-br*rr.deriv(av), determinant*bar(determinant))
    # Left multiplication by -q*j on pairs x+y*j and real adjoints.
    def multiply(left, right):
        x, y = left
        a0, b0 = right
        return (x*a0-y*bar(b0), x*b0+y*bar(a0))

    def operator(pair):
        return (q*bar(pair[1]), -q*bar(pair[0]))

    def real_pair(left, right):
        z0 = bar(left[0])*right[0]+bar(left[1])*right[1]
        return F(1, 2)*(z0+bar(z0))

    def wedge(pair, other):
        return pair[0]*other[1]-pair[1]*other[0]

    # Keep the complex proportionality factor distinct from the real C
    # in the projective change of variables and the c in the Lax pair.
    c, cbar = symbols("parallel_c parallel_cbar")
    conj_vars.update({"q": Q, "Q": q, "parallel_c": cbar, "parallel_cbar": c})
    check("conjugation", "parallel coefficient", bar(c), cbar)
    check("conjugation", "involution", bar(bar(c)), c)
    p, r = (u, v), (l, m)
    for idx in range(2):
        check("quaternion", "left action", multiply((Poly(), -q), p)[idx],
              operator(p)[idx])
        check("quaternion", "right linearity", operator(multiply(p, r))[idx],
              multiply(operator(p), r)[idx])
    check("quaternion", "skew adjoint",
          real_pair(operator(p), r)+real_pair(p, operator(r)))
    # In the determinant derivative take R=cP and bP=(l,m).
    cp = (c*u, c*v)
    check("quaternion", "parallel field determinant",
          wedge(r, cp)+wedge(p, operator(cp)),
          bar(c)*wedge(p, operator(p))-c*wedge(p, r))
    check("reject", "parallel field missing conjugation",
          wedge(p, operator(cp)), c*wedge(p, operator(p)), False)
    # z=1/w, Z=1/conjugate(w).  The pullback of a acts on functions of
    # (z,Z) as -Z^2 a. Include the holomorphic spinor factor z.
    aw = {name: -Z**2 * deriv for name, deriv in av.items()}
    aw.update({"Z": -2*Z**2})
    qstar = -z*Z*q
    check("geometry", "Kelvin first", (z*u).deriv(aw), qstar*bar(z*v))
    check("geometry", "Kelvin second", (z*v).deriv(aw), -qstar*bar(z*u))
    check("reject", "wrong Kelvin weight", (Z*u).deriv(aw), qstar*bar(Z*v), False)
    # The singular normalized solution for Q, clearing i*k
    # in the second row and -i*K in the first.
    h = 1+z*Z
    wnum = 2*E
    unum = -i*K*h + 2*Z
    check("geometry", "singular fiber first", quotient_d(unum, h, a), 2*E*bar(wnum))
    check("geometry", "singular fiber second", quotient_d(wnum, h, a), -2*E*bar(unum))
    s = var("s")
    check("geometry", "singular fiber fourth norm primitive",
          quotient_d(-F(1, 3), (1+s)**3, lambda p: p.deriv({"s": 1})), (1+s)**2)


def gauge_checks():
    f, g, q, Q, af, bg = symbols("f g q Q af bg")
    def ag(p):
        return p.deriv({"f": af, "E": -i*k*E, "e": i*k*e})
    def bgauge(p):
        return p.deriv({"g": bg, "E": -i*K*E, "e": i*K*e})
    check("gauge", "first row", ag(f)-E*q*e*g, af-q*g)
    check("gauge", "second row", E*(bgauge(e*g)+e*Q*f), bg+i*K*g+Q*f)
    check("reject", "equal instead of opposite phases", ag(f)-E*q*E*g, af-q*g, False)
    # Dual equations: j=b_k u, ell=(a_k+iz)w, T the output.
    u, U, w, W, T, t = symbols("u U w W T t")
    conj_vars.update({"u": U, "U": u, "w": W, "W": w, "T": t, "t": T, "q": Q, "Q": q})
    # On the linear span of U=conjugate(u), W=conjugate(w) with
    # spectral coefficients, G(F times input) sends U to -w, W to u-1.
    def integrate(p):
        if any(key.count("U")+key.count("W") != 1 for key in p.d):
            raise ValueError("outside the two generators")
        return p.subst({"U": -w, "W": u-1})
    j, ell = -i*t*w, -i*T*u
    check("dual", "G(F conjugate(ell))", integrate(bar(ell)), j)
    check("dual", "c-G(F conjugate(j))", -i*T-integrate(bar(j)), ell)
    dk = {"U": bar(j), "e": i*z*e, "w": ell-i*z*w}
    check("dual", "first row", U.deriv(dk), i*e*T*bar(e*w))
    check("dual", "second row", (e*w).deriv(dk), -i*e*T*bar(U))
    # Leading coefficients for the two Jost fields.
    aq = var("aq")
    check("dual", "kappa w source",
          (-i*E*q).deriv({"E": -i*k*E, "q": aq})+k*E*q, -i*E*aq)
    check("dual", "bar kappa (u-1) source", E*q*bar(-i*E*q), i*q*Q)


def lax_checks():
    # Independent jet variables, with u1=Bu, u2=B^2u, h1=ah, h2=a^2h.
    q, c, u, h, V, W, u1, u2, h1, h2 = symbols("q c u h V W u1 u2 h1 h2")
    aq, bq, ac, bc, aaq, bbq, aac, bbc = symbols("aq bq ac bc aaq bbq aac bbc")
    alpha, beta, shift = F(1, 2)*i, -F(1, 2)*i, i*K
    ad = {"q": aq, "c": ac, "aq": aaq, "ac": aac, "u": q*h,
          "h": h1, "h1": h2, "V": -2*alpha*(bq*c+q*bc)}
    bd = {"q": bq, "c": bc, "bq": bbq, "bc": bbc, "h": c*u-shift*h,
          "u": u1-shift*u, "u1": u2-shift*u1, "W": -2*beta*(aq*c+q*ac)}
    def A(p):
        return p.deriv(ad)
    def B(p):
        return p.deriv(bd)+shift*p
    ad.update({"u1": B(q*h), "u2": B(B(q*h))})
    bd.update({"h1": A(c*u)-shift*h1, "h2": A(A(c*u))-shift*h2})
    m1 = alpha*(u2+K**2*u)+V*u+beta*(q*h1-aq*h)
    m2 = beta*h2+(W+alpha*K**2)*h+alpha*(c*u1-bc*u)
    flow = i*F(1, 2)*(aaq+bbq)+(V-W)*q
    # conjugation maps q to -c, a to b, and V to W.
    flow_c = -flow.subst({"i": -i, "q": -c, "aaq": -bbc,
                          "bbq": -aac, "V": W, "W": V})
    check("time", "a m1 - q m2", A(m1)-q*m2, flow*h)
    check("time", "B m2 - c m1", B(m2)-c*m1, flow_c*u)
    check("reject", "lost derivative in q row", A(m1+beta*aq*h)-q*m2, flow*h, False)
    check("reject", "lost derivative in c row", B(m2+alpha*bc*u)-c*m1, flow_c*u, False)
    x, y = symbols("kx ky")
    d = x**2-y**2
    values = {"k": x+i*y, "K": x-i*y}
    check("time", "far field dispersion", (-beta*k**2+alpha*K**2).subst(values), i*d)
    check("time", "V-W symbol times radius squared", (i*K**2+i*k**2).subst(values), 2*i*d)
    check("time", "B squared constant cancellation", shift**2+K**2)


def symmetry_checks():
    # r=1/(b+C t), r'=-C r^2, y=r X, s'=r^2, phase=C r d/4.
    # Both branches of time inversion are covered up to a constant sign.
    x, y, C, r = symbols("x y C r")
    p, px, py, ps, pxx, pyy = symbols("p px py ps pxx pyy")
    d = x**2-y**2
    phi = F(1, 4)*C*r*d
    dx = {"x": 1, "p": r*px, "px": r*pxx}
    dy = {"y": 1, "p": r*py, "py": r*pyy}
    dt = {"r": -C*r**2, "p": r**2*(ps-C*x*px-C*y*py)}
    def free(amplitude, phase, spx, spy, time):
        def deriv(poly, slots):
            return poly.deriv(slots)+i*phase.deriv(slots)*poly
        return (i*deriv(amplitude, time)+deriv(deriv(amplitude, spx), spx)
                -deriv(deriv(amplitude, spy), spy))
    check("symmetry", "projective time", free(r*p, phi, dx, dy, dt), r**3*(i*ps+pxx-pyy))
    check("reject", "elliptic instead of hyperbolic phase",
          free(r*p, F(1, 4)*C*r*(x**2+y**2), dx, dy, dt), r**3*(i*ps+pxx-pyy), False)
    v1, v2, t = symbols("v1 v2 time")
    boost = v1*x+v2*y-t*(v1**2-v2**2)
    val = free(p, boost, {"x": 1, "p": px, "px": pxx}, {"y": 1, "p": py, "py": pyy},
               {"time": 1, "p": ps-2*v1*px+2*v2*py})
    check("symmetry", "moving lump", val, i*ps+pxx-pyy)
    check("symmetry", "Fourier cross phase", (x-v1)**2-(y-v2)**2,
          d+(v1**2-v2**2)-2*(x*v1-y*v2))
    check("symmetry", "projection to the scattering profile", (x*F(1, 2))**2+(-y*F(1, 2))**2,
          F(1, 4)*(x**2+y**2))

    # Time inversion in the factorization of the full flow. Keep the
    # reflection in Y=(-r*x,r*y), r=1/(2*t), s=-r/2 and s'=r^2.
    # Replacing |r| by r only changes a constant sign on either half-line.
    time = {"r": -2*r**2, "p": r**2*(ps+2*x*px-2*y*py)}
    spatial_x = {"x": 1, "p": -r*px, "px": -r*pxx}
    spatial_y = {"y": 1, "p": r*py, "py": r*pyy}
    phase = F(1, 2)*r*d
    target = r**3*(i*ps+pxx-pyy)
    check("factor", "reflected free equation",
          free(r*p, phase, spatial_x, spatial_y, time), target)
    check("factor", "fourth power Jacobian", (-F(1, 2)*r).deriv(time)*r**2, r**4)
    check("factor", "linear kernel phase",
          phase + r*(-x*v1+y*v2) + F(1, 2)*r*(v1**2-v2**2),
          F(1, 2)*r*((x-v1)**2-(y-v2)**2))
    check("reject", "wrong transport sign",
          free(r*p, phase, spatial_x, spatial_y, {"r": -2*r**2,
               "p": r**2*(ps+2*x*px+2*y*py)}), target, False)
    # q(t)=2U(2t) when U_t=i*(D U/2+4R(|U|^2)U).
    linear, cubic = symbols("linear cubic")
    check("factor", "potential normalization",
          4*(F(1, 2)*linear+4*cubic), 2*linear+2*2**3*cubic)


def independent_checks():
    # For q=A/H a stationary wave must have Delta(Dq/(2q))+D(q^2)=0.
    # Here m=A^2. Retain the off-diagonal entry of the quadratic form.
    x, y, a0, b0, c0, m = symbols("x y a0 b0 c0 mass_factor")
    den = 1+a0*x**2+2*b0*x*y+c0*y**2

    def dd(num, power, name):
        # second derivative of num/den^power, clearing den^(power+2)
        def step(p, n):
            return p.deriv({name: 1})*den - n*p*den.deriv({name: 1})
        return step(step(num, power), power+1)

    g = F(1, 2)*(dd(Poly(1), 1, "x")-dd(Poly(1), 1, "y"))
    resid = dd(g, 2, "x")+dd(g, 2, "y")+dd(m, 2, "x")-dd(m, 2, "y")
    check("ellipsoid", "constant term", resid.subst({"x": 0, "y": 0}),
          (a0-c0)*(10*(a0+c0)-4*m))
    det = a0**2-b0**2
    trace_zero = resid.subst({"c0": a0})
    h2 = (a0*x+b0*y)**2+(b0*x+a0*y)**2
    check("ellipsoid", "tilted remainder", trace_zero,
          24*det*(x**2-y**2)*(4*(h2-a0*den.subst({"c0": a0}))+m))
    check("ellipsoid", "isotropic solution", trace_zero.subst({"b0": 0, "mass_factor": 4*a0}))
    check("reject", "tilted impostor", trace_zero.subst(
        {"a0": 5, "b0": 3, "mass_factor": 16}), 0, False)
    # Leading homogeneous numerator in the large-radius stationary test.
    quadratic = den-1
    leading = 4*((a0*x+b0*y)**2-(b0*x+c0*y)**2)-(a0-c0)*quadratic
    check("ellipsoid", "leading numerator", g+(a0-c0), leading)
    # The multiplier test is independent of the formal compatibility jets.
    x, y, r, s, v, w = symbols("x y r s v w")
    def d(u1, u2):
        return u1**2-u2**2
    omega = d(v+x+r, w+y+s)-d(v+x, w+y)+d(v, w)-d(v+r, w+s)
    # Complex Cauchy factors symmetrized, multiplied by |u|^2 |v|^2.
    born = -F(1, 2)*((x-i*y)*(r+i*s)+(x+i*y)*(r-i*s))
    forcing = d(x, y)*(r**2+s**2)+d(r, s)*(x**2+y**2)
    check("Fourier", "phase mismatch", omega, 2*(x*r-y*s))
    check("Fourier", "cubic cancellation", omega*born+forcing)
    check("reject", "opposite scattering sign", omega*born-forcing, 0, False)


def gaussian_series(n, order=360):
    # e[j] = j! E_j, u[j] = j!(n+j)! U_j, v[j] = j!(n+j+1)! V_j.
    from math import factorial
    e = [1]
    u = [factorial(n)]
    v = []

    def product(a, j, offset):
        # Scaled coefficient of E times the series stored in a.
        weight = 1
        result = 0
        for k in range(j, -1, -1):
            result += weight * e[j-k] * a[k]
            if k:
                weight, remainder = divmod(weight * k * (offset+k), j-k+1)
                if remainder:
                    raise AssertionError("nonintegral convolution weight")
        return result

    for j in range(order+1):
        v.append(5*product(u, j, n) + (j*(j-1)*v[j-1] if j else 0))
        if j == order:
            break
        e.append((2*j-2)*e[j] - j*(j-1)*e[j-1])
        u.append(2*j*(n+j+1)*u[j] - j*(j-1)*(n+j)*(n+j+1)*u[j-1]
                 - 10*product(v, j, n+1))

    def evaluate(a, offset):
        # Evaluate the Taylor sum at 5/7 with a common denominator.
        num, den = 0, 1
        for j, coefficient in enumerate(a):
            scale = 7*j*(offset+j) if j else factorial(offset)
            num = num*scale + 5**j*coefficient
            den *= scale
        return F(num, den)
    return evaluate(u, n), evaluate(v, n+1)


def gaussian_signs():
    # Appendix B. Each floor is a finite rational statement.
    rows = [(-98, 611), (294, 21), (-98, -10), (-15, -1)]
    err = F(1, 100000)
    if not 10*3**60*F(4, 5)**360 < err:
        raise AssertionError("Cauchy tail")
    sign = 1
    for n, expected in enumerate(rows):
        u, v = gaussian_series(n)
        if (u*10000//1, v*10000//1) != expected:
            raise AssertionError(("Gaussian Taylor sums", n))
        # Outward bounds using only the printed floors and tail estimate.
        a, b = (F(q, 10000) for q in expected)
        pad = F(1, 10000) + err
        if not (abs(a) > pad and
                (abs(a)+pad)**2 + 5*(abs(b)+pad)**2 < 400*(abs(a)-pad)**2):
            raise AssertionError(("Gaussian tail comparison", n))
        sign *= 1 if a > 0 else -1
        checks["Gaussian sign"] += 1
    if sign != -1:
        raise AssertionError("Gaussian parity")


def radial_arithmetic():
    # Rational steps in the Gaussian proof. The logarithm series,
    # integral identities and operator estimates are justified on paper.
    def exp_lower(x):
        return 1 + x + x*x/2 + x**3/6

    z = F(9, 23)
    log_lower = 2*(z + z**3/3)
    leading = F(5, 36)*F(81, 100)
    remainder = F(7, 40) - leading
    tests = [
        (1+z)/(1-z) == F(16, 7),
        log_lower > F(81, 100),
        exp_lower(F(7, 10)) > 2,
        leading == F(9, 80) > F(1, 9),
        remainder == F(1, 16),
        1+1+F(1, 2)+F(1, 6)+F(1, 24) > F(8, 3),
        exp_lower(F(3, 5)) > F(9, 5),
        F(7, 120) < F(1, 16),
    ]
    if not all(tests):
        raise AssertionError("Gaussian bounds")
    checks["Gaussian"] += len(tests)
    # Each pair of output indices contributes exactly one even index.
    total = 0
    for j in range(1, 25):
        count = sum(1 for n in range(j) for index in (n, -n-1)
                    if index % 2 == 0)
        total += count
        if count != j or total != j*(j+1)//2 or (
                bool(total % 2) != (j % 4 in (1, 2))):
            raise AssertionError("lump multiplicity")
        checks["multiplicity"] += 1


def split_tests():
    # Exact Pythagorean amplitude splits. At each center a phase-aligned
    # mode has residual 2 sqrt(pi) times (1-amplitude) per unit mode.
    # Opposite or oblique phases cannot decrease the coefficient.
    cases = 0
    for r in range(2, 13):
        for s in range(1, r):
            c, d = F(r*r-s*s, r*r+s*s), F(2*r*s, r*r+s*s)
            if not (0 < c < 1 and 0 < d < 1 and c*c+d*d == 1):
                raise AssertionError("mass split")
            for a0 in (c, d):
                for cos, sin in [(F(1), 0), (F(-1), 0), (F(0), 1), (F(3, 5), F(4, 5))]:
                    gap = (1-a0*cos)**2+(a0*sin)**2
                    if not gap >= (1-a0)**2 > 0:
                        raise AssertionError("phase gap")
                    cases += 1
    return cases


def exact_checks():
    checks.clear()
    for run in (controls, geometric_checks, gauge_checks, lax_checks, symmetry_checks,
                radial_arithmetic, gaussian_signs, independent_checks):
        run()
    cases = split_tests()
    expected = {
        "finite": 48, "stationary": 4, "reject": 22, "geometry": 13,
        "conjugation": 2, "quaternion": 6, "gauge": 2, "dual": 6, "time": 5,
        "symmetry": 4, "factor": 4, "Gaussian": 8, "multiplicity": 24,
        "Gaussian sign": 4, "ellipsoid": 4, "Fourier": 2,
    }
    if dict(checks) != expected:
        raise AssertionError(f"expected {expected}, ran {dict(checks)}")
    if cases != 528:
        raise AssertionError(f"expected 528 split and phase tests, ran {cases}")
    print("PASS  n=1..12, both Dirac rows, radial primitive and endpoints (48)")
    print("PASS  n=1, Laplacian, D log, DQ, signed stationarity (4)")
    print("PASS  additional checks", {k: v for k, v in checks.items()
                                      if k not in ("finite", "stationary")})
    print("PASS  rational split and phase tests", cases)
    print("Exact finite arithmetic, including the Appendix B table. Analytic proofs are in the paper.")


def main():
    symbolic_checks()
    before = nchecks
    normalization_checks()
    if nchecks - before != 9:
        raise AssertionError("incomplete normalization tests")
    print("PASS  9/9 normalization and reciprocal-time checks")
    exact_checks()
    print("These exact tests do not certify the analytic proofs.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
