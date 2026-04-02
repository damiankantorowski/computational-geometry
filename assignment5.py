import sympy as sp
import numpy as np
import matplotlib.pyplot as plt

sp.init_printing(use_latex=True)
u, v = sp.symbols('u v', real=True)
f = sp.Function('f')(u)
g = sp.Function('g')(u)

# Surface of revolution
sigma = sp.Matrix([f * sp.cos(v), f * sp.sin(v), g])
print("sigma(u,v) =", sigma.T)

sigma_u = sigma.diff(u)
sigma_v = sigma.diff(v)
sigma_uu = sigma.diff(u, u)
sigma_uv = sigma.diff(u, v)
sigma_vv = sigma.diff(v, v)
E = sp.simplify(sigma_u.dot(sigma_u))
F = sp.simplify(sigma_u.dot(sigma_v))
G = sp.simplify(sigma_v.dot(sigma_v))
print("\nFirst Fundamental Form:")
print("E =", E)
print("F =", F)
print("G =", G)

cross = sigma_u.cross(sigma_v)
norm = sp.sqrt(cross.dot(cross))
U = sp.simplify(cross / norm)
L = sp.simplify(sigma_uu.dot(U))
M = sp.simplify(sigma_uv.dot(U))
N = sp.simplify(sigma_vv.dot(U))
print("\nSecond Fundamental Form:")
print("L =", L)
print("M =", M)
print("N =", N)

I_mat = sp.Matrix([[E, F], [F, G]])
II_mat = sp.Matrix([[L, M], [M, N]])

# Apply constraint: (f')^2 + (g')^2 = 1, so g' = sqrt(1 - (f')^2)
f_prime = sp.Derivative(f, u)
g_prime = sp.sqrt(1 - f_prime**2)
g_sub = {sp.Derivative(g, u): g_prime}
I_constrained = sp.simplify(I_mat.subs(g_sub))
II_constrained = sp.simplify(II_mat.subs(g_sub))
print("\nWith constraint (f')^2 + (g')^2 = 1:")
print("I =", I_constrained)

# Gaussian curvature K = det(II) / det(I) = det(I^(-1) * II)
# Using shape operator W = I^(-1) * II, K = det(W)
W = sp.simplify(I_constrained.inv() * II_constrained)

# Refine assuming f > 0
II_refined = sp.simplify(sp.refine(II_constrained, sp.Q.positive(f)))
W_refined = sp.simplify(I_constrained.inv() * II_refined)
K_general = sp.simplify(W_refined.det())
print("\nGaussian curvature K =", K_general)

print("\nEXERCISE 1")
# Solve K = 0 for f(u)
f_sym = sp.Function('f')
K_eq = K_general.subs(f, f_sym(u))
print("\nSolving K = 0:")
solution_K0 = sp.dsolve(sp.Eq(K_eq, 0), f_sym(u))
print("f(u) =", solution_K0.rhs)

C1, C2 = sp.symbols('C1 C2', real=True)
f_K0 = C1 * u + C2

# g'(u) = sqrt(1-(f')^2) = sqrt(1-C1^2)
g_prime_K0 = sp.sqrt(1 - C1**2)
g_K0 = sp.integrate(g_prime_K0, u)  # g(u) = u * sqrt(1 - C1^2) + const

print("\nf(u) = C1*u + C2")
print("g'(u) = sqrt(1 - C1^2)")
print("g(u) =", g_K0)

# Surface parametrization
sigma_K0 = sp.Matrix([f_K0 * sp.cos(v), f_K0 * sp.sin(v), g_K0])
print("\nsigma(u,v) =", sigma_K0.T)

# Case 1: C1 = +/-1, g'(u) = 0 (PLANE)
print("\nCase C1 = +/- 1:")
print("  g' = sqrt(1 - 1) = 0, so g = constant")
print("  sigma = ((+/-u + C2)cos(v), (+/-u + C2)sin(v), const)")
print("  This is a PLANE (z = constant)")
sigma_plane = sigma_K0.subs({C1: 1, C2: 0})
print("  For C1=1, C2=0: sigma =", sigma_plane.T)

# Case 2: C1 = 0, f = C2 (CYLINDER)
print("\nCase C1 = 0:")
print("  f(u) = C2 = constant (radius)")
print("  g(u) = u")
print("  sigma = (C2*cos(v), C2*sin(v), u)")
print("  This is a CIRCULAR CYLINDER of radius C2")
sigma_cylinder = sigma_K0.subs({C1: 0, C2: 1})
print("  For C1=0, C2=1: sigma =", sigma_cylinder.T)

# Case 3: 0 < |C1| < 1 (CONE)
print("\nCase 0 < |C1| < 1:")
print("  f(u) = C1*u + C2")
print("  g(u) = u*sqrt(1 - C1^2)")
print("  By translation, we can set C2 = 0")
print("  Then f = C1*u and g = u*sqrt(1 - C1^2)")
print("  Let k = sqrt(1 - C1^2)/C1, then g = k*f")
print("  So z = k*sqrt(x^2 + y^2), which is a CIRCULAR CONE")
sigma_cone = sigma_K0.subs({C1: sp.Rational(1, 2), C2: 0})
print("  For C1=1/2, C2=0: sigma =", sigma_cone.T)

print("\nEXERCISE 2")
a, b, R = sp.symbols('a b R', real=True, positive=True)
f_proposed = a * sp.cos(u/R + b)
f_prime_proposed = f_proposed.diff(u)

print("\nProposed: f(u) = a*cos(u/R + b)")
print("f'(u) =", f_prime_proposed)

# Substitute into K and verify K = 1/R^2
K_substituted = K_general.subs(f, f_proposed)
K_substituted = sp.simplify(K_substituted)
print("\nK with f = a*cos(u/R + b):")
print("K =", K_substituted)

# Reparametrization: u_tilde = u + R*b removes b
print("\nReparametrization u~ = u + Rb makes f independent of b:")
u_tilde = sp.Symbol('u_tilde', real=True)
f_simple = a * sp.cos(u_tilde / R)
print("f(u~) = a*cos(u~ / R)")

# Find g using the simplified f
f_u = a * sp.cos(u / R)  # Using original u for computations
f_prime_u = f_u.diff(u)
g_prime_u = sp.sqrt(1 - f_prime_u**2)
g_prime_u = sp.simplify(g_prime_u)
print("\ng'(u) = sqrt(1 - (f')^2) =", g_prime_u)

# This is an elliptic integral
print("\ng(u) = int sqrt(1 - (a^2/R^2)sin^2(u/R)) du")
print("This is an incomplete elliptic integral of the second kind E(u/R, a/R)")

# Case a = 0
print("\nCase a = 0")
print("f(u) = 0, g(u) = u")
print("sigma = (0, 0, u)")
print("This gives a LINE along the z-axis (degenerate surface)")

# Case a = +/-R
print("\nCase a = R")
f_sphere = R * sp.cos(u / R)
f_prime_sphere = f_sphere.diff(u)
g_prime_sphere = sp.sqrt(1 - f_prime_sphere**2)
g_prime_sphere = sp.simplify(g_prime_sphere)
print("f(u) = R*cos(u/R)")
print("f'(u) =", f_prime_sphere)
print("g'(u) =", g_prime_sphere)

# For a = R: g' = sqrt(1 - sin^2(u/R)) = |cos(u/R)|
# Assuming -pi*R/2 <= u <= pi*R/2, cos(u/R) >= 0
g_sphere = sp.integrate(sp.cos(u/R), u)
print("g(u) =", g_sphere)

sigma_sphere = sp.Matrix([f_sphere * sp.cos(v), f_sphere * sp.sin(v), g_sphere])
print("\nsigma(u,v) for a = R:")
print("sigma =", sigma_sphere.T)
print("\nThis is a SPHERE of radius R")
print("Verification: x^2 + y^2 + z^2 = R^2cos^2(u/R) + R^2sin^2(u/R) = R^2")

print("\nEXERCISE 3")

def euler_integration(g_prime_func, u_values):
    n = len(u_values)
    g_values = np.zeros(n)
    for i in range(1, n):
        delta_u = u_values[i] - u_values[i-1]
        g_values[i] = g_values[i-1] + g_prime_func(u_values[i-1]) * delta_u
    return g_values

a_val = 0.5
R_val = 1.0

# Define g'(u) for a = 1/2, R = 1
def g_prime_ex3(u_val):
    return np.sqrt(1 - (a_val/R_val)**2 * np.sin(u_val/R_val)**2)

# u range for K > 0 surface
n_curve = 50
n_rotation = 60
u_range = np.linspace(-np.pi * R_val / 2, np.pi * R_val / 2, n_curve)
v_range = np.linspace(0, 2 * np.pi, n_rotation)
g_values_ex3 = euler_integration(g_prime_ex3, u_range)
U_mesh, V_mesh = np.meshgrid(u_range, v_range)
G_mesh = np.zeros_like(U_mesh)

# Interpolate g values for the mesh
for i in range(n_rotation):
    G_mesh[i, :] = g_values_ex3

# f(u) = a * cos(u/R)
F_mesh = a_val * np.cos(U_mesh / R_val)

X_ex3 = F_mesh * np.cos(V_mesh)
Y_ex3 = F_mesh * np.sin(V_mesh)
Z_ex3 = G_mesh

print(f"Surface computed for a = {a_val}, R = {R_val}")
print(f"u is in [{-np.pi * R_val / 2:.3f}, {np.pi * R_val / 2:.3f}]")

print("\nEXERCISE 4")

# Solve K = -1 for f(u)
f_sym = sp.Function('f')
K_eq_neg = K_general.subs(f, f_sym(u))
solution_K_neg1 = sp.dsolve(sp.Eq(K_eq_neg, -1), f_sym(u))
print("\nGeneral solution for K = -1:")
print("f(u) =", solution_K_neg1.rhs)

# The solution is f(u) = C1*e^u + C2*e^(-u)
# We analyze the case C2 = 0, which after reparametrization gives f = e^u
print("\nFor b = 0 (and reparametrization to set a = 1):")
print("f(u) = e^u")

# f(u) = e^u
f_pseudo = sp.exp(u)
f_prime_pseudo = f_pseudo.diff(u)
g_prime_pseudo = sp.sqrt(1 - f_prime_pseudo**2)
g_prime_pseudo = sp.simplify(g_prime_pseudo)
print("f'(u) =", f_prime_pseudo)
print("g'(u) =", g_prime_pseudo, "=", sp.sqrt(1 - sp.exp(2*u)))

# For u <= 0, we have e^(2u) <= 1, so the square root is defined
# The integral of sqrt(1 - e^(2u)) can be computed as:
# g(u) = sqrt(1 - e^(2u)) - arccosh(e^(-u))
#      = sqrt(1 - e^(2u)) - ln(e^(-u) + sqrt(e^(-2u) - 1))
g_pseudo_formula = sp.sqrt(1 - sp.exp(2*u)) - sp.acosh(sp.exp(-u))
print("\ng(u) = sqrt(1 - e^(2u)) - arccosh(e^(-u))")
print("     = sqrt(1 - e^(2u)) - ln(e^(-u) + sqrt(e^(-2u) - 1))")
g_pseudo_deriv = sp.simplify(g_pseudo_formula.diff(u))
print("\nVerification: d/du[g(u)] =", g_pseudo_deriv)

# Tractrix: z = sqrt(1 - x^2) - arccosh(1/x), where x = e^u
print("\nTractrix equation (with x = e^u):")
print("z = sqrt(1 - x^2) - arccosh(1/x)")
print("for 0 < x <= 1")

# Numerical computation for pseudosphere
def g_pseudo_exact(u_val):
    if u_val > 0:
        return np.nan
    exp_u = np.exp(u_val)
    exp_2u = np.exp(2 * u_val)
    return np.sqrt(1 - exp_2u) - np.arccosh(np.exp(-u_val))

# For plotting tractrix
n_tractrix = 100
u_tractrix = np.linspace(-3, -0.001, n_tractrix)  # u <= 0
x_tractrix = np.exp(u_tractrix)
z_tractrix = np.array([g_pseudo_exact(u) for u in u_tractrix])

# For pseudosphere surface
n_curve_ps = 50
n_rotation_ps = 60
u_pseudo = np.linspace(-3, -0.01, n_curve_ps)
v_pseudo = np.linspace(0, 2 * np.pi, n_rotation_ps)
U_ps, V_ps = np.meshgrid(u_pseudo, v_pseudo)
F_ps = np.exp(U_ps)
G_ps = np.zeros_like(U_ps)

for i in range(n_rotation_ps):
    for j in range(n_curve_ps):
        G_ps[i, j] = g_pseudo_exact(u_pseudo[j])

X_ps = F_ps * np.cos(V_ps)
Y_ps = F_ps * np.sin(V_ps)
Z_ps = G_ps

print("\nEXERCISE 5")

# f(u) = e^u + e^(-u) = 2*cosh(u)
f_ex5 = sp.exp(u) + sp.exp(-u)
f_prime_ex5 = f_ex5.diff(u)  # e^u - e^(-u) = 2*sinh(u)
print("f(u) = e^u + e^(-u) = 2*cosh(u)")
print("f'(u) =", sp.simplify(f_prime_ex5), "= 2*sinh(u)")

g_prime_ex5 = sp.sqrt(1 - f_prime_ex5**2)
g_prime_ex5 = sp.simplify(g_prime_ex5)
print("g'(u) =", g_prime_ex5)
print("     = sqrt(1 - (e^u - e^(-u))^2)")
print("     = sqrt(1 - 4sinh^2(u))")

# For g'(u) to be real: 1 - 4sinh^2(u) >= 0
# sinh^2(u) <= 1/4
# |sinh(u)| <= 1/2
u_max = float(sp.asinh(sp.Rational(1, 2)))
print(f"u is in [-arcsinh(1/2), arcsinh(1/2)] = [{-u_max:.4f}, {u_max:.4f}]")

# Numerical g'(u) for a = b = 1
def g_prime_ex5_num(u_val):
    # g'(u) = sqrt(1 - (e^u - e^(-u))^2)
    f_prime = np.exp(u_val) - np.exp(-u_val)
    val = 1 - f_prime**2
    if val < 0:
        return np.nan
    return np.sqrt(val)

# Compute using Euler's method
n_curve_ex5 = 50
n_rotation_ex5 = 60
u_ex5 = np.linspace(-u_max * 0.99, u_max * 0.99, n_curve_ex5)
v_ex5 = np.linspace(0, 2 * np.pi, n_rotation_ex5)
g_values_ex5 = euler_integration(g_prime_ex5_num, u_ex5)
f_profile_ex5 = np.exp(u_ex5) + np.exp(-u_ex5)

# Surface mesh
U_ex5, V_ex5 = np.meshgrid(u_ex5, v_ex5)
F_ex5 = np.exp(U_ex5) + np.exp(-U_ex5)
G_ex5 = np.zeros_like(U_ex5)
for i in range(n_rotation_ex5):
    G_ex5[i, :] = g_values_ex5
X_ex5 = F_ex5 * np.cos(V_ex5)
Y_ex5 = F_ex5 * np.sin(V_ex5)
Z_ex5 = G_ex5

# Exercise 1
fig1, axes1 = plt.subplots(1, 3, figsize=(15, 5), subplot_kw={'projection': '3d'})
fig1.suptitle('Exercise 1: Surfaces with K = 0', fontsize=14)

# Plane (C1 = 1)
u_plane = np.linspace(-2, 2, 20)
v_plane = np.linspace(0, 2 * np.pi, 40)
U_pl, V_pl = np.meshgrid(u_plane, v_plane)
X_plane = U_pl * np.cos(V_pl)
Y_plane = U_pl * np.sin(V_pl)
Z_plane = np.zeros_like(X_plane)
axes1[0].plot_surface(X_plane, Y_plane, Z_plane, alpha=0.7, cmap='viridis')
axes1[0].set_title('Plane (C1 = +/- 1)')
axes1[0].set_xlabel('X')
axes1[0].set_ylabel('Y')
axes1[0].set_zlabel('Z')

# Cylinder (C1 = 0)
u_cyl = np.linspace(-2, 2, 20)
v_cyl = np.linspace(0, 2 * np.pi, 40)
U_cy, V_cy = np.meshgrid(u_cyl, v_cyl)
X_cyl = np.cos(V_cy)  # radius = 1
Y_cyl = np.sin(V_cy)
Z_cyl = U_cy
axes1[1].plot_surface(X_cyl, Y_cyl, Z_cyl, alpha=0.7, cmap='viridis')
axes1[1].set_title('Cylinder (C2 = 0)')
axes1[1].set_xlabel('X')
axes1[1].set_ylabel('Y')
axes1[1].set_zlabel('Z')

# Cone (C1 = 0.5)
c1_cone = 0.5
u_cone = np.linspace(0.1, 2, 20)
v_cone = np.linspace(0, 2 * np.pi, 40)
U_co, V_co = np.meshgrid(u_cone, v_cone)
X_cone = (c1_cone * U_co) * np.cos(V_co)
Y_cone = (c1_cone * U_co) * np.sin(V_co)
Z_cone = U_co * np.sqrt(1 - c1_cone**2)
axes1[2].plot_surface(X_cone, Y_cone, Z_cone, alpha=0.7, cmap='viridis')
axes1[2].set_title('Cone (0 < |C1| < 1)')
axes1[2].set_xlabel('X')
axes1[2].set_ylabel('Y')
axes1[2].set_zlabel('Z')

plt.tight_layout()

# Exercise 2
fig2, axes2 = plt.subplots(1, 2, figsize=(12, 5), subplot_kw={'projection': '3d'})
fig2.suptitle('Exercise 2: Surfaces with K = 1/R^2 > 0', fontsize=14)

# Sphere (a = R = 1)
u_sph = np.linspace(-np.pi/2, np.pi/2, 30)
v_sph = np.linspace(0, 2 * np.pi, 40)
U_sph, V_sph = np.meshgrid(u_sph, v_sph)
X_sph = np.cos(U_sph) * np.cos(V_sph)
Y_sph = np.cos(U_sph) * np.sin(V_sph)
Z_sph = np.sin(U_sph)
axes2[0].plot_surface(X_sph, Y_sph, Z_sph, alpha=0.7, cmap='plasma')
axes2[0].set_title('Sphere (a = R)')
axes2[0].set_xlabel('X')
axes2[0].set_ylabel('Y')
axes2[0].set_zlabel('Z')
axes2[0].set_box_aspect([1, 1, 1])

# Line (a = 0)
u_line = np.linspace(-2, 2, 50)
axes2[1].plot([0]*len(u_line), [0]*len(u_line), u_line, 'b-', linewidth=3)
axes2[1].set_title('Line (a = 0) - Degenerate')
axes2[1].set_xlabel('X')
axes2[1].set_ylabel('Y')
axes2[1].set_zlabel('Z')

plt.tight_layout()

# Exercise 3
fig3 = plt.figure(figsize=(10, 8))
ax3 = fig3.add_subplot(111, projection='3d')
ax3.plot_surface(X_ex3, Y_ex3, Z_ex3, alpha=0.8, cmap='coolwarm')
ax3.set_title(f'Exercise 3: Surface of Revolution with K = 1, a = 1/2, R = 1\n(using Euler\'s method)', fontsize=12)
ax3.set_xlabel('X')
ax3.set_ylabel('Y')
ax3.set_zlabel('Z')
ax3.set_box_aspect([1, 1, 1])
plt.tight_layout()

# Exercise 4
fig4, axes4 = plt.subplots(1, 2, figsize=(14, 6))
fig4.suptitle('Exercise 4: Tractrix and Pseudosphere (K = -1)', fontsize=14)

# Tractrix on plane
axes4[0].plot(x_tractrix, z_tractrix, 'b-', linewidth=2)
axes4[0].axhline(y=0, color='k', linestyle='--', alpha=0.3)
axes4[0].axvline(x=1, color='r', linestyle='--', alpha=0.3, label='x = 1')
axes4[0].plot(1, 0, 'ro', markersize=8, label='(1, 0)')
axes4[0].set_xlabel('x = e^u', fontsize=11)
axes4[0].set_ylabel('z = g(u)', fontsize=11)
axes4[0].set_title('Tractrix: z = sqrt(1-x^2) - arccosh(1/x)')
axes4[0].legend()
axes4[0].grid(True, alpha=0.3)
axes4[0].set_xlim(0, 1.1)
axes4[0].axis('equal')

# Pseudosphere
ax4_3d = fig4.add_subplot(122, projection='3d')
ax4_3d.plot_surface(X_ps, Y_ps, Z_ps, alpha=0.8, cmap='viridis')
ax4_3d.set_title('Pseudosphere (rotation of tractrix)')
ax4_3d.set_xlabel('X')
ax4_3d.set_ylabel('Y')
ax4_3d.set_zlabel('Z')

axes4[1].remove()
fig4.add_subplot(122, projection='3d')
ax4_3d = fig4.axes[-1]
ax4_3d.plot_surface(X_ps, Y_ps, Z_ps, alpha=0.8, cmap='viridis')
ax4_3d.set_title('Pseudosphere (rotation of tractrix)')
ax4_3d.set_xlabel('X')
ax4_3d.set_ylabel('Y')
ax4_3d.set_zlabel('Z')

plt.tight_layout()

# Exercise 5
fig5, axes5 = plt.subplots(1, 2, figsize=(14, 6))
fig5.suptitle('Exercise 5: Surface with K = -1, a = b = 1', fontsize=14)

# Profile curve
axes5[0].plot(f_profile_ex5, g_values_ex5, 'b-', linewidth=2)
axes5[0].set_xlabel('f(u) = e^u + e^(-u)', fontsize=11)
axes5[0].set_ylabel('g(u) (Euler approximation)', fontsize=11)
axes5[0].set_title('Profile Curve: f(u) = 2cosh(u)')
axes5[0].grid(True, alpha=0.3)

# Surface (3D)
axes5[1].remove()
ax5_3d = fig5.add_subplot(122, projection='3d')
ax5_3d.plot_surface(X_ex5, Y_ex5, Z_ex5, alpha=0.8, cmap='magma')
ax5_3d.set_title('Surface of Revolution')
ax5_3d.set_xlabel('X')
ax5_3d.set_ylabel('Y')
ax5_3d.set_zlabel('Z')

plt.tight_layout()
plt.show()
