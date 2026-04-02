import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
from matplotlib import cm, colors

def compute_fundamental_forms(sigma, params, surface_name):
    u, v = params
    sigma_u = sigma.diff(u)
    sigma_v = sigma.diff(v)
    E = sp.simplify(sigma_u.dot(sigma_u))
    F = sp.simplify(sigma_u.dot(sigma_v))
    G = sp.simplify(sigma_v.dot(sigma_v))
    cross_product = sigma_u.cross(sigma_v)
    cross_norm = sp.sqrt(cross_product.dot(cross_product))
    N_vec = sp.simplify(cross_product / cross_norm)
    sigma_uu = sigma_u.diff(u)
    sigma_uv = sigma_u.diff(v)
    sigma_vv = sigma_v.diff(v)
    L = sp.simplify(sigma_uu.dot(N_vec))
    M = sp.simplify(sigma_uv.dot(N_vec))
    N_coef = sp.simplify(sigma_vv.dot(N_vec))
    I_matrix = sp.Matrix([[E, F], [F, G]])
    II_matrix = sp.Matrix([[L, M], [M, N_coef]])
    det_I = sp.simplify(E * G - F**2)
    det_II = sp.simplify(L * N_coef - M**2)
    K = sp.simplify(det_II / det_I)
    H = sp.simplify((L * G - 2 * M * F + N_coef * E) / (2 * det_I))
    W = sp.simplify(I_matrix.inv() * II_matrix)
    discriminant = sp.simplify(H**2 - K)
    kappa1 = sp.simplify(H + sp.sqrt(discriminant))
    kappa2 = sp.simplify(H - sp.sqrt(discriminant))
    print(f"Surface: {surface_name}")
    print("\nFirst Fundamental Form Coefficients")
    print(f"E = {E}")
    print(f"F = {F}")
    print(f"G = {G}")
    print(f"det(I) = EG - F^2 = {det_I}")
    print("\nSecond Fundamental Form Coefficients")
    print(f"L = {L}")
    print(f"M = {M}")
    print(f"N = {N_coef}")
    print(f"det(II) = LN - M^2 = {det_II}")
    print("\nShape Operator W = I^-1 * II")
    print(f"W = {W}")
    print("\nGaussian Curvature")
    print(f"K = det(II)/det(I) = {K}")
    print("\nMean Curvature")
    print(f"H = (LG - 2MF + NE)/(2*det(I)) = {H}")
    print("\nPrincipal Curvatures")
    print(f"κ_1 = H + sqrt(H^2 - K) = {kappa1}")
    print(f"κ_2 = H - sqrt(H^2 - K) = {kappa2}")
    print()
    return {
        'E': E, 'F': F, 'G': G,
        'L': L, 'M': M, 'N': N_coef,
        'K': K, 'H': H,
        'kappa1': kappa1, 'kappa2': kappa2,
        'sigma': sigma,
        'det_I': det_I, 'det_II': det_II,
        'W': W
    }

# Monkey Saddle: graph surface z = x^3 - 3xy^2
x, y = sp.symbols('x y', real=True)
monkey_saddle = sp.Matrix([x, y, x**3 - 3*x*y**2])

# Torus: sigma(u,v) = ((cos(u)+2)*cos(v), (cos(u)+2)*sin(v), sin(u))
u, v = sp.symbols('u v', real=True)
torus = sp.Matrix([
    (sp.cos(u) + 2) * sp.cos(v),
    (sp.cos(u) + 2) * sp.sin(v),
    sp.sin(u)
])

monkey_saddle_results = compute_fundamental_forms(monkey_saddle, (x, y), "Monkey Saddle")
torus_results = compute_fundamental_forms(torus, (u, v), "Torus")

def plot_surface_with_curvatures(sigma, params, results, param_ranges, grid_size=100, surface_name=""):
    p1, p2 = params
    # Lambdify surface components individually and curvatures
    sigma_x = sp.lambdify((p1, p2), sigma[0], modules=['numpy'])
    sigma_y = sp.lambdify((p1, p2), sigma[1], modules=['numpy'])
    sigma_z = sp.lambdify((p1, p2), sigma[2], modules=['numpy'])
    K_np = sp.lambdify((p1, p2), results['K'], modules=['numpy'])
    H_np = sp.lambdify((p1, p2), results['H'], modules=['numpy'])
    kappa1_np = sp.lambdify((p1, p2), results['kappa1'], modules=['numpy'])
    kappa2_np = sp.lambdify((p1, p2), results['kappa2'], modules=['numpy'])
    # Create meshgrid
    u_range = np.linspace(param_ranges[0][0], param_ranges[0][1], grid_size)
    v_range = np.linspace(param_ranges[1][0], param_ranges[1][1], grid_size)
    U, V = np.meshgrid(u_range, v_range)
    # Evaluate surface components
    X = np.array(sigma_x(U, V), dtype=float)
    Y = np.array(sigma_y(U, V), dtype=float)
    Z = np.array(sigma_z(U, V), dtype=float)
    # Evaluate curvatures
    K_vals = np.array(K_np(U, V), dtype=float)
    H_vals = np.array(H_np(U, V), dtype=float)
    kappa1_vals = np.array(kappa1_np(U, V), dtype=float)
    kappa2_vals = np.array(kappa2_np(U, V), dtype=float)
    curvatures = [
        (kappa1_vals, 'Principal curvature κ_1', 'κ_1'),
        (kappa2_vals, 'Principal curvature κ_2', 'κ_2'),
        (K_vals, 'Gaussian curvature K', 'K'),
        (H_vals, 'Mean curvature H', 'H')
    ]
    fig = plt.figure(figsize=(16, 14))
    fig.suptitle(f'{surface_name} - Curvature', fontsize=16, fontweight='bold')
    for idx, (curv_vals, title, label) in enumerate(curvatures):
        ax = fig.add_subplot(2, 2, idx + 1, projection='3d')
        # Get max absolute value for symmetric normalization
        vmax = np.nanmax(np.abs(curv_vals))
        if vmax == 0 or np.isnan(vmax) or np.isinf(vmax):
            vmax = 1.0
        # Create normalizer for symmetric color mapping
        norm = colors.Normalize(vmin=-vmax, vmax=vmax)
        cmap = cm.coolwarm
        facecolors = cmap(norm(curv_vals))
        surf = ax.plot_surface(X, Y, Z, facecolors=facecolors, linewidth=0, antialiased=False)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title(title)
        # Add colorbar
        m = cm.ScalarMappable(norm=norm, cmap=cmap)
        m.set_array(curv_vals)
        fig.colorbar(m, ax=ax, shrink=0.75, pad=0.1, label=label)
    plt.tight_layout()
    return fig

fig_monkey = plot_surface_with_curvatures(
    monkey_saddle, 
    (x, y), 
    monkey_saddle_results,
    param_ranges=((-1.5, 1.5), (-1.5, 1.5)),
    grid_size=80,
    surface_name="Monkey Saddle"
)

fig_torus = plot_surface_with_curvatures(
    torus, 
    (u, v), 
    torus_results,
    param_ranges=((0, 2*np.pi), (0, 2*np.pi)),
    grid_size=80,
    surface_name="Torus"
)

plt.show()