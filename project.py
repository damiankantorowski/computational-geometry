import numpy as np
import matplotlib.pyplot as plt
import sympy as sp

def cylinder_parametrization(u, v):
    return np.cos(u), np.sin(u), v

def plot_cylinder_geodesics():
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), subplot_kw={'projection': '3d'})
    # Points on cylinder
    p = (1, 0, 0)  # u=0, v=0
    q = (0, 1, 3)  # u=pi/2, v=3
    # Pre-images in uv-plane
    u_p = 0
    v_p = 0
    u_q_base = np.pi / 2
    v_q = 3
    
    u_cyl = np.linspace(0, 2 * np.pi, 50)
    v_cyl = np.linspace(-1, 5, 50)
    U_cyl, V_cyl = np.meshgrid(u_cyl, v_cyl)
    X_cyl, Y_cyl, Z_cyl = cylinder_parametrization(U_cyl, V_cyl)
    titles = [
        '(a) Length-minimizing geodesic',
        '(b) One full rotation (CCW)',
        '(c) Three full rotations (CCW)'
    ]
    
    # u_q = pi/2 + 2*k*pi for k rotations counter-clockwise
    k_values = [0, 1, 3]
    for ax, title, k in zip(axes, titles, k_values):
        # Draw cylinder
        ax.plot_surface(X_cyl, Y_cyl, Z_cyl, alpha=0.3, color='lightblue')
        # Geodesic in uv-plane is a line from (u_p, v_p) to (u_q + 2*k*pi, v_q)
        u_q = u_q_base + 2 * k * np.pi
        # Parametrize line segment in uv-plane
        t = np.linspace(0, 1, 500)
        u_line = u_p + t * (u_q - u_p)
        v_line = v_p + t * (v_q - v_p)
        # Map to cylinder
        x_geo, y_geo, z_geo = cylinder_parametrization(u_line, v_line)
        ax.plot(x_geo, y_geo, z_geo, 'r-', linewidth=2, label='Geodesic')
        ax.scatter(*p, color='green', s=100, label='p=(1,0,0)')
        ax.scatter(*q, color='blue', s=100, label='q=(0,1,3)')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title(title)
        ax.legend()
    plt.tight_layout()
    plt.show()

def pseudosphere_parametrization(v, w):
    x = (1 / w) * np.cos(v)
    y = (1 / w) * np.sin(v)
    z = np.sqrt(1 - 1 / w**2) - np.arccosh(w)
    return x, y, z

def part2a_geodesic_equation():
    print("PART 2(a): Geodesic equation for surfaces of revolution")
    print()
    print("For surface of revolution: E = 1, F = 0, G = f^2(u)")
    print()
    print("Non-zero Christoffel symbols:")
    print("  Gamma^1_22 = -G_u/(2E) = -f*f_u")
    print("  Gamma^2_12 = G_u/(2G) = f_u/f")
    print()
    print("Geodesic equations (5.2):")
    print("  u'' + Gamma^1_22*(v')^2 = 0  => u'' = f*f_u*(v')^2")
    print("  v'' + 2*Gamma^2_12*u'*v' = 0  =>  v'' + (2f_u/f)*u'*v' = 0")
    print()
    print("Multiply the second equation by f^2:")
    print("  f^2*v'' + 2f*f_u*u'*v' = d/dt(f^2*v') = 0")
    print("Therefore: (G) u'' = f*f_u*(v')^2,  d/dt(f^2*v') = 0")
    print()
    print("For a pseudosphere")
    print("sigma(v,w) = (1/w cos v, 1/w sin v, sqrt(1-1/w^2) - arccosh(w))")
    print("First fundamental form: E = G = 1/w^2, F = 0")
    print()
    print("Unit-speed: (1/w^2)[(v')^2 + (w')^2] = 1  =>  (v')^2 + (w')^2 = w^2  ... (A)")
    print("Clairaut (rho = 1/w): rho*sin(beta) = v'/w^2 = Omega  =>  v' = Omega*w^2")
    print()

def part2b_omega_zero():
    print("PART 2(b): Geodesics with Omega = 0")
    print("When Omega = 0: v' = 0, so v = constant")
    print("These are the MERIDIANS of the pseudosphere.")
    print()
    
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Draw pseudosphere surface
    v_surf = np.linspace(0, 2 * np.pi, 100)
    w_surf = np.linspace(1.001, 5, 100)
    V_surf, W_surf = np.meshgrid(v_surf, w_surf)
    X_surf, Y_surf, Z_surf = pseudosphere_parametrization(V_surf, W_surf)
    ax.plot_surface(X_surf, Y_surf, Z_surf, alpha=0.3, color='lightblue')
    
    # Draw meridians (Omega = 0 geodesics)
    w_meridian = np.linspace(1.001, 5, 200)
    for v_const in [0, np.pi/2, np.pi, 3*np.pi/2]:
        x_m, y_m, z_m = pseudosphere_parametrization(v_const, w_meridian)
        ax.plot(x_m, y_m, z_m, 'r-', linewidth=2)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('Part 2(b): Geodesics with Omega=0 (Meridians) on Pseudosphere')
    plt.tight_layout()
    plt.show()

def part2c_sympy_solve():
    print("PART 2(c): Solving the geodesic ODE with SymPy")
    print()
    w = sp.Symbol('w', real=True, positive=True)
    v = sp.Function('v')
    Omega = sp.Symbol('Omega', real=True, nonzero=True)
    C1 = sp.Symbol('C1', real=True)

    ode = sp.Eq(v(w).diff(w), Omega * w / sp.sqrt(1 - Omega**2 * w**2))
    
    print("ODE: dv/dw = (Omega * w) / sqrt(1 - Omega^2 * w^2)")
    print("From SymPy's dsolve command we get:")
    solution = sp.dsolve(ode, v(w))
    print(f"Solution: {solution}")
    print()
    print("This can be written as:")
    print("v = -sqrt(1 - Omega^2 * w^2) / Omega + C1")
    print()
    print("Let v_0 = C1. Then:")
    print("v - v_0 = -sqrt(1 - Omega^2 * w^2) / Omega")
    print()
    
    print("Using SymPy to verify equation (B):")
    v_sym = sp.Symbol('v', real=True)
    v0 = sp.Symbol('v_0', real=True)
    
    # From the solution: v - v_0 = -sqrt(1 - Omega^2 * w^2) / Omega
    expr = v_sym - v0 + sp.sqrt(1 - Omega**2 * w**2) / Omega
    # Square both sides
    lhs = (v_sym - v0)**2
    rhs = (sp.sqrt(1 - Omega**2 * w**2) / Omega)**2
    print(f"Squaring: (v - v_0)^2 = {sp.simplify(rhs)}")
    rhs_simplified = sp.simplify(rhs)
    print(f"Simplifies to: (v - v_0)^2 = {rhs_simplified}")
    print()
    # Rearrange to get equation (B)
    equation_B = sp.Eq((v_sym - v0)**2 + w**2, 1/Omega**2)
    print("Therefore, the equation (B) is:")
    print(f"{equation_B}")
    print()
    print("This is a circle centered at (v_0, 0) with radius 1/|Omega|")
    print()

def part2d_geodesics_on_pseudosphere():
    fig = plt.figure(figsize=(14, 6))
    ax1 = fig.add_subplot(121)
    # Draw line w = 1
    ax1.axhline(y=1, color='gray', linestyle='--', label='w = 1')
    ax1.fill_between([-10, 10], 0, 1, alpha=0.2, color='gray')
    
    # Draw semicircles for different Omega values
    colors = ['red', 'blue', 'green', 'purple']
    omega_values = [0.3, 0.5, 0.7, 0.9]
    v0_values = [0, 2, -1, 1]
    
    for Omega, v0, color in zip(omega_values, v0_values, colors):
        radius = 1 / Omega
        # Circle: (v - v0)^2 + w^2 = 1/Omega^2
        # w = sqrt(1/Omega^2 - (v-v0)^2), valid for w > 0
        v_circle = np.linspace(v0 - radius + 0.01, v0 + radius - 0.01, 200)
        w_circle = np.sqrt(radius**2 - (v_circle - v0)**2)
        
        ax1.plot(v_circle, w_circle, color=color, linewidth=2, label=f'Omega={Omega}, v_0={v0}')
    
    ax1.set_xlim(-5, 5)
    ax1.set_ylim(0, 5)
    ax1.set_xlabel('v')
    ax1.set_ylabel('w')
    ax1.set_title('vw-plane (Poincaré half-plane) with geodesic circles')
    ax1.legend()
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)

    ax2 = fig.add_subplot(122, projection='3d')
    v_surf = np.linspace(0, 2 * np.pi, 80)
    w_surf = np.linspace(1.001, 4, 80)
    V_surf, W_surf = np.meshgrid(v_surf, w_surf)
    X_surf, Y_surf, Z_surf = pseudosphere_parametrization(V_surf, W_surf)
    ax2.plot_surface(X_surf, Y_surf, Z_surf, alpha=0.25, color='lightblue')
    
    # Draw geodesics
    for Omega, v0, color in zip(omega_values, v0_values, colors):
        radius = 1 / Omega
        # Only valid where w > 1
        if radius > 1:
            # w^2 = radius^2 - (v-v0)^2 > 1
            # (v-v0)^2 < radius^2 - 1
            delta = np.sqrt(radius**2 - 1)
            v_min = v0 - delta + 0.01
            v_max = v0 + delta - 0.01
            v_geo = np.linspace(v_min, v_max, 300)
            w_geo = np.sqrt(radius**2 - (v_geo - v0)**2)
            # Map to pseudosphere
            x_geo, y_geo, z_geo = pseudosphere_parametrization(v_geo, w_geo)
            ax2.plot(x_geo, y_geo, z_geo, color=color, linewidth=2)
    
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Z')
    ax2.set_title('Geodesics on Pseudosphere (Omega != 0)')
    plt.tight_layout()
    plt.show()

def mercator_parametrization(u, v):
    sech_u = 1 / np.cosh(u)
    x = sech_u * np.cos(v)
    y = sech_u * np.sin(v)
    z = np.tanh(u)
    return x, y, z

def draw_sphere(ax, alpha=0.2):
    phi = np.linspace(0, 2 * np.pi, 50)
    theta = np.linspace(-np.pi / 2, np.pi / 2, 50)
    PHI, THETA = np.meshgrid(phi, theta)
    X = np.cos(THETA) * np.cos(PHI)
    Y = np.cos(THETA) * np.sin(PHI)
    Z = np.sin(THETA)
    ax.plot_surface(X, Y, Z, alpha=alpha, color='lightblue')

def plot_loxodromes():
    fig = plt.figure(figsize=(14, 12))
    lat_tromso = 69.6496
    lon_tromso = 18.9560
    lat_punta = -53.1638
    lon_punta = -70.9171
    
    # Convert to Mercator coordinates
    # theta = 2*arctan(e^u) - pi/2 => u = ln(tan(pi/4 + theta/2))
    # phi = v
    def lat_lon_to_mercator(lat, lon):
        theta = np.radians(lat)
        phi = np.radians(lon)
        u = np.log(np.tan(np.pi / 4 + theta / 2))
        v = phi
        return u, v
    
    u_tromso, v_tromso = lat_lon_to_mercator(lat_tromso, lon_tromso)
    u_punta, v_punta = lat_lon_to_mercator(lat_punta, lon_punta)
    
    # (a) Horizontal lines (u = constant) -> circles of latitude
    ax1 = fig.add_subplot(221, projection='3d')
    draw_sphere(ax1)
    
    u_values = [-10, -1, 0, 1, 10]
    v_range = np.linspace(0, 2 * np.pi, 300)
    
    print("PART 3(a): Loxodromes for u = constant (horizontal lines)")
    print("These are parallels (circles of latitude).")
    print("The angle beta = pi/2 (90 degrees) - perpendicular to meridians.")
    print()
    
    for u_const in u_values:
        x, y, z = mercator_parametrization(u_const, v_range)
        ax1.plot(x, y, z, linewidth=2, label=f'u={u_const}')
    
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    ax1.set_title('(a) u=const: beta = pi/2')
    ax1.legend(loc='upper left', fontsize=8)
    
    # (b) Vertical lines (v = constant) -> meridians
    ax2 = fig.add_subplot(222, projection='3d')
    draw_sphere(ax2)
    
    v_values = [0, np.pi / 2, np.pi, 3 * np.pi / 2]
    u_range = np.linspace(-5, 5, 300)
    
    print("PART 3(b): Loxodromes for v = constant (vertical lines)")
    print("These are meridians (great circles through poles).")
    print("The angle beta = 0 - tangent to meridians.")
    print()
    
    for v_const in v_values:
        x, y, z = mercator_parametrization(u_range, v_const)
        ax2.plot(x, y, z, linewidth=2, label=f'v={v_const:.2f}')
    
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Z')
    ax2.set_title('(b) v=const: beta = 0')
    ax2.legend(loc='upper left', fontsize=8)
    
    # (c) Tromso to Punta Arenas with 1 full rotation
    ax3 = fig.add_subplot(223, projection='3d')
    draw_sphere(ax3)
    
    print("PART 3(c): Tromso to Punta Arenas with 1 rotation")
    # Going west (negative direction), add 2*pi for one rotation
    delta_v_direct = v_punta - v_tromso
    delta_v_1rot = delta_v_direct - 2 * np.pi  # One extra rotation westward
    delta_u = u_punta - u_tromso
    t = np.linspace(0, 1, 1000)
    u_lox = u_tromso + t * delta_u
    v_lox = v_tromso + t * delta_v_1rot
    x_lox, y_lox, z_lox = mercator_parametrization(u_lox, v_lox)
    ax3.plot(x_lox, y_lox, z_lox, 'r-', linewidth=2)
    x_t, y_t, z_t = mercator_parametrization(u_tromso, v_tromso)
    x_p, y_p, z_p = mercator_parametrization(u_punta, v_punta)
    ax3.scatter([x_t], [y_t], [z_t], color='green', s=100, label='Tromso')
    ax3.scatter([x_p], [y_p], [z_p], color='blue', s=100, label='Punta Arenas')
    
    # Calculate angle beta
    # On Mercator map, line has slope dv/du
    # tan(beta) = dv/du for the angle with meridians
    slope_1 = delta_v_1rot / delta_u
    beta_1 = np.arctan(slope_1)
    
    print(f"Tromso (u,v) = ({u_tromso:.4f}, {v_tromso:.4f})")
    print(f"Punta Arenas (u,v) = ({u_punta:.4f}, {v_punta:.4f})")
    print(f"Delta v (1 rotation) = {delta_v_1rot:.4f}")
    print(f"Angle beta = {np.degrees(beta_1):.2f} degrees")
    print()
    
    ax3.set_xlabel('X')
    ax3.set_ylabel('Y')
    ax3.set_zlabel('Z')
    ax3.set_title(f'(c) 1 rotation: beta = {np.degrees(beta_1):.1f} deg')
    ax3.legend(loc='upper left', fontsize=8)
    
    # (d) Tromso to Punta Arenas with 3 full rotations
    ax4 = fig.add_subplot(224, projection='3d')
    draw_sphere(ax4)
    
    print("PART 3(d): Tromso to Punta Arenas with 3 rotations")
    
    # Three extra rotations westward
    delta_v_3rot = delta_v_direct - 3 * 2 * np.pi
    
    t = np.linspace(0, 1, 3000)
    u_lox = u_tromso + t * delta_u
    v_lox = v_tromso + t * delta_v_3rot
    
    x_lox, y_lox, z_lox = mercator_parametrization(u_lox, v_lox)
    ax4.plot(x_lox, y_lox, z_lox, 'r-', linewidth=1.5)
    
    # Mark cities
    ax4.scatter([x_t], [y_t], [z_t], color='green', s=100, label='Tromso')
    ax4.scatter([x_p], [y_p], [z_p], color='blue', s=100, label='Punta Arenas')
    
    # Calculate angle beta
    slope_3 = delta_v_3rot / delta_u
    beta_3 = np.arctan(slope_3)
    
    print(f"Delta v (3 rotations) = {delta_v_3rot:.4f}")
    print(f"Angle beta = {np.degrees(beta_3):.2f} degrees")
    print()
    
    ax4.set_xlabel('X')
    ax4.set_ylabel('Y')
    ax4.set_zlabel('Z')
    ax4.set_title(f'(d) 3 rotations: beta = {np.degrees(beta_3):.1f} deg')
    ax4.legend(loc='upper left', fontsize=8)
    plt.tight_layout()
    plt.show()

plot_cylinder_geodesics()
part2a_geodesic_equation()
part2b_omega_zero()
part2c_sympy_solve()
part2d_geodesics_on_pseudosphere()
plot_loxodromes()
