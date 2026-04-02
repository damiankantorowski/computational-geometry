import sympy as sp
import numpy as np
import matplotlib.pyplot as plt

def recreate(kappaFun, tauFun, t0=0, t1=10*np.pi, dt=0.001, r0=None, T0=None, N0=None):
    if r0 is None:
        r0 = np.array([0.0, 0.0, 0.0])
    else:
        r0 = np.array(r0, dtype=float)
    if T0 is None:
        T0 = np.array([1.0, 0.0, 0.0])
    else:
        T0 = np.array(T0, dtype=float)
    if N0 is None:
        N0 = np.array([0.0, 1.0, 0.0])
    else:
        N0 = np.array(N0, dtype=float)
    n = int((t1 - t0) / dt)
    r = r0.copy()
    T = T0.copy()
    N = N0.copy()
    B = np.cross(T, N)
    Curve = np.empty((n, 3))
    Curve[0] = r
    t = t0
    for i in range(1, n):
        kappa = kappaFun(t)
        tau = tauFun(t)
        dT = kappa * N * dt
        dN = (-kappa * T + tau * B) * dt
        dB = (-tau * N) * dt
        T = T + dT
        T = T / np.linalg.norm(T)
        N = N + dN
        N = N - np.dot(N, T) * T
        N = N / np.linalg.norm(N)
        B = np.cross(T, N)
        r = r + T * dt
        Curve[i] = r
        t = t + dt
    return Curve

def recreate2(kappaFun, tauFun, t0=0, r0=None, T0=None, N0=None):
    if r0 is None:
        r0 = [0, 0, 0]
    if T0 is None:
        T0 = [1, 0, 0]
    if N0 is None:
        N0 = [0, 1, 0]
    t = sp.Symbol('t', real=True)
    T0_vec = sp.Matrix(T0)
    T0_vec = T0_vec / T0_vec.norm()
    N0_vec = sp.Matrix(N0)
    N0_vec = N0_vec / N0_vec.norm()
    B0_vec = T0_vec.cross(N0_vec)
    T1, T2, T3 = sp.Function('T1')(t), sp.Function('T2')(t), sp.Function('T3')(t)
    N1, N2, N3 = sp.Function('N1')(t), sp.Function('N2')(t), sp.Function('N3')(t)
    B1, B2, B3 = sp.Function('B1')(t), sp.Function('B2')(t), sp.Function('B3')(t)
    equations = [
        sp.Eq(sp.diff(T1, t), kappaFun * N1),
        sp.Eq(sp.diff(T2, t), kappaFun * N2),
        sp.Eq(sp.diff(T3, t), kappaFun * N3),
        sp.Eq(sp.diff(N1, t), -kappaFun * T1 + tauFun * B1),
        sp.Eq(sp.diff(N2, t), -kappaFun * T2 + tauFun * B2),
        sp.Eq(sp.diff(N3, t), -kappaFun * T3 + tauFun * B3),
        sp.Eq(sp.diff(B1, t), -tauFun * N1),
        sp.Eq(sp.diff(B2, t), -tauFun * N2),
        sp.Eq(sp.diff(B3, t), -tauFun * N3)
    ]
    ics = {
        T1.subs(t, t0): T0_vec[0],
        T2.subs(t, t0): T0_vec[1],
        T3.subs(t, t0): T0_vec[2],
        N1.subs(t, t0): N0_vec[0],
        N2.subs(t, t0): N0_vec[1],
        N3.subs(t, t0): N0_vec[2],
        B1.subs(t, t0): B0_vec[0],
        B2.subs(t, t0): B0_vec[1],
        B3.subs(t, t0): B0_vec[2]
    }
    solutions = sp.dsolve(equations, ics=ics)
    # If dsolve returns a list of solutions, we need to extract them accordingly
    if isinstance(solutions, list):
        T1_sol = solutions[0].rhs
        T2_sol = solutions[1].rhs
        T3_sol = solutions[2].rhs
    else:
        T1_sol = solutions[T1]
        T2_sol = solutions[T2]
        T3_sol = solutions[T3]
    x = r0[0] + sp.integrate(T1_sol, (t, t0, t))
    y = r0[1] + sp.integrate(T2_sol, (t, t0, t))
    z = r0[2] + sp.integrate(T3_sol, (t, t0, t))
    Curve2 = sp.Matrix([x, y, z])
    return Curve2

def kappa_func(t):
    return kappa_val

def tau_func(t):
    return tau_val

t0 = 0
t1 = 10 * np.pi
dt = 0.001
kappa_val = 10
tau_val = 1/10

r0_R1 = (1, 2, 3)
T0_R1 = (1/np.sqrt(2), 1/np.sqrt(2), 0)
N0_R1 = (1/np.sqrt(2), -1/np.sqrt(2), 0)
R1 = recreate(kappa_func, tau_func, t0=t0, t1=t1, dt=dt, r0=r0_R1, T0=T0_R1, N0=N0_R1)

r0_R2 = (-1, 1, 2)
T0_R2 = (2/np.sqrt(3), 1/np.sqrt(3), 0)
N0_R2 = (-1/np.sqrt(3), 2/np.sqrt(3), 0)
t = sp.Symbol('t', real=True)
kappa_sym = kappa_val
tau_sym = tau_val
R2_symbolic = recreate2(kappa_sym, tau_sym, t0=t0, r0=r0_R2, T0=T0_R2, N0=N0_R2)
R2_func = sp.lambdify(t, R2_symbolic, 'numpy')
t_vals = np.arange(t0, t1, dt)
R2_points = np.array([R2_func(t_val) for t_val in t_vals])
R2 = R2_points.reshape(-1, 3)

p1_R1 = np.array(r0_R1)
p1_R2 = np.array(r0_R2)
T1_R1 = np.array(T0_R1) / np.linalg.norm(T0_R1)
N1_R1 = np.array(N0_R1) / np.linalg.norm(N0_R1)
B1_R1 = np.cross(T1_R1, N1_R1)
T1_R2 = np.array(T0_R2) / np.linalg.norm(T0_R2)
N1_R2 = np.array(N0_R2) / np.linalg.norm(N0_R2)
B1_R2 = np.cross(T1_R2, N1_R2)

Frame_R1 = np.column_stack([T1_R1, N1_R1, B1_R1])
Frame_R2 = np.column_stack([T1_R2, N1_R2, B1_R2])
R = Frame_R1 @ Frame_R2.T
b = p1_R1 - R @ p1_R2
R_sym = sp.Matrix(R)
b_sym = sp.Matrix(b)
R3_symbolic = R_sym * R2_symbolic + b_sym
print("Analytic expression for R3:")
sp.pprint(R3_symbolic)

R3_func = sp.lambdify(t, R3_symbolic, 'numpy')
R3_points = np.array([R3_func(t_val) for t_val in t_vals])
R3 = R3_points.reshape(-1, 3)

fig = plt.figure(figsize=(12, 10))
ax = fig.add_subplot(111, projection='3d')
ax.plot(R1[:, 0], R1[:, 1], R1[:, 2], label='R1', linewidth=2)
ax.plot(R2[:, 0], R2[:, 1], R2[:, 2], label='R2', linewidth=2)
ax.plot(R3[:, 0], R3[:, 1], R3[:, 2], label='R3 (transformed R2)', linestyle='--', linewidth=2)
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.set_title('Curves R1, R2, and Transformed R2 (R3)')
ax.set_aspect('equal')
ax.legend()
ax.grid(True)
plt.tight_layout()
plt.show()
