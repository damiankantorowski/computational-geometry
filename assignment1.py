import numpy as np
import matplotlib.pyplot as plt

def recreate(kappaFun, tauFun, t0=0, t1=10*np.pi, dt=0.001, 
             r0=None, T0=None, N0=None):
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

def evolute(kappaFun, tauFun, t0=0, t1=10*np.pi, dt=0.001, 
            r0=None, T0=None, N0=None):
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
    Evolute = np.empty((n, 3))
    t = t0
    kappa = kappaFun(t)
    Evolute[0] = r + (1.0 / kappa) * N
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
        kappa_new = kappaFun(t + dt)
        Evolute[i] = r + (1.0 / kappa_new) * N
        t = t + dt
    return Evolute

kappaFun_1b = lambda t: 10
tauFun_1b = lambda t: 1
curve_1b = recreate(kappaFun_1b, tauFun_1b)
fig1 = plt.figure(figsize=(10, 8))
ax1 = fig1.add_subplot(111, projection='3d')
ax1.plot(curve_1b[:, 0], curve_1b[:, 1], curve_1b[:, 2])
ax1.set_title('Exercise 1(b): Helix with κ = 10, τ = 1')
ax1.set_aspect('equal')

kappaFun_1c = lambda t: t
tauFun_1c = lambda t: 1.0 / (1 + t)
curve_1c = recreate(kappaFun_1c, tauFun_1c, t0=1)
fig2 = plt.figure(figsize=(10, 8))
ax2 = fig2.add_subplot(111, projection='3d')
ax2.plot(curve_1c[:, 0], curve_1c[:, 1], curve_1c[:, 2])
ax2.set_title('Exercise 1(c): Curve with κ = t, τ = 1/(1+t), t0 = 1')
ax2.set_aspect('equal')

kappaFun_2b = lambda t: 2.0 / np.sqrt(5)
tauFun_2b = lambda t: 1.0 / np.sqrt(5)
curve_2b = recreate(kappaFun_2b, tauFun_2b)
evolute_2b = evolute(kappaFun_2b, tauFun_2b)
fig3 = plt.figure(figsize=(12, 8))
ax3 = fig3.add_subplot(111, projection='3d')
ax3.plot(curve_2b[:, 0], curve_2b[:, 1], curve_2b[:, 2], 
         label='α(t): Circular helix')
ax3.plot(evolute_2b[:, 0], evolute_2b[:, 1], evolute_2b[:, 2], 
         label='β(t): Evolute')
ax3.set_title('Exercise 2(b): Circular Helix and its Evolute')
ax3.set_aspect('equal')
ax3.legend()

kappaFun_2c = lambda t: t
tauFun_2c = lambda t: 1.0 / (1 + t)
curve_2c = recreate(kappaFun_2c, tauFun_2c, t0=1)
evolute_2c = evolute(kappaFun_2c, tauFun_2c, t0=1)
fig4 = plt.figure(figsize=(12, 8))
ax4 = fig4.add_subplot(111, projection='3d')
ax4.plot(curve_2c[:, 0], curve_2c[:, 1], curve_2c[:, 2], 
         label='α(t): Original curve')
ax4.plot(evolute_2c[:, 0], evolute_2c[:, 1], evolute_2c[:, 2], 
         label='β(t): Evolute')
ax4.set_title('Exercise 2(c): Variable Curvature Curve and its Evolute (t0 = 1)')
ax4.set_aspect('equal')
ax4.legend()
plt.show()