import numpy as np
import matplotlib.pyplot as plt

cities = {
    'Szczebrzeszyn': (22.978675, 50.694697),
    'Tromsø': (18.954849, 69.649297),
    'Punta Arenas': (-70.907785, -53.162545),
    'Auckland': (174.763331, -36.84846)
}
cities_rad = {name: (np.radians(lon), np.radians(lat)) 
              for name, (lon, lat) in cities.items()}
route = ['Szczebrzeszyn', 'Tromsø', 'Auckland', 'Punta Arenas', 'Szczebrzeszyn']
R_earth = 6371

def lat_lon_to_cartesian(lon, lat):
    x = np.cos(lat) * np.cos(lon)
    y = np.cos(lat) * np.sin(lon)
    z = np.sin(lat)
    return np.array([x, y, z])

def cartesian_to_lat_lon(x, y, z):
    lat = np.arcsin(np.clip(z, -1, 1))
    lon = np.arctan2(y, x)
    return lon, lat

def location_quiver(text, lon, lat, ax, color='red'):
    x, y, z = lat_lon_to_cartesian(lon, lat)
    length = 0.2
    ax.quiver(x, y, z, x, y, z, length=length, color=color, arrow_length_ratio=0.3)
    ax.text(x*(1+length), y*(1+length), z*(1+length), text, fontsize=9)

def draw_sphere(ax, alpha=0.3):
    theta = np.linspace(0, np.pi, 50)
    phi = np.linspace(0, 2*np.pi, 50)
    T, P = np.meshgrid(theta, phi)
    x_sphere = np.sin(T) * np.cos(P)
    y_sphere = np.sin(T) * np.sin(P)
    z_sphere = np.cos(T)
    ax.plot_surface(x_sphere, y_sphere, z_sphere, color='lightblue', alpha=alpha, edgecolor='none')

def great_circle_points(lon1, lat1, lon2, lat2, num_points=100):
    p1 = lat_lon_to_cartesian(lon1, lat1)
    p2 = lat_lon_to_cartesian(lon2, lat2)
    axis = np.cross(p1, p2)
    axis_norm = np.linalg.norm(axis)
    axis = axis / axis_norm
    angle = np.arccos(np.clip(np.dot(p1, p2), -1.0, 1.0))
    t = np.linspace(0, angle, num_points)
    points = []
    for theta in t:
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)
        v_rot = (p1 * cos_t + 
                 np.cross(axis, p1) * sin_t + 
                 axis * np.dot(axis, p1) * (1 - cos_t))
        points.append(v_rot)
    return np.array(points)

def great_circle_distance(lon1, lat1, lon2, lat2, R=R_earth):
    p1 = lat_lon_to_cartesian(lon1, lat1)
    p2 = lat_lon_to_cartesian(lon2, lat2)
    angle = np.arccos(np.clip(np.dot(p1, p2), -1.0, 1.0))
    return R * angle

def stereographic_project(lon, lat):
    # Avoid singularity at north pole
    if lat > np.pi/2 - 1e-10:
        return np.inf, np.inf
    denom = 1 - np.sin(lat)
    # Prevent division by zero
    if np.abs(denom) < 1e-10:
        return np.inf, np.inf
    X = np.cos(lat) * np.cos(lon) / denom
    Y = np.cos(lat) * np.sin(lon) / denom
    return X, Y

def stereographic_inverse(X, Y):
    r_sq = X**2 + Y**2
    lat = np.arcsin((r_sq - 1) / (r_sq + 1))
    lon = np.arctan2(Y, X)
    return lon, lat

def stereographic_curve_on_sphere(X1, Y1, X2, Y2, num_points=100):
    t = np.linspace(0, 1, num_points)
    X = X1 + t * (X2 - X1)
    Y = Y1 + t * (Y2 - Y1)
    points = []
    for i in range(len(t)):
        lon, lat = stereographic_inverse(X[i], Y[i])
        points.append(lat_lon_to_cartesian(lon, lat))
    return np.array(points)

def stereographic_arc_length(X1, Y1, X2, Y2, R=R_earth, num_points=1000):
    t = np.linspace(0, 1, num_points)
    X = X1 + t * (X2 - X1)
    Y = Y1 + t * (Y2 - Y1)
    dX = X2 - X1
    dY = Y2 - Y1
    integrand = 2 / (1 + X**2 + Y**2)  # This is 2/(1+r^2)
    # ds = 2/(1+r^2) * sqrt(dX^2 + dY^2) dt
    ds_dt = integrand * np.sqrt(dX**2 + dY**2)
    # Numerical integration using trapezoidal rule
    length = np.trapezoid(ds_dt, t)
    return R * length

def mercator_project(lon, lat):
    # Avoid singularities at poles
    lat = np.clip(lat, -np.pi/2 + 1e-10, np.pi/2 - 1e-10)
    u = np.log(np.tan(np.pi/4 + lat/2))
    v = lon
    return u, v

def mercator_inverse(u, v):
    lat = 2 * np.arctan(np.exp(u)) - np.pi/2
    lon = v
    return lon, lat

def mercator_parametrization(u, v):
    x = 1/np.cosh(u) * np.cos(v)
    y = 1/np.cosh(u) * np.sin(v)
    z = np.tanh(u)
    return np.array([x, y, z])

def mercator_curve_on_sphere(u1, v1, u2, v2, num_points=100):
    t = np.linspace(0, 1, num_points)
    u = u1 + t * (u2 - u1)
    v = v1 + t * (v2 - v1)
    points = []
    for i in range(len(t)):
        pt = mercator_parametrization(u[i], v[i])
        points.append(pt)
    return np.array(points)

def mercator_arc_length(u1, v1, u2, v2, R=R_earth, num_points=1000):
    t = np.linspace(0, 1, num_points)
    u = u1 + t * (u2 - u1)
    v = v1 + t * (v2 - v1)
    du = u2 - u1
    dv = v2 - v1
    # Metric coefficient: sech^2(u)
    sech_u = 1 / np.cosh(u)
    # ds = sech(u) * sqrt(du^2 + dv^2) dt
    ds_dt = sech_u * np.sqrt(du**2 + dv**2)
    # Numerical integration
    length = np.trapezoid(ds_dt, t)
    return R * length

def lambert_project(lon, lat):
    x = lon
    y = np.sin(lat)
    return x, y

def lambert_inverse(x, y):
    y = np.clip(y, -1, 1)
    lon = x
    lat = np.arcsin(y)
    return lon, lat

def lambert_curve_on_sphere(x1, y1, x2, y2, num_points=100):
    t = np.linspace(0, 1, num_points)
    x = x1 + t * (x2 - x1)
    y = y1 + t * (y2 - y1)
    points = []
    for i in range(len(t)):
        lon, lat = lambert_inverse(x[i], y[i])
        points.append(lat_lon_to_cartesian(lon, lat))
    return np.array(points)

def lambert_arc_length(x1, y1, x2, y2, R=R_earth, num_points=1000):
    t = np.linspace(0, 1, num_points)
    x = x1 + t * (x2 - x1)
    y = y1 + t * (y2 - y1)
    dx = x2 - x1
    dy = y2 - y1
    # Clip y to avoid singularity
    y = np.clip(y, -0.9999, 0.9999)
    # Metric: ds^2 = (1-y^2)dx^2 + (1/(1-y^2))dy^2
    # ds/dt = sqrt((1-y^2)*(dx/dt)^2 + (1/(1-y^2))*(dy/dt)^2)
    one_minus_y_sq = 1 - y**2
    ds_dt = np.sqrt(one_minus_y_sq * dx**2 + (1/one_minus_y_sq) * dy**2)
    # Numerical integration
    length = np.trapezoid(ds_dt, t)
    return R * length

# Precompute projected coordinates  
stereo_coords = {}
for city in route[:-1]:
    lon, lat = cities_rad[city]
    X, Y = stereographic_project(lon, lat)
    stereo_coords[city] = (X, Y)
mercator_coords = {}
for city in route[:-1]:
    lon, lat = cities_rad[city]
    u, v = mercator_project(lon, lat)
    mercator_coords[city] = (u, v)
lambert_coords = {}
for city in route[:-1]:
    lon, lat = cities_rad[city]
    x, y = lambert_project(lon, lat)
    lambert_coords[city] = (x, y)
# Calculate route distances
gc_distance = 0
for i in range(len(route) - 1):
    lon1, lat1 = cities_rad[route[i]]
    lon2, lat2 = cities_rad[route[i+1]]
    d = great_circle_distance(lon1, lat1, lon2, lat2)
    gc_distance += d
print(f"Great Circle Route: {gc_distance:.2f} km")
stereo_distance = 0
for i in range(len(route) - 1):
    X1, Y1 = stereo_coords[route[i]]
    X2, Y2 = stereo_coords[route[i+1]]
    d = stereographic_arc_length(X1, Y1, X2, Y2)
    stereo_distance += d
print(f"Stereographic Projection Route: {stereo_distance:.2f} km")
mercator_distance = 0
for i in range(len(route) - 1):
    u1, v1 = mercator_coords[route[i]]
    u2, v2 = mercator_coords[route[i+1]]
    d = mercator_arc_length(u1, v1, u2, v2)
    mercator_distance += d
print(f"Mercator Projection Route: {mercator_distance:.2f} km")
lambert_distance = 0
for i in range(len(route) - 1):
    x1, y1 = lambert_coords[route[i]]
    x2, y2 = lambert_coords[route[i+1]]
    d = lambert_arc_length(x1, y1, x2, y2)
    lambert_distance += d
print(f"Lambert Projection Route: {lambert_distance:.2f} km")
# Plot stereographic projection
fig1, (ax1a, ax1b) = plt.subplots(1, 2, figsize=(14, 6))
fig1.suptitle('Stereographic Projection Route', fontsize=14)
ax1a.set_title('Stereographic Plane')
for city in route[:-1]:
    X, Y = stereo_coords[city]
    ax1a.plot(X, Y, 'ko', markersize=8)
    ax1a.annotate(city, (X, Y), textcoords="offset points", xytext=(5, 5), fontsize=9)
for i in range(len(route) - 1):
    X1, Y1 = stereo_coords[route[i]]
    X2, Y2 = stereo_coords[route[i+1]]
    ax1a.plot([X1, X2], [Y1, Y2], 'b--', linewidth=1.5)
ax1a.set_xlabel('X')
ax1a.set_ylabel('Y')
ax1a.grid(True, alpha=0.3)
ax1a.set_aspect('equal')
ax1b = fig1.add_subplot(122, projection='3d')
ax1b.set_title('Preimage on Sphere')
draw_sphere(ax1b)
for city in route[:-1]:
    lon, lat = cities_rad[city]
    location_quiver(city, lon, lat, ax1b)
for i in range(len(route) - 1):
    X1, Y1 = stereo_coords[route[i]]
    X2, Y2 = stereo_coords[route[i+1]]
    points = stereographic_curve_on_sphere(X1, Y1, X2, Y2)
    ax1b.plot(points[:, 0], points[:, 1], points[:, 2], 'b--', linewidth=2)
ax1b.set_xlabel('X')
ax1b.set_ylabel('Y')
ax1b.set_zlabel('Z')
ax1b.set_aspect('equal')
# Plot mercator projection
fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(14, 6))
fig2.suptitle('Mercator Projection Route', fontsize=14)
ax2a.set_title('Mercator uv-Plane')
for city in route[:-1]:
    u, v = mercator_coords[city]
    ax2a.plot(v, u, 'ko', markersize=8)
    ax2a.annotate(city, (v, u), textcoords="offset points", xytext=(5, 5), fontsize=9)
for i in range(len(route) - 1):
    u1, v1 = mercator_coords[route[i]]
    u2, v2 = mercator_coords[route[i+1]]
    ax2a.plot([v1, v2], [u1, u2], 'g-.', linewidth=1.5)
ax2a.set_xlabel('v (longitude)')
ax2a.set_ylabel('u')
ax2a.grid(True, alpha=0.3)
ax2b = fig2.add_subplot(122, projection='3d')
ax2b.set_title('Preimage on Sphere')
draw_sphere(ax2b)
for city in route[:-1]:
    lon, lat = cities_rad[city]
    location_quiver(city, lon, lat, ax2b, color='green')
for i in range(len(route) - 1):
    u1, v1 = mercator_coords[route[i]]
    u2, v2 = mercator_coords[route[i+1]]
    points = mercator_curve_on_sphere(u1, v1, u2, v2)
    ax2b.plot(points[:, 0], points[:, 1], points[:, 2], 'g-.', linewidth=2)
ax2b.set_xlabel('X')
ax2b.set_ylabel('Y')
ax2b.set_zlabel('Z')
ax2b.set_aspect('equal')
# Plot lambert projection
fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(14, 6))
fig3.suptitle('Lambert Cylindrical Equal-Area Projection Route', fontsize=14)
ax3a.set_title('Lambert Plane (Cylinder unrolled)')
for city in route[:-1]:
    x, y = lambert_coords[city]
    ax3a.plot(x, y, 'ko', markersize=8)
    ax3a.annotate(city, (x, y), textcoords="offset points", xytext=(5, 5), fontsize=9)
for i in range(len(route) - 1):
    x1, y1 = lambert_coords[route[i]]
    x2, y2 = lambert_coords[route[i+1]]
    ax3a.plot([x1, x2], [y1, y2], 'm:', linewidth=2)
ax3a.set_xlabel('x (longitude)')
ax3a.set_ylabel('y = sin(latitude)')
ax3a.grid(True, alpha=0.3)
ax3a.set_xlim(-np.pi, np.pi)
ax3a.set_ylim(-1.1, 1.1)
ax3b = fig3.add_subplot(122, projection='3d')
ax3b.set_title('Preimage on Sphere')
draw_sphere(ax3b)
for city in route[:-1]:
    lon, lat = cities_rad[city]
    location_quiver(city, lon, lat, ax3b, color='purple')
for i in range(len(route) - 1):
    x1, y1 = lambert_coords[route[i]]
    x2, y2 = lambert_coords[route[i+1]]
    points = lambert_curve_on_sphere(x1, y1, x2, y2)
    ax3b.plot(points[:, 0], points[:, 1], points[:, 2], 'm:', linewidth=2)
ax3b.set_xlabel('X')
ax3b.set_ylabel('Y')
ax3b.set_zlabel('Z')
ax3b.set_aspect('equal')
# Plot all routes comparison
fig4 = plt.figure(figsize=(12, 10))
ax4 = fig4.add_subplot(111, projection='3d')
ax4.set_title(f'All Routes Comparison\n'
                f'Great Circle: {gc_distance:.0f} km | '
                f'Stereographic: {stereo_distance:.0f} km | '
                f'Mercator: {mercator_distance:.0f} km | '
                f'Lambert: {lambert_distance:.0f} km', fontsize=11)
draw_sphere(ax4)
for city in route[:-1]:
    lon, lat = cities_rad[city]
    location_quiver(city, lon, lat, ax4, color='black')
for i in range(len(route) - 1):
    lon1, lat1 = cities_rad[route[i]]
    lon2, lat2 = cities_rad[route[i+1]]
    points = great_circle_points(lon1, lat1, lon2, lat2)
    ax4.plot(points[:, 0], points[:, 1], points[:, 2], 'r-', linewidth=2, 
                label='Great Circle' if i == 0 else '')
for i in range(len(route) - 1):
    X1, Y1 = stereo_coords[route[i]]
    X2, Y2 = stereo_coords[route[i+1]]
    points = stereographic_curve_on_sphere(X1, Y1, X2, Y2)
    ax4.plot(points[:, 0], points[:, 1], points[:, 2], 'b--', linewidth=2,
                label='Stereographic' if i == 0 else '')
for i in range(len(route) - 1):
    u1, v1 = mercator_coords[route[i]]
    u2, v2 = mercator_coords[route[i+1]]
    points = mercator_curve_on_sphere(u1, v1, u2, v2)
    ax4.plot(points[:, 0], points[:, 1], points[:, 2], 'g-.', linewidth=2,
                label='Mercator' if i == 0 else '')
for i in range(len(route) - 1):
    x1, y1 = lambert_coords[route[i]]
    x2, y2 = lambert_coords[route[i+1]]
    points = lambert_curve_on_sphere(x1, y1, x2, y2)
    ax4.plot(points[:, 0], points[:, 1], points[:, 2], 'm:', linewidth=2,
                label='Lambert' if i == 0 else '')
ax4.set_xlabel('X')
ax4.set_ylabel('Y')
ax4.set_zlabel('Z')
ax4.set_aspect('equal')
ax4.legend(loc='upper left')
plt.tight_layout()
plt.show()