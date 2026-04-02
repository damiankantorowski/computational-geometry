import numpy as np
import matplotlib.pyplot as plt
from itertools import permutations

def location_quiver(text, coords, ax):
    theta, phi = coords
    x = np.sin(theta) * np.cos(phi)
    y = np.sin(theta) * np.sin(phi)
    z = np.cos(theta)
    length = 0.2
    ax.quiver(x, y, z, x, y, z, length=length, color='red', arrow_length_ratio=0.3)
    ax.text(x*(1+length), y*(1+length), z*(1+length), text, fontsize=10)

def great_circle(lon1, lat1, lon2, lat2, ax, num_points=100):
    p1 = np.array([
        np.cos(lat1) * np.cos(lon1),
        np.cos(lat1) * np.sin(lon1),
        np.sin(lat1)
    ])
    p2 = np.array([
        np.cos(lat2) * np.cos(lon2),
        np.cos(lat2) * np.sin(lon2),
        np.sin(lat2)
    ])
    axis = np.cross(p1, p2)
    axis_norm = np.linalg.norm(axis)
    if axis_norm < 1e-10:
        return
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
    points = np.array(points)
    ax.plot(points[:, 0], points[:, 1], points[:, 2], 'red', linewidth=2)

def distance(lon1, lat1, lon2, lat2):
    R = 6371
    p1 = np.array([
        np.cos(lat1) * np.cos(lon1),
        np.cos(lat1) * np.sin(lon1),
        np.sin(lat1)
    ])
    p2 = np.array([
        np.cos(lat2) * np.cos(lon2),
        np.cos(lat2) * np.sin(lon2),
        np.sin(lat2)
    ])
    angle = np.arccos(np.clip(np.dot(p1, p2), -1.0, 1.0))
    return R * angle

cities = {
    'Szczebrzeszyn': (22.978675, 50.694697),
    'Tromsø': (18.954849, 69.649297),
    'Punta Arenas': (-70.907785, -53.162545),
    'Auckland': (174.763331, -36.84846)
}

cities_rad = {name: (np.radians(lon), np.radians(lat)) 
              for name, (lon, lat) in cities.items()}

visit_cities = ['Tromsø', 'Punta Arenas', 'Auckland']
best_distance = float('inf')
best_route = None

for perm in permutations(visit_cities):
    route = ['Szczebrzeszyn'] + list(perm) + ['Szczebrzeszyn']
    total_dist = 0
    for i in range(len(route) - 1):
        lon1, lat1 = cities_rad[route[i]]
        lon2, lat2 = cities_rad[route[i+1]]
        total_dist += distance(lon1, lat1, lon2, lat2)
    if total_dist < best_distance:
        best_distance = total_dist
        best_route = route

print(f"Shortest path: {' -> '.join(best_route)}")
print(f"Total distance: {best_distance:.2f} km")

fig = plt.figure(figsize=(12, 10))
ax = fig.add_subplot(111, projection='3d')
theta = np.linspace(0, np.pi, 50)
phi = np.linspace(0, 2*np.pi, 50)
T, P = np.meshgrid(theta, phi)
x_sphere = np.sin(T) * np.cos(P)
y_sphere = np.sin(T) * np.sin(P)
z_sphere = np.cos(T)
ax.plot_surface(x_sphere, y_sphere, z_sphere, color='lightblue', alpha=0.4, edgecolor='none')

for city_name, (lon, lat) in cities_rad.items():
    theta_coord = np.pi/2 - lat
    phi_coord = lon
    location_quiver(city_name, (theta_coord, phi_coord), ax)

for i in range(len(best_route) - 1):
    lon1, lat1 = cities_rad[best_route[i]]
    lon2, lat2 = cities_rad[best_route[i+1]]
    great_circle(lon1, lat1, lon2, lat2, ax)

ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.set_title(f"Route: {' -> '.join(best_route)}\nDistance: {best_distance:.2f} km")
ax.set_aspect('equal')
plt.show()