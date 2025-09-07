import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

data = np.loadtxt("plane_fit_sample_data_with_delimiter_blank.txt")
points_3d = data[:, :3] 

def tls_plane_fit(points):
    mean = np.mean(points, axis=0)
    centered_points = points - mean
    
    U, S, Vt = np.linalg.svd(centered_points, full_matrices=True)
    
    normal = Vt[-1]
    a, b, c = normal[:3]  
    norm = np.linalg.norm([a, b, c])
    if norm == 0:
        norm = 1e-6  
    a, b, c = a/norm, b/norm, c/norm  
    d = -np.dot(normal[:3], mean[:3]) 
    
    return a, b, c, d

a, b, c, d = tls_plane_fit(points_3d)

fig = plt.figure(figsize=(10, 6))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(points_3d[:, 0], points_3d[:, 1], points_3d[:, 2], color="red", label="모든 점")

x_range = np.linspace(min(points_3d[:, 0]), max(points_3d[:, 0]), 20)
y_range = np.linspace(min(points_3d[:, 1]), max(points_3d[:, 1]), 20)
X, Y = np.meshgrid(x_range, y_range)
zz = (-a * X - b * Y - d) / c if c != 0 else np.zeros_like(X)

surface = ax.plot_surface(X, Y, zz, color="green", alpha=0.5)

from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor="red", label="모든 점"),
    Patch(facecolor="green", alpha=0.5, label="TLS 평면")
]
ax.legend(handles=legend_elements)

ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
ax.set_title("3D Total Least Squares 평면 맞춤")
plt.show()

print(f"TLS 평면 방정식: {a:.2f}x + {b:.2f}y + {c:.2f}z + {d:.2f} = 0")