import numpy as np
import matplotlib.pyplot as plt
import random

def fit_plane(p1, p2, p3):
    v1 = p2 - p1
    v2 = p3 - p1
    normal = np.cross(v1, v2)
    a, b, c = normal
    d = -np.dot(normal, p1)
    norm = np.linalg.norm([a, b, c])
    return a/norm, b/norm, c/norm, d/norm

def point_to_plane_distance(a, b, c, d, pt):
    x, y, z = pt
    return abs(a*x + b*y + c*z + d)

def ransac_plane(points, iterations=100, threshold=0.1, min_inliers_ratio=0.9):
    best_model = None
    best_inliers = []

    min_inliers = int(len(points) * min_inliers_ratio)


    for _ in range(iterations):
        p1, p2, p3 = random.sample(points, 3)
        a, b, c, d = fit_plane(p1, p2, p3)
        inliers = [pt for pt in points if point_to_plane_distance(a, b, c, d, pt) < threshold]
        if len(inliers) > len(best_inliers):
            best_model = (a, b, c, d)
            best_inliers = inliers

            # early stop 
            if len(best_inliers) >= min_inliers:
                break

    return best_model, best_inliers

# Run
data = np.loadtxt("plane_fit_sample_data_with_delimiter_blank.txt")  # or "data3d_comma.txt"
points = [p for p in data]
model, inliers = ransac_plane(points)

# Plot
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
inliers = np.array(inliers)
ax.scatter(data[:,0], data[:,1], data[:,2], color='r', label='All Points')
ax.scatter(inliers[:,0], inliers[:,1], inliers[:,2], color='b', label='Inliers')

# Plane drawing
a, b, c, d = model
xx, yy = np.meshgrid(np.linspace(min(data[:,0]), max(data[:,0]), 10),
                     np.linspace(min(data[:,1]), max(data[:,1]), 10))
zz = (-a * xx - b * yy - d) / c
ax.plot_surface(xx, yy, zz, alpha=0.5, color='green')
ax.set_title("RANSAC Plane Fitting")
plt.legend()
plt.show()
