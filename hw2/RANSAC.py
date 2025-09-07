import numpy as np
import matplotlib.pyplot as plt
import random

def fit_line(p1, p2):
    x1, y1 = p1
    x2, y2 = p2
    if x1 == x2: x2 += 1e-6  # Avoid divide by zero
    m = (y2 - y1) / (x2 - x1)
    b = y1 - m * x1
    return m, b

def calculate_error(m, b, point):
    x, y = point
    y_pred = m * x + b
    return abs(y - y_pred)

def ransac_line(points, iterations=100, threshold=1.0, min_inliers_ratio=0.9):
    best_model = None
    best_inliers = []

    min_inliers = int(len(points) * min_inliers_ratio)

    for _ in range(iterations):
        p1, p2 = random.sample(points, 2)
        m, b = fit_line(p1, p2)

        inliers = [pt for pt in points if calculate_error(m, b, pt) < threshold]

        if len(inliers) > len(best_inliers):
            best_model = (m, b)
            best_inliers = inliers

            # early stop 
            if len(best_inliers) >= min_inliers:
                break

    return best_model, best_inliers



# Run
data = np.loadtxt("line_fit_sample_data_with_delimiter_blank.txt")  # or "data_comma.txt" with delimiter=","
points = [tuple(p) for p in data]
model, inliers = ransac_line(points)

# Plot
plt.scatter(*zip(*points), color="red", label="All Points")
plt.scatter(*zip(*inliers), color="blue", label="Inliers")
x_vals = np.linspace(min(data[:,0]), max(data[:,0]), 100)
y_vals = model[0] * x_vals + model[1]
plt.plot(x_vals, y_vals, color="green", label="RANSAC Line")
plt.legend()
plt.title("RANSAC Line Fitting")
plt.show()
