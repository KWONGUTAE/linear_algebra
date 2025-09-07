import numpy as np
import matplotlib.pyplot as plt

data = np.loadtxt("line_fit_sample_data_with_delimiter_blank.txt") 
points = data  

def tls_line_fit(points):
    x_mean = np.mean(points[:, 0])
    y_mean = np.mean(points[:, 1])
    centered_points = points - np.array([x_mean, y_mean])

    U, S, Vt = np.linalg.svd(centered_points, full_matrices=True)

    normal = Vt[-1]
    a, b = normal  

    if b == 0:
        b += 1e-6
    m = -a / b
    c = y_mean - m * x_mean

    return m, c

m, c = tls_line_fit(points)

plt.scatter(points[:, 0], points[:, 1], color="red", label="모든 점")
x_vals = np.linspace(min(points[:, 0]), max(points[:, 0]), 100)
y_vals = m * x_vals + c
plt.plot(x_vals, y_vals, color="green", label="TLS 선")
plt.legend()
plt.title("Total Least Squares 선 맞춤")
plt.xlabel("X")
plt.ylabel("Y")
plt.grid(True)
plt.show()

print(f"맞춘 선: y = {m:.2f}x + {c:.2f}")