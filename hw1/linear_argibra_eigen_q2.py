import numpy as np

# ------------------------
# Q2: Inverse Power Method
# ------------------------
def inverse_power_method(A, x0, alpha, iterations=5):
    np.set_printoptions(precision=5, suppress=True, floatmode='fixed')
    n = A.shape[0]
    xk = x0 / np.max(np.abs(x0))
    print(f"Q2: Inverse Power Method (alpha = {alpha})")
    print(f"{'Iter':<6} {'xk':<40} {'yk':<40} {'Mk':<10} {'vk':<10}")
    for i in range(iterations):
        B = A - alpha * np.eye(n)
        yk = np.linalg.solve(B, xk)
        Mk = np.max(np.abs(yk))
        vk = alpha + 1.0 / Mk
        xk_next = yk / Mk
        print(f"{i:<6} {str(xk):<40} {str(yk):<40} {Mk:<10.5f} {vk:<10.5f}")
        xk = xk_next
    print()

# ------------------------
# Main for Q2
# ------------------------
if __name__ == "__main__":
    # Q2 Input
    A2 = np.array([[10, -8, -4],
                   [-8, 13, 4],
                   [-4, 5, 4]], dtype=float)
    x0_2 = np.array([1, 1, 1], dtype=float)
    alpha1 = 1.9   # close to smallest eigenvalue
    alpha2 = 3.3   # close to second smallest eigenvalue

    # Run Q2
    inverse_power_method(A2, x0_2, alpha1, iterations=5)
    inverse_power_method(A2, x0_2, alpha2, iterations=5)
