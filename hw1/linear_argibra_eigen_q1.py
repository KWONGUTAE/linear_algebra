import numpy as np

# ------------------------
# Q1: Power Method
# ------------------------
def power_method(A, x0, iterations=5):
    np.set_printoptions(precision=5, suppress=True, floatmode='fixed')
    xk = x0 / np.max(np.abs(x0))
    print("Q1: Power Method")
    print(f"{'Iter':<6} {'xk':<30} {'Axk':<30} {'Mk':<10}")
    for i in range(1, iterations + 1):
        Axk = A @ xk
        Mk = np.max(np.abs(Axk))
        xk_next = Axk / Mk
        print(f"{i:<6} {str(xk):<30} {str(Axk):<30} {Mk:<10.5f}")
        xk = xk_next
    print()

# ------------------------
# Main for Q1
# ------------------------
if __name__ == "__main__":
    # Q1 Input
    A1 = np.array([[6, 5],
                   [1, 2]], dtype=float)
    x0_1 = np.array([0, 1], dtype=float)

    # Run Q1
    power_method(A1, x0_1, iterations=5)
