import numpy as np
import random
import matplotlib.pyplot as plt

# ---------- 1. 构造 2x2 矩阵乘法张量 ----------
def build_mm_tensor_2x2():
    """
    T[i,j,k] = 1 if C[k] += A[i] * B[j] contributes
    A, B, C are flattened 2x2 matrices (size 4)
    """
    T = np.zeros((4, 4, 4), dtype=int)

    # index mapping: (row, col) -> idx
    def idx(r, c):
        return 2 * r + c

    for i in range(2):
        for j in range(2):
            for k in range(2):
                a = idx(i, k)
                b = idx(k, j)
                c = idx(i, j)
                T[a, b, c] = 1

    return T


T = build_mm_tensor_2x2()


# ---------- 2. 随机生成秩一张量 ----------
def random_rank1_tensor(values=(-1, 0, 1)):
    u = np.array([random.choice(values) for _ in range(4)])
    v = np.array([random.choice(values) for _ in range(4)])
    w = np.array([random.choice(values) for _ in range(4)])
    return u, v, w


def outer3(u, v, w):
    return np.einsum("i,j,k->ijk", u, v, w)


def plot_error_curve(best_error_history):
    plt.figure(figsize=(8, 5))
    plt.plot(best_error_history)
    plt.xlabel("Search Steps")
    plt.ylabel("Minimum Error So Far")
    plt.title("Minimum Error vs Search Steps")
    plt.grid(True)
    plt.show()



# ---------- 3. 随机搜索分解 ----------


def random_search(T, R=7, trials=200000):
    """
    尝试用 R 个秩一张量拟合 T
    同时记录最小误差随搜索步数的变化
    """
    best_error = np.inf
    best_factors = None
    best_error_history = []

    for step in range(1, trials + 1):
        approx = np.zeros_like(T, dtype=int)
        factors = []

        for _ in range(R):
            u, v, w = random_rank1_tensor()
            approx += outer3(u, v, w)
            factors.append((u, v, w))

        error = np.sum(np.abs(T - approx))

        if error < best_error:
            best_error = error
            best_factors = factors

        # ⭐ 记录当前“截至此步”的最小误差
        best_error_history.append(best_error)

        if error == 0:
            print(f"✅ 找到精确分解！R = {R}, step = {step}")
            plot_error_curve(best_error_history)
            return factors

    print(f"❌ 未找到精确分解，最小误差 = {best_error}")
    plot_error_curve(best_error_history)
    return best_factors



# ---------- 4. 运行搜索 ----------
factors = random_search(T, R=7, trials=1000000)

if factors is not None:
    print("\n示例秩一分量：")
    for i, (u, v, w) in enumerate(factors):
        print(f"Term {i+1}:")
        print("u =", u)
        print("v =", v)
        print("w =", w)
        print()
