import numpy as np
import random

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


# ---------- 3. 随机搜索分解 ----------
def random_search(T, R=7, trials=200000):
    """
    尝试用 R 个秩一张量拟合 T
    """
    best_error = np.inf
    best_factors = None

    for _ in range(trials):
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

        if error == 0:
            print(f"✅ 找到精确分解！R = {R}")
            return factors

    print(f"❌ 未找到精确分解，最小误差 = {best_error}")
    return best_factors


# ---------- 4. 运行搜索 ----------
factors = random_search(T, R=7, trials=3000000)

if factors is not None:
    print("\n示例秩一分量：")
    for i, (u, v, w) in enumerate(factors):
        print(f"Term {i+1}:")
        print("u =", u)
        print("v =", v)
        print("w =", w)
        print()
