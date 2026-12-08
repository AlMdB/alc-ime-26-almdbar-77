import numpy as np


def imagem_espelhada(v, a, b):
    tol = 1e-10
    v = np.asarray(v, dtype=float).reshape(-1, 1)
    a = np.asarray(a, dtype=float).reshape(-1, 1)
    b = np.asarray(b, dtype=float).reshape(-1, 1)
    if not (v.shape == a.shape == b.shape):
        raise ValueError("v, a e b devem ter a mesma dimensão n.")

    na = np.linalg.norm(a)
    if na == 0.0:
        raise ValueError("a e b devem ser linearmente independentes.")
    q1 = a / na # 

    w = b - q1 * (q1.T @ b)
    w = w - q1 * (q1.T @ w)
    nw = np.linalg.norm(w)
    if nw <= tol * np.linalg.norm(b):
        raise ValueError("a e b devem ser linearmente independentes.")
    q2 = w / nw

    p = q1 * (q1.T @ v) + q2 * (q2.T @ v)
    return 2.0 * p - v