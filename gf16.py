"""GF(16) = F_2[x]/(x^4 + x + 1) et algèbre linéaire associée (étape 1 du projet MAYO).

Éléments : entiers 0..15 (bits = coefficients du polynôme). Addition = XOR.
Matrices : np.ndarray de dtype uint8.
"""
import numpy as np

Q = 16
_POLY = 0b10011  # x^4 + x + 1 (polynôme utilisé par MAYO)


def _mul_scalar(a: int, b: int) -> int:
    """Multiplication dans GF(16) par décalages et réduction."""
    r = 0
    while b:
        if b & 1:
            r ^= a
        a <<= 1
        if a & 0x10:
            a ^= _POLY
        b >>= 1
    return r


# Tables d'arithmétique
MUL = np.array([[_mul_scalar(a, b) for b in range(Q)] for a in range(Q)], dtype=np.uint8)
INV = np.zeros(Q, dtype=np.uint8)
for _a in range(1, Q):
    INV[_a] = int(np.where(MUL[_a] == 1)[0][0])


def add(a, b):
    """Addition (= soustraction) dans GF(16), élément par élément."""
    return np.bitwise_xor(a, b)


def mul(a, b):
    """Multiplication élément par élément (broadcast numpy)."""
    return MUL[np.asarray(a, dtype=np.uint8), np.asarray(b, dtype=np.uint8)]


def inv(a: int) -> int:
    if a == 0:
        raise ZeroDivisionError("0 n'a pas d'inverse dans GF(16)")
    return int(INV[a])


def scalar_mul(c: int, A):
    """Multiplication d'un vecteur/matrice par un scalaire c."""
    return MUL[c, np.asarray(A, dtype=np.uint8)]


def mat_mul(A, B):
    """Produit matriciel A (m x n) . B (n x p) sur GF(16)."""
    A = np.asarray(A, dtype=np.uint8)
    B = np.asarray(B, dtype=np.uint8)
    if A.ndim == 1:
        A = A[None, :]
    if B.ndim == 1:
        B = B[:, None]
    prods = MUL[A[:, :, None], B[None, :, :]]  # (m, n, p)
    return np.bitwise_xor.reduce(prods, axis=1)


def transpose(A):
    return np.asarray(A, dtype=np.uint8).T


def rand_matrix(m: int, n: int, rng: np.random.Generator):
    return rng.integers(0, Q, size=(m, n), dtype=np.uint8)


def solve(A, b, rng: np.random.Generator | None = None):
    """Résout A x = b par élimination de Gauss-Jordan sur GF(16).

    Retourne un vecteur solution, ou None si le système est incohérent.
    Si le système est sous-déterminé, les variables libres sont tirées avec rng
    (ou mises à 0 si rng est None).
    """
    A = np.asarray(A, dtype=np.uint8)
    b = np.asarray(b, dtype=np.uint8).reshape(-1)
    m, n = A.shape
    M = np.concatenate([A, b[:, None]], axis=1).copy()

    pivots = []
    r = 0
    for c in range(n):
        if r >= m:
            break
        rows = np.nonzero(M[r:, c])[0]
        if rows.size == 0:
            continue
        p = r + int(rows[0])
        if p != r:
            M[[r, p]] = M[[p, r]]
        M[r] = MUL[INV[M[r, c]], M[r]]  # pivot -> 1
        for i in range(m):
            if i != r and M[i, c]:
                M[i] ^= MUL[M[i, c], M[r]]
        pivots.append(c)
        r += 1

    if np.any(M[r:, n]):  # ligne 0 = b non nul -> incohérent
        return None

    x = np.zeros(n, dtype=np.uint8)
    free = [c for c in range(n) if c not in set(pivots)]
    if rng is not None and free:
        x[free] = rng.integers(0, Q, size=len(free), dtype=np.uint8)
    for i, c in enumerate(pivots):
        val = int(M[i, n])
        for f in free:
            val ^= int(MUL[M[i, f], x[f]])
        x[c] = val
    return x


def rank(A) -> int:
    A = np.asarray(A, dtype=np.uint8).copy()
    m, n = A.shape
    r = 0
    for c in range(n):
        if r >= m:
            break
        rows = np.nonzero(A[r:, c])[0]
        if rows.size == 0:
            continue
        p = r + int(rows[0])
        A[[r, p]] = A[[p, r]]
        A[r] = MUL[INV[A[r, c]], A[r]]
        for i in range(r + 1, m):
            if A[i, c]:
                A[i] ^= MUL[A[i, c], A[r]]
        r += 1
    return r