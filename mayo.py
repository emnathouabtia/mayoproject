"""MAYO simplifié : clés, évaluation de P, whipping P*, signature et vérification.

Notations (comme dans la spec MAYO) :
    n = nombre de variables, m = nombre d'équations, o = dimension de l'espace d'huile,
    v = n - o (variables "vinaigre"), k = nombre d'itérations (whipping).

Chaque forme quadratique P_i (i = 1..m) est représentée par une matrice n x n triangulaire supérieure :
        [ P1_i  P2_i ]      P1_i : v x v (triangulaire sup.)
  P_i = [  0    P3_i ]      P2_i : v x o
                            P3_i : o x o (triangulaire sup.)
et P_i(x) = x^T P_i x.

Clé secrète : O (v x o). L'espace d'huile est { (O y, y) : y dans GF(16)^o }.
Clé publique : (P1, P2, P3) avec P3_i = Upper(O^T P1_i O + O^T P2_i)
(en caractéristique 2, "moins" = "plus"). Ainsi P_i s'annule sur l'espace d'huile.
"""
from dataclasses import dataclass
from hashlib import shake_256
import numpy as np
import gf16 as gf


@dataclass(frozen=True)
class Params:
    n: int
    m: int
    o: int
    k: int

    @property
    def v(self) -> int:
        return self.n - self.o


TOY = Params(n=10, m=8, o=3, k=3)      # pour valider à la main
MAYO1 = Params(n=86, m=78, o=8, k=10)  # paramètres de la spec (niveau 1)


def upper(M):
    """Upper(M) : triangulaire sup. U avec U_ii = M_ii et U_ij = M_ij + M_ji (i < j).
    Propriété : y^T U y = y^T M y pour tout y."""
    M = np.asarray(M, dtype=np.uint8)
    U = np.triu(M)
    U ^= np.triu(M.T, k=1)
    return U


def keygen(p: Params, rng: np.random.Generator):
    """Retourne (sk, pk). sk = O ; pk = (P1, P2, P3) avec shapes (m,v,v), (m,v,o), (m,o,o)."""
    v, o, m = p.v, p.o, p.m
    O = gf.rand_matrix(v, o, rng)
    P1 = np.stack([np.triu(gf.rand_matrix(v, v, rng)) for _ in range(m)])
    P2 = np.stack([gf.rand_matrix(v, o, rng) for _ in range(m)])
    OT = gf.transpose(O)
    P3 = np.stack([
        upper(gf.add(gf.mat_mul(gf.mat_mul(OT, P1[i]), O), gf.mat_mul(OT, P2[i])))
        for i in range(m)
    ])
    return O, (P1, P2, P3)


def full_matrices(pk, p: Params):
    """Assemble les m matrices n x n P_i = [[P1, P2], [0, P3]]."""
    P1, P2, P3 = pk
    Ps = np.zeros((p.m, p.n, p.n), dtype=np.uint8)
    Ps[:, :p.v, :p.v] = P1
    Ps[:, :p.v, p.v:] = P2
    Ps[:, p.v:, p.v:] = P3
    return Ps


def bil(Ms, x, y):
    """(x^T M_r y)_r pour une pile de matrices Ms de forme (r, a, b). Vectorisé."""
    x = np.asarray(x, dtype=np.uint8)
    y = np.asarray(y, dtype=np.uint8)
    My = np.bitwise_xor.reduce(gf.MUL[Ms, y[None, None, :]], axis=2)   # (r, a)
    return np.bitwise_xor.reduce(gf.MUL[x[None, :], My], axis=1)       # (r,)


def eval_P(Ps, x):
    """P(x) = (x^T P_i x)_{i=1..m}, retourne un vecteur de m éléments de GF(16)."""
    return bil(Ps, x, x)


def eval_P_polar(Ps, x, y):
    """Forme polaire P'(x, y) = P(x + y) + P(x) + P(y) = x^T (P_i + P_i^T) y (bilinéaire)."""
    return bil(Ps, x, y) ^ bil(Ps, y, x)


def oil_vector(O, y):
    """Vecteur de l'espace d'huile associé à y : (O y, y)."""
    Oy = gf.mat_mul(O, np.asarray(y, dtype=np.uint8)).reshape(-1)
    return np.concatenate([Oy, np.asarray(y, dtype=np.uint8)])


# ----------------------------------------------------------------------------
# Whipping (P*), signature, vérification
# ----------------------------------------------------------------------------
SALT_BYTES = 16


def companion(f, m):
    """Matrice Z (m x m) de la multiplication par z dans GF(16)[z]/(f(z)),
    f(z) = z^m + f_{m-1} z^{m-1} + ... + f_0 (f = [f_0, ..., f_{m-1}]). Base : 1, z, ..., z^{m-1}."""
    Z = np.zeros((m, m), dtype=np.uint8)
    for c in range(m - 1):
        Z[c + 1, c] = 1            # z * z^c = z^{c+1}
    Z[:, m - 1] = np.asarray(f, dtype=np.uint8)   # z^m = f_0 + ... + f_{m-1} z^{m-1} (car. 2)
    return Z


def default_f(m):
    """ATTENTION : polynôme f(z) = z^m + z + 1 par défaut (pour que le code tourne).
    Pour être fidèle à la spec MAYO, remplace-le par le f(z) donné dans la spec pour tes paramètres."""
    f = np.zeros(m, dtype=np.uint8)
    f[0] = 1
    f[1] = 1
    return f


def emulsifiers(p: Params, f=None):
    """E_ij = Z^l pour les couples i <= j, dans l'ordre (0,0), (0,1), ..., (k-1,k-1)."""
    Z = companion(default_f(p.m) if f is None else f, p.m)
    E, cur = {}, np.eye(p.m, dtype=np.uint8)
    for i in range(p.k):
        for j in range(i, p.k):
            E[(i, j)] = cur
            cur = gf.mat_mul(cur, Z)
    return E


def hash_to_target(msg: bytes, salt: bytes, m: int):
    """t = SHAKE256( SHAKE256(msg) || salt ), m éléments de GF(16) (un par demi-octet)."""
    d = shake_256(shake_256(msg).digest(32) + salt).digest((m + 1) // 2)
    nib = np.empty(2 * len(d), dtype=np.uint8)
    nib[0::2] = [b & 0x0F for b in d]
    nib[1::2] = [b >> 4 for b in d]
    return nib[:m]


def whip(Ps, S, E, p: Params):
    """P*(s_1..s_k) = sum_{i<=j} E_ij . P(s_i, s_j), avec P(s_i,s_i) = P(s_i)
    et P(s_i, s_j) = forme polaire pour i < j."""
    acc = np.zeros(p.m, dtype=np.uint8)
    for i in range(p.k):
        for j in range(i, p.k):
            val = eval_P(Ps, S[i]) if i == j else eval_P_polar(Ps, S[i], S[j])
            acc ^= gf.mat_mul(E[(i, j)], val[:, None]).reshape(-1)
    return acc


def sign(msg: bytes, O, pk, p: Params, rng: np.random.Generator, E=None, max_tries=1000):
    """Signature : vinaigre aléatoire v_i, puis résolution du système linéaire en les parties huile x_i.
    s_i = (v_i + O x_i, x_i). Retourne (S, salt) avec S de forme (k, n)."""
    E = emulsifiers(p) if E is None else E
    P1, P2, _ = pk
    k, o, v, m = p.k, p.o, p.v, p.m
    # L_r = (P1_r + P1_r^T) O + P2_r   (v x o)
    L = np.stack([gf.mat_mul(P1[r] ^ P1[r].T, O) ^ P2[r] for r in range(m)])

    for _ in range(max_tries):
        salt = bytes(rng.integers(0, 256, size=SALT_BYTES, dtype=np.uint8))
        t = hash_to_target(msg, salt, m)
        vs = [gf.rand_matrix(1, v, rng).reshape(-1) for _ in range(k)]

        # V_i (m x o) : ligne r = v_i^T L_r
        V = [np.bitwise_xor.reduce(gf.MUL[vi[None, :, None], L], axis=1) for vi in vs]

        # second membre : y = t + sum_i E_ii P(w_i) + sum_{i<j} E_ij P'(w_i, w_j)   (w_i = (v_i, 0))
        y = t.copy()
        for i in range(k):
            for j in range(i, k):
                val = bil(P1, vs[i], vs[i]) if i == j else bil(P1, vs[i], vs[j]) ^ bil(P1, vs[j], vs[i])
                y ^= gf.mat_mul(E[(i, j)], val[:, None]).reshape(-1)

        # matrice A (m x k*o) : bloc j = sum_{i<=j} E_ij V_i + sum_{l>j} E_jl V_l
        A = np.zeros((m, k * o), dtype=np.uint8)
        for j in range(k):
            blk = np.zeros((m, o), dtype=np.uint8)
            for i in range(j + 1):
                blk ^= gf.mat_mul(E[(i, j)], V[i])
            for l in range(j + 1, k):
                blk ^= gf.mat_mul(E[(j, l)], V[l])
            A[:, j * o:(j + 1) * o] = blk

        x = gf.solve(A, y, rng)
        if x is None:
            continue  # système sans solution : on retire du vinaigre

        S = np.zeros((k, p.n), dtype=np.uint8)
        for i in range(k):
            xi = x[i * o:(i + 1) * o]
            S[i, :v] = vs[i] ^ gf.mat_mul(O, xi).reshape(-1)
            S[i, v:] = xi
        return S, salt
    raise RuntimeError("échec de signature après max_tries essais")


def verify(msg: bytes, sig, pk, p: Params, E=None, Ps=None):
    """Accepte ssi P*(s_1..s_k) = H(H(msg) || salt)."""
    S, salt = sig
    E = emulsifiers(p) if E is None else E
    Ps = full_matrices(pk, p) if Ps is None else Ps
    return bool(np.array_equal(whip(Ps, S, E, p), hash_to_target(msg, salt, p.m)))


def sizes(p: Params):
    """Tailles (en octets) sans compression : 2 éléments de GF(16) par octet. Utile pour bench.py."""
    pk = p.m * (p.v * (p.v + 1) // 2 + p.v * p.o + p.o * (p.o + 1) // 2)
    return {"pk": (pk + 1) // 2, "sk": (p.v * p.o + 1) // 2,
            "sig": (p.k * p.n + 1) // 2 + SALT_BYTES}