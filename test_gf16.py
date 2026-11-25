import numpy as np
import gf16 as gf

rng = np.random.default_rng(0)


def test_field_axioms():
    for a in range(16):
        assert gf.MUL[a, 0] == 0 and gf.MUL[a, 1] == a
        for b in range(16):
            assert gf.MUL[a, b] == gf.MUL[b, a]
            for c in range(16):
                assert gf.MUL[a, gf.MUL[b, c]] == gf.MUL[gf.MUL[a, b], c]
                # distributivité
                assert gf.MUL[a, b ^ c] == gf.MUL[a, b] ^ gf.MUL[a, c]


def test_inverse():
    for a in range(1, 16):
        assert gf.MUL[a, gf.inv(a)] == 1


def test_matmul_associative_and_identity():
    A, B, C = (gf.rand_matrix(5, 5, rng) for _ in range(3))
    I = np.eye(5, dtype=np.uint8)
    assert np.array_equal(gf.mat_mul(A, I), A)
    assert np.array_equal(gf.mat_mul(gf.mat_mul(A, B), C), gf.mat_mul(A, gf.mat_mul(B, C)))


def test_solve_square():
    ok = 0
    for _ in range(50):
        A = gf.rand_matrix(8, 8, rng)
        x0 = gf.rand_matrix(8, 1, rng).reshape(-1)
        b = gf.mat_mul(A, x0).reshape(-1)
        x = gf.solve(A, b)
        assert x is not None  # b est dans l'image de A
        assert np.array_equal(gf.mat_mul(A, x).reshape(-1), b)
        ok += 1
    assert ok == 50


def test_solve_underdetermined_random_free_vars():
    A = gf.rand_matrix(6, 10, rng)
    b = gf.rand_matrix(6, 1, rng).reshape(-1)
    x = gf.solve(A, b, rng)
    if x is not None:
        assert np.array_equal(gf.mat_mul(A, x).reshape(-1), b)


def test_solve_inconsistent():
    A = np.zeros((3, 3), dtype=np.uint8)
    A[0, 0] = 1
    b = np.array([0, 1, 0], dtype=np.uint8)
    assert gf.solve(A, b) is None


def test_rank():
    assert gf.rank(np.eye(6, dtype=np.uint8)) == 6
    assert gf.rank(np.zeros((4, 4), dtype=np.uint8)) == 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK", name)