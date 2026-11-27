import numpy as np
import gf16 as gf
import mayo

rng = np.random.default_rng(1)


def setup(p):
    O, pk = mayo.keygen(p, rng)
    return O, pk, mayo.full_matrices(pk, p)


def test_upper_preserves_quadratic_form():
    M = gf.rand_matrix(5, 5, rng)
    U = mayo.upper(M)
    assert np.array_equal(U, np.triu(U))
    for _ in range(20):
        y = gf.rand_matrix(1, 5, rng).reshape(-1)
        assert gf.mat_mul(gf.mat_mul(y, M), y)[0, 0] == gf.mat_mul(gf.mat_mul(y, U), y)[0, 0]


def test_P_vanishes_on_oil_space():
    """La trappe : P(o) = 0 pour tout o dans l'espace d'huile."""
    for p in (mayo.TOY, mayo.MAYO1, mayo.MAYO2):
        O, pk, Ps = setup(p)
        for _ in range(5):
            y = gf.rand_matrix(1, p.o, rng).reshape(-1)
            o_vec = mayo.oil_vector(O, y)
            assert not np.any(mayo.eval_P(Ps, o_vec)), p


def test_P_not_zero_elsewhere():
    p = mayo.TOY
    O, pk, Ps = setup(p)
    x = gf.rand_matrix(1, p.n, rng).reshape(-1)
    assert np.any(mayo.eval_P(Ps, x))


def test_polar_form_is_bilinear():
    p = mayo.TOY
    O, pk, Ps = setup(p)
    x, y, z = (gf.rand_matrix(1, p.n, rng).reshape(-1) for _ in range(3))
    lhs = mayo.eval_P_polar(Ps, x, y ^ z)
    rhs = mayo.eval_P_polar(Ps, x, y) ^ mayo.eval_P_polar(Ps, x, z)
    assert np.array_equal(lhs, rhs)


def test_whip_matches_definition_on_simple_case():
    """Avec k = 1, P* = E_00 . P = P (E_00 = identité)."""
    p = mayo.Params(n=10, m=8, o=3, k=1)
    O, pk, Ps = setup(p)
    E = mayo.emulsifiers(p)
    x = gf.rand_matrix(1, p.n, rng)
    assert np.array_equal(mayo.whip(Ps, x, E, p), mayo.eval_P(Ps, x[0]))


def test_sign_verify_roundtrip_toy():
    p = mayo.TOY
    O, pk = mayo.keygen(p, rng)
    for i in range(10):
        msg = f"message {i}".encode()
        sig = mayo.sign(msg, O, pk, p, rng)
        assert mayo.verify(msg, sig, pk, p)


def test_verify_rejects_wrong_message_and_tampering():
    p = mayo.TOY
    O, pk = mayo.keygen(p, rng)
    sig = mayo.sign(b"hello", O, pk, p, rng)
    assert mayo.verify(b"hello", sig, pk, p)
    assert not mayo.verify(b"hellp", sig, pk, p)
    S, salt = sig
    S2 = S.copy()
    S2[0, 0] ^= 1
    assert not mayo.verify(b"hello", (S2, salt), pk, p)
    assert not mayo.verify(b"hello", (S, bytes(16)), pk, p)


def test_emulsifier_order_matches_spec():
    p = mayo.MAYO1
    E = mayo.emulsifiers(p)
    assert np.array_equal(E[(0, p.k - 1)], np.eye(p.m, dtype=np.uint8))
    Z = mayo.companion(mayo.f64(), p.m)
    assert np.array_equal(E[(0, p.k - 2)], Z)


def test_sizes_match_spec_table():
    s = mayo.sizes(mayo.MAYO1)
    assert s["pk_compact"] == 1168 and s["sig"] == 321 and s["sk_compact"] == 24
    s2 = mayo.sizes(mayo.MAYO2)
    assert s2["pk_compact"] == 5488 and s2["sig"] == 180


def test_sign_verify_mayo2():
    p = mayo.MAYO2
    O, pk = mayo.keygen(p, rng)
    sig = mayo.sign(b"MAYO2", O, pk, p, rng)
    assert mayo.verify(b"MAYO2", sig, pk, p)


def test_sign_verify_mayo1():
    p = mayo.MAYO1
    O, pk = mayo.keygen(p, rng)
    sig = mayo.sign(b"MAYO1", O, pk, p, rng)
    assert mayo.verify(b"MAYO1", sig, pk, p)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK", name)