"""Démo pas à pas de MAYO simplifié (pour la présentation).

Usage :
    python demo.py                       # démo complète, sans pause
    python demo.py --pause               # attend Entrée entre les étapes (pour présenter)
    python demo.py --msg "Bonjour jury"  # message à signer
    python demo.py --skip-mayo1          # saute l'étape avec les paramètres réels
"""
import argparse
import time

import numpy as np

import gf16 as gf
import mayo


def hexs(v):
    """Vecteur de GF(16) -> chaîne hexadécimale (un chiffre par élément)."""
    return "".join(f"{int(x):x}" for x in np.asarray(v).reshape(-1))


class Demo:
    def __init__(self, pause):
        self.pause = pause
        self.n = 0

    def step(self, title):
        self.n += 1
        if self.pause and self.n > 1:
            input("\n[Entrée pour continuer] ")
        print("\n" + "=" * 70)
        print(f"ÉTAPE {self.n} : {title}")
        print("=" * 70)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pause", action="store_true")
    ap.add_argument("--msg", default="Message signé avec MAYO simplifié")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--skip-mayo1", action="store_true")
    args = ap.parse_args()

    d = Demo(args.pause)
    rng = np.random.default_rng(args.seed)
    msg = args.msg.encode()

    # ------------------------------------------------------------------ 1
    d.step("Le corps fini GF(16) et l'algèbre linéaire")
    a, b = 7, 9
    print(f"Addition       : {a} + {b} = {a ^ b}   (c'est un XOR, car caractéristique 2)")
    print(f"Multiplication : {a} * {b} = {int(gf.MUL[a, b])}   (table 16x16, polynôme x^4 + x + 1)")
    print(f"Inverse        : {a}^-1 = {gf.inv(a)}   vérif : {a} * {gf.inv(a)} = {int(gf.MUL[a, gf.inv(a)])}")
    A = gf.rand_matrix(4, 4, rng)
    x0 = gf.rand_matrix(1, 4, rng).reshape(-1)
    bvec = gf.mat_mul(A, x0).reshape(-1)
    x = gf.solve(A, bvec)
    print("\nGauss sur GF(16) : on résout A x = b")
    print("A =\n", A)
    print("b =", bvec, "  solution x =", x)
    print("A x == b ?", bool(np.array_equal(gf.mat_mul(A, x).reshape(-1), bvec)))

    # ------------------------------------------------------------------ 2
    d.step("Génération des clés (petits paramètres pour tout afficher)")
    p = mayo.TOY
    O, pk = mayo.keygen(p, rng)
    Ps = mayo.full_matrices(pk, p)
    print(f"Paramètres : n={p.n} variables, m={p.m} équations, o={p.o} (huile), "
          f"v={p.v} (vinaigre), k={p.k} itérations")
    print("\nClé SECRÈTE : la matrice O (v x o) qui définit l'espace d'huile")
    print(O)
    print(f"\nClé PUBLIQUE : {p.m} formes quadratiques P_i (matrices {p.n}x{p.n}), "
          f"formes P1 {pk[0].shape}, P2 {pk[1].shape}, P3 {pk[2].shape}")

    # ------------------------------------------------------------------ 3
    d.step("La trappe : P s'annule sur l'espace d'huile")
    y = gf.rand_matrix(1, p.o, rng).reshape(-1)
    o_vec = mayo.oil_vector(O, y)
    x_rand = gf.rand_matrix(1, p.n, rng).reshape(-1)
    print("Vecteur d'huile  o = (O y, y) =", o_vec)
    print("P(o)             =", mayo.eval_P(Ps, o_vec), " <- que des zéros : seul le signataire connaît O")
    print("\nVecteur aléatoire x =", x_rand)
    print("P(x)                =", mayo.eval_P(Ps, x_rand), " <- non nul en général")

    # ------------------------------------------------------------------ 4
    d.step("Signature : fixer le vinaigre au hasard, résoudre un système linéaire")
    t0 = time.perf_counter()
    S, salt = mayo.sign(msg, O, pk, p, rng)
    dt = (time.perf_counter() - t0) * 1000
    t = mayo.hash_to_target(msg, salt, p.m)
    E = mayo.emulsifiers(p)
    print(f"Message           : {args.msg!r}")
    print(f"Sel (aléatoire)   : {salt.hex()}")
    print(f"Cible t = H(H(M)||sel) : {hexs(t)}   ({p.m} éléments de GF(16))")
    print(f"Signature         : {p.k} vecteurs s_i de {p.n} éléments (+ le sel), calculée en {dt:.1f} ms")
    for i in range(p.k):
        print(f"   s_{i + 1} = {hexs(S[i])}")
    print(f"\nP*(s_1..s_k)      : {hexs(mayo.whip(Ps, S, E, p))}")
    print(f"Cible t           : {hexs(t)}   -> égaux, c'est la définition d'une signature valide")

    # ------------------------------------------------------------------ 5
    d.step("Vérification (avec la clé publique seulement)")
    print("Signature originale             :", mayo.verify(msg, (S, salt), pk, p))
    print("Message modifié d'un caractère  :", mayo.verify(msg + b".", (S, salt), pk, p))
    S2 = S.copy()
    S2[0, 0] ^= 1
    print("Un élément de la signature changé :", mayo.verify(msg, (S2, salt), pk, p))
    print("Mauvais sel                     :", mayo.verify(msg, (S, bytes(len(salt))), pk, p))

    # ------------------------------------------------------------------ 6
    if not args.skip_mayo1:
        d.step("Paramètres réels de la spec : MAYO1 (n=66, m=64, o=8, k=9)")
        p1 = mayo.MAYO1
        t0 = time.perf_counter()
        O1, pk1 = mayo.keygen(p1, rng)
        t_kg = (time.perf_counter() - t0) * 1000
        E1 = mayo.emulsifiers(p1)
        Ps1 = mayo.full_matrices(pk1, p1)
        t0 = time.perf_counter()
        sig1 = mayo.sign(msg, O1, pk1, p1, rng, E=E1)
        t_sg = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        ok = mayo.verify(msg, sig1, pk1, p1, E=E1, Ps=Ps1)
        t_vf = (time.perf_counter() - t0) * 1000
        sz = mayo.sizes(p1)
        print(f"keygen {t_kg:.1f} ms | sign {t_sg:.1f} ms | verify {t_vf:.1f} ms | valide : {ok}")
        print(f"Tailles (spec) : pk {sz['pk_compact']} o, sk {sz['sk_compact']} o, signature {sz['sig']} o")
        print("-> identiques au tableau 2.1 de la spec MAYO (1168 / 24 / 321 octets)")

    print("\nFin de la démo.")


if __name__ == "__main__":
    main()