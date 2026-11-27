"""Benchmarks : notre MAYO (Python) vs schémas multivariés de liboqs (via oqs-python).

Usage :
    python bench.py                 # notre implémentation seulement (+ liboqs si oqs est installé)
    python bench.py --repeat 20     # nombre de répétitions (médiane)
Sortie : tableau affiché + results.csv
"""
import argparse
import csv
import statistics
import time

import numpy as np

import mayo

MSG = b"benchmark message"


def median_ms(fn, repeat):
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts)


def bench_ours(name, p, repeat):
    rng = np.random.default_rng(0)
    keygen_ms = median_ms(lambda: mayo.keygen(p, rng), repeat)
    O, pk = mayo.keygen(p, rng)
    E = mayo.emulsifiers(p)
    Ps = mayo.full_matrices(pk, p)
    box = {}
    sign_ms = median_ms(lambda: box.update(sig=mayo.sign(MSG, O, pk, p, rng, E=E)), repeat)
    verify_ms = median_ms(lambda: mayo.verify(MSG, box["sig"], pk, p, E=E, Ps=Ps), repeat)
    assert mayo.verify(MSG, box["sig"], pk, p, E=E, Ps=Ps)
    sz = mayo.sizes(p)
    return {"scheme": name, "impl": "notre code (Python)",
            "pk_bytes": sz["pk_compact"], "sk_bytes": sz["sk_compact"], "sig_bytes": sz["sig"],
            "keygen_ms": keygen_ms, "sign_ms": sign_ms, "verify_ms": verify_ms,
            "note": f"tailles de la spec (clés compactes) ; ce code stocke pk={sz['pk_expanded']} o (expansée)"}


def bench_liboqs(repeat):
    try:
        import oqs
    except ImportError:
        print("oqs-python non installé : mesures liboqs ignorées.")
        return []
    rows = []
    for mech in oqs.get_enabled_sig_mechanisms():
        if not mech.upper().startswith(("MAYO", "OV", "UOV", "SNOVA")):
            continue
        with oqs.Signature(mech) as s:
            d = s.details
            keygen_ms = median_ms(s.generate_keypair, repeat)
            pk = s.generate_keypair()
            sig = s.sign(MSG)
            sign_ms = median_ms(lambda: s.sign(MSG), repeat)
            verify_ms = median_ms(lambda: s.verify(MSG, sig, pk), repeat)
            assert s.verify(MSG, sig, pk)
            rows.append({"scheme": mech, "impl": "liboqs (C)",
                         "pk_bytes": d["length_public_key"], "sk_bytes": d["length_secret_key"],
                         "sig_bytes": d["length_signature"],
                         "keygen_ms": keygen_ms, "sign_ms": sign_ms, "verify_ms": verify_ms, "note": ""})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=10)
    args = ap.parse_args()

    rows = []
    for name, p in (("MAYO1", mayo.MAYO1), ("MAYO2", mayo.MAYO2)):
        print("mesure de", name, "(notre code)...")
        rows.append(bench_ours(name, p, args.repeat))
    rows += bench_liboqs(args.repeat)

    cols = ["scheme", "impl", "pk_bytes", "sk_bytes", "sig_bytes", "keygen_ms", "sign_ms", "verify_ms", "note"]
    with open("results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    print(f"\n{'scheme':<14}{'impl':<22}{'pk':>8}{'sk':>8}{'sig':>8}{'keygen ms':>11}{'sign ms':>10}{'verify ms':>11}")
    for r in rows:
        print(f"{r['scheme']:<14}{r['impl']:<22}{r['pk_bytes']:>8}{r['sk_bytes']:>8}{r['sig_bytes']:>8}"
              f"{r['keygen_ms']:>11.3f}{r['sign_ms']:>10.3f}{r['verify_ms']:>11.3f}")
    print("\nrésultats écrits dans results.csv")


if __name__ == "__main__":
    main()