# MAYO simplifié (Python)
Implémentation pédagogique de la signature MAYO (MAYO1, MAYO2) : GF(16), keygen, whip, sign, verify.

    pip install -r requirements.txt
    pytest                       # 18 tests
    python demo.py --pause       # démo pas à pas
    python bench.py --repeat 10  # écrit results.csv

Limites : clés stockées sous forme développée (pas de compression par graine), aléa non cryptographique.
