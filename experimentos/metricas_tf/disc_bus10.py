# -*- coding: utf-8 -*-
"""
disc_bus10.py -- Metrica discriminativa (copia adaptada del TimeGAN) solo con los 3 canales de BUS10 (Va, Vb, Vc).

Misma particion por bloques de tiempo que correr_metricas_tf.py (particion.py, semana 11) y la misma construccion de
conjuntos, pero tomando solo las columnas BUS10Va, BUS10Vb, BUS10Vc (escala TimeGAN con el min/max real):
  real         piso: cada lado partido al azar en "real" y "sintetico" (moneda por ventana, semilla 2000 + s)
  barajado     Vb y Vc (y Va) barajados por separado entre ventanas dentro de cada lado (semilla 1000 + s)
  ff_candidata results/runs/candidata_s<semilla> (20 canales; se toman los 3; s1 y s2 tienen 3991 ventanas)
  ff_acop      acoplado (a), DFT de 147:      results/runs/acople_BUS10_s<semilla>
  ff_fft       acoplado (b), DFT de 49 por fase: results/runs/acoplefft_BUS10_s<semilla>
--semilla fija a la vez el modelo usado y la semilla del discriminador y del muestreo.
ff_*: subconjuntos aleatorios disjuntos del tamano de cada lado real (semilla 1000 + s); --recorte no|si.
GRU con hidden = int(dim/2) = 1 (regla del original con dim = 3) o --hidden N. Score = |acc - 0.5|.
La clave de reanudacion no incluye hidden ni iteraciones: usar un CSV distinto por configuracion.
Salida: CSV (se reanuda si existe; no sobrescribe filas hechas).
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import particion as P  # noqa: E402
from correr_metricas_tf import barajar_canales, hechas  # noqa: E402

FASES = ["BUS10Va", "BUS10Vb", "BUS10Vc"]
IDX = [P.CANALES.index(c) for c in FASES]
RUNS = P.ROOT / "results" / "runs"
PATRONES = {"ff_candidata": "candidata_s%d", "ff_acop": "acople_BUS10_s%d", "ff_fft": "acoplefft_BUS10_s%d"}


def ruta(fuente, semilla):
    """Modelo de la misma semilla que el discriminador (--semilla)."""
    return RUNS / (PATRONES[fuente] % semilla) / "pmu_sintetico.npz"
CAMPOS = ["fuente", "recorte", "metrica", "variante", "semilla", "score", "acc", "fuera_pct", "n_ent", "n_prueba",
          "iteraciones", "segundos"]


def sintetico(fuente, real_tr, real_te, mn, mx, recorte, semilla):
    """-> (real_ent, real_prueba, sint_ent, sint_prueba, fuera_pct). Los reales solo cambian si el modelo tiene menos
    ventanas que los dos lados reales juntos (candidata s1/s2: 3991): entonces sus ventanas se reparten en la misma
    proporcion entrenamiento/prueba y cada lado real se submuestrea al mismo tamano (clases balanceadas)."""
    rng = np.random.RandomState(1000 + semilla)
    if fuente == "barajado":
        return real_tr, real_te, barajar_canales(real_tr, rng), barajar_canales(real_te, rng), 0.0
    z = np.load(str(ruta(fuente, semilla)))
    nombres = [str(c) for c in z["canales"]]
    j = [nombres.index(c) for c in FASES]
    assert np.allclose(z["minimos"][j], mn, rtol=1e-6) and np.allclose(z["maximos"][j], mx, rtol=1e-6), "min/max"
    s = P.normalizar(z["sintetico"][:, :, j], mn, mx)
    fuera = 100.0 * float(((s < 0) | (s > 1)).mean())
    perm = rng.permutation(len(s))
    if len(s) >= len(real_tr) + len(real_te):
        a, b = perm[:len(real_tr)], perm[len(real_tr):len(real_tr) + len(real_te)]
        rt, rv = real_tr, real_te
    else:
        n_tr = int(round(len(s) * len(real_tr) / float(len(real_tr) + len(real_te))))
        a, b = perm[:n_tr], perm[n_tr:]
        rt = real_tr[np.sort(rng.choice(len(real_tr), len(a), replace=False))]
        rv = real_te[np.sort(rng.choice(len(real_te), len(b), replace=False))]
    s_tr, s_te = s[a], s[b]
    if recorte == "si":
        s_tr, s_te = np.clip(s_tr, 0.0, 1.0), np.clip(s_te, 0.0, 1.0)
    return rt, rv, s_tr, s_te, fuera


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--fuentes", default="real,barajado,ff_candidata,ff_acop,ff_fft")
    ap.add_argument("--recorte", default="no,si")
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--iter", type=int, default=2000)
    ap.add_argument("--hidden", type=int, default=0, help="0 = regla del TimeGAN (int(dim/2) = 1)")
    ap.add_argument("--dry-run", dest="dry", action="store_true")
    a = ap.parse_args()
    sd = a.semilla
    plan = [(f, r) for f in a.fuentes.split(",") for r in (a.recorte.split(",") if f.startswith("ff_") else ["no"])]
    hechos = hechas(a.salida)
    pend = [(f, r) for f, r in plan if (f, r, "disc", "-", str(sd)) not in hechos]
    print("planeadas %d, pendientes %d: %s" % (len(plan), len(pend), pend))
    faltan = [f for f, _ in pend if f in PATRONES and not ruta(f, sd).exists()]
    if faltan:
        sys.exit("faltan archivos de %s" % sorted(set(faltan)))
    if a.dry:
        return
    from discriminative_metrics import discriminative_score_metrics

    x = P.cargar_real()
    xn, mn, mx = P.minmax_timegan(x)
    xn, mn, mx = xn[:, IDX], mn[IDX], mx[IDX]
    se, sp = P.inicios_ventanas()
    real_tr, real_te = P.ventanas(xn, se).astype(np.float32), P.ventanas(xn, sp).astype(np.float32)
    print("ventanas reales: entrenamiento %d, prueba %d, forma %s" % (len(real_tr), len(real_te), real_tr.shape[1:]))
    nuevo = not os.path.exists(a.salida)
    with open(a.salida, "a") as fh:
        w = csv.DictWriter(fh, CAMPOS)
        if nuevo:
            w.writeheader()
        for f, r in pend:
            t0 = time.time()
            if f == "real":
                mon = np.random.RandomState(2000 + sd)
                ptr, pte = mon.rand(len(real_tr)) < 0.5, mon.rand(len(real_te)) < 0.5
                rt, rv, s_tr, s_te, fuera = real_tr[ptr], real_te[pte], real_tr[~ptr], real_te[~pte], 0.0
            else:
                rt, rv, s_tr, s_te, fuera = sintetico(f, real_tr, real_te, mn, mx, r, sd)
                s_tr, s_te = s_tr.astype(np.float32), s_te.astype(np.float32)
            score, acc = discriminative_score_metrics(rt, s_tr, split=(rt, s_tr, rv, s_te), iterations=a.iter,
                                                      seed=sd, return_acc=True,
                                                      hidden_dim=a.hidden or None)
            fila = dict(fuente=f, recorte=r, metrica="disc", variante="-", semilla=sd, score="%.6f" % score,
                        acc="%.4f" % acc, fuera_pct="%.2f" % fuera, n_ent=len(s_tr), n_prueba=len(s_te),
                        iteraciones=a.iter, segundos="%.1f" % (time.time() - t0))
            w.writerow(fila)
            fh.flush()
            print("  ".join("%s=%s" % (k, fila[k]) for k in ("fuente", "recorte", "score", "acc", "segundos")))


if __name__ == "__main__":
    main()
