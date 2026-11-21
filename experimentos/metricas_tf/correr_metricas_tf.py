# -*- coding: utf-8 -*-
"""
correr_metricas_tf.py -- Metricas temporales (discriminativa y predictiva del TimeGAN) con particion por bloques.

Fuentes (lo que juega el papel de "sintetico"):
  real         control: piso de ruido. Predictiva: entrena con real_ent, prueba con real_prueba. Discriminativa:
               contra si mismo daria 0.5 exacto por construccion, asi que cada lado se parte al azar (moneda por
               ventana, semilla fija) en "real" y "sintetico" (mitad de ventanas; vecinas solapan, es un piso).
               OJO: partir por trozos de inicios pares/impares NO sirve: separa por fase del ciclo y es aprendible
  barajado     ventanas reales con cada canal barajado por separado entre ventanas (rompe la dependencia entre
               canales, conserva el contenido por canal); se baraja dentro de cada lado, sin cruzar bloques
  ff_base      Fourier Flows, semilla 0 de la linea base (results/runs/s0_e2000_lr1e-4_p5_rep)
  ff_candidata Fourier Flows, candidata semilla 0 (5e-5 constante, 8000 ep.; results/runs/candidata_s0)
  timegan      (solo con --timegan archivo.npy) ventanas del TimeGAN (N, 48, 20) en el orden de CANALES; --escala 01
               (por defecto: generated_data de timegan(), escala (x-min)/(max-min+1e-7)) o fisica. Mismo procedimiento
               que ff_* (subconjuntos aleatorios disjuntos, --recorte no|si). Sin --timegan nada cambia.
Para ff_*: subconjuntos aleatorios disjuntos (entrenamiento y prueba) del mismo tamano que los reales de cada lado;
desnormalizados -> escala TimeGAN con el min/max real; --recorte no|si (recorte a [0,1]; se declara en el CSV).

Discriminativa: entrena con (real_ent vs sint_ent), evalua con (real_prueba vs sint_prueba); score = |acc - 0.5|.
Predictiva: entrena con sint_ent, evalua el MAE sobre real_prueba; objetivo = ultima columna (L4Vc) un paso adelante.
Variantes de entrada de la predictiva: todas (19), sin_L4Ic (18), sin_faseC (12; sin las columnas de fase c y neutros).

Salida: CSV con una fila por corrida; si ya existe, se REANUDA (se omiten las filas hechas) sin sobrescribir.
Entorno: ~/miniconda3/envs/py36_ff/bin/python
"""
import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))  # utils.py / *_metrics.py de esta carpeta (copias adaptadas)
import particion as P  # noqa: E402

RUTAS_FF = {
    "ff_base": P.ROOT / "results" / "runs" / "s0_e2000_lr1e-4_p5_rep" / "pmu_sintetico.npz",
    "ff_candidata": P.ROOT / "results" / "runs" / "candidata_s0" / "pmu_sintetico.npz",
}
FUENTES = ["real", "barajado", "ff_base", "ff_candidata"]
ID = P.CANALES.index
VARIANTES = {  # columnas que se QUITAN de la entrada (la ultima, L4Vc, es el objetivo)
    "todas": [],
    "sin_L4Ic": [ID("L4Ic_FLT")],
    "sin_faseC": [ID(n) for n in ("BUS10Vc", "BUS14Vc", "L2Ic_FLT", "L2Vc_FLT", "L2In_FLT", "L4Ic_FLT", "L4In_FLT")],
}
TIMEGAN = {"ruta": "", "escala": "01"}
CAMPOS = ["fuente", "recorte", "metrica", "variante", "semilla", "score", "acc", "fuera_pct", "n_ent", "n_prueba",
          "iteraciones", "segundos"]


def barajar_canales(w, rng):
    """Permuta, por canal, el orden de las ventanas (cada canal con su propia permutacion)."""
    out = np.empty_like(w)
    for c in range(w.shape[2]):
        out[:, :, c] = w[rng.permutation(len(w)), :, c]
    return out


def conjuntos(fuente, recorte, real_tr, real_te, mn, mx, semilla):
    """(sint_ent, sint_prueba, fuera_pct) en escala TimeGAN."""
    rng = np.random.RandomState(1000 + semilla)
    if fuente == "real":
        return real_tr, real_te, 0.0
    if fuente == "barajado":
        return barajar_canales(real_tr, rng), barajar_canales(real_te, rng), 0.0
    if fuente == "timegan":
        s = np.load(str(TIMEGAN["ruta"])).astype(np.float64)
        assert s.ndim == 3 and s.shape[1:] == (48, 20), "--timegan: se esperaba (N, 48, 20), recibido %s" % (s.shape,)
        if TIMEGAN["escala"] == "fisica":
            s = P.normalizar(s, mn, mx)
    else:
        z = np.load(str(RUTAS_FF[fuente]))
        assert np.allclose(z["minimos"], mn, rtol=1e-6) and np.allclose(z["maximos"], mx, rtol=1e-6), "min/max distintos"
        s = P.normalizar(z["sintetico"], mn, mx)
    fuera = 100.0 * float(((s < 0) | (s > 1)).mean())
    p = rng.permutation(len(s))
    a, b = p[:len(real_tr)], p[len(real_tr):len(real_tr) + len(real_te)]
    assert len(b) == len(real_te)
    s_tr, s_te = s[a], s[b]
    if recorte == "si":
        s_tr, s_te = np.clip(s_tr, 0.0, 1.0), np.clip(s_te, 0.0, 1.0)
    return s_tr, s_te, fuera


def hechas(ruta):
    if not os.path.exists(ruta):
        return set()
    with open(ruta) as f:
        return set((r["fuente"], r["recorte"], r["metrica"], r["variante"], r["semilla"]) for r in csv.DictReader(f))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--salida", required=True, help="CSV de resultados (se reanuda si existe)")
    a.add_argument("--fuentes", default=",".join(FUENTES))
    a.add_argument("--metricas", default="disc,pred")
    a.add_argument("--variantes", default="todas,sin_L4Ic,sin_faseC", help="variantes de entrada de la predictiva")
    a.add_argument("--recorte", default="no,si", help="solo afecta a ff_*")
    a.add_argument("--semillas", default="0", help="semillas de la red posterior y del muestreo")
    a.add_argument("--iter-disc", dest="iter_disc", type=int, default=2000)
    a.add_argument("--iter-pred", dest="iter_pred", type=int, default=5000)
    a.add_argument("--humo", action="store_true", help="real contra real, 50 iteraciones, subconjunto pequeno")
    a.add_argument("--dry-run", dest="dry", action="store_true", help="solo lista las corridas")
    a.add_argument("--maximo-ventanas", dest="maxv", type=int, default=0, help="recorta cada lado (solo pruebas)")
    a.add_argument("--timegan", default="", help="ventanas del TimeGAN .npy (N, 48, 20); agrega la fuente 'timegan'")
    a.add_argument("--escala", default="01", choices=["01", "fisica"])
    a = a.parse_args()
    TIMEGAN.update(ruta=a.timegan, escala=a.escala)

    fuentes = [f for f in a.fuentes.split(",") if f]
    if a.timegan and "timegan" not in fuentes:
        fuentes.append("timegan")
    if "timegan" in fuentes and not a.timegan:
        sys.exit("fuente timegan sin --timegan")
    metricas = [m for m in a.metricas.split(",") if m]
    variantes = [v for v in a.variantes.split(",") if v]
    semillas = [int(s) for s in a.semillas.split(",") if s]
    if a.humo:
        fuentes, a.iter_disc, a.iter_pred, a.maxv = ["real"], 50, 50, 600

    plan = []
    for f in fuentes:
        for r in (a.recorte.split(",") if f.startswith("ff_") or f == "timegan" else ["no"]):
            for sd in semillas:
                if "disc" in metricas:
                    plan.append((f, r, "disc", "-", sd))
                if "pred" in metricas:
                    for v in variantes:
                        plan.append((f, r, "pred", v, sd))
    hechos = hechas(a.salida)
    pend = [p for p in plan if tuple(str(x) for x in p) not in hechos]
    print("corridas planeadas: %d, ya hechas: %d, pendientes: %d" % (len(plan), len(plan) - len(pend), len(pend)))
    for p in pend:
        print("  ", p)
    if a.dry:
        return

    # TensorFlow solo se importa aqui (la prueba en seco no lo necesita)
    from discriminative_metrics import discriminative_score_metrics
    from predictive_metrics import predictive_score_metrics

    x = P.cargar_real()
    xn, mn, mx = P.minmax_timegan(x)
    se, sp = P.inicios_ventanas()
    if a.maxv:
        se, sp = se[::max(1, len(se) // a.maxv)][:a.maxv], sp[::max(1, len(sp) // a.maxv)][:a.maxv]
    real_tr, real_te = P.ventanas(xn, se).astype(np.float32), P.ventanas(xn, sp).astype(np.float32)
    print("ventanas reales: entrenamiento %d, prueba %d, forma %s" % (len(real_tr), len(real_te), real_tr.shape[1:]))

    nuevo = not os.path.exists(a.salida)
    with open(a.salida, "a") as fh:
        w = csv.DictWriter(fh, CAMPOS)
        if nuevo:
            w.writeheader()
        cache = {}
        for (f, r, m, v, sd) in pend:
            clave = (f, r, sd)
            if clave not in cache:
                cache = {clave: conjuntos(f, r, real_tr, real_te, mn, mx, sd)}
                cache[clave] = tuple(c.astype(np.float32) if isinstance(c, np.ndarray) else c for c in cache[clave])
            s_tr, s_te, fuera = cache[clave]
            t0 = time.time()
            if m == "disc":
                if f == "real":  # piso de ruido sin duplicados exactos
                    mon = np.random.RandomState(2000 + sd)
                    ptr, pte = mon.rand(len(real_tr)) < 0.5, mon.rand(len(real_te)) < 0.5
                    rt, rv = real_tr[ptr], real_te[pte]
                    s_tr, s_te = real_tr[~ptr], real_te[~pte]
                else:
                    rt, rv = real_tr, real_te
                score, acc = discriminative_score_metrics(rt, s_tr, split=(rt, s_tr, rv, s_te),
                                                          iterations=a.iter_disc, seed=sd, return_acc=True)
                its = a.iter_disc
            else:
                score, acc = predictive_score_metrics(real_te, s_tr, drop_inputs=VARIANTES[v],
                                                      iterations=a.iter_pred, seed=sd), float("nan")
                its = a.iter_pred
            fila = dict(fuente=f, recorte=r, metrica=m, variante=v, semilla=sd, score="%.6f" % score,
                        acc="%.4f" % acc, fuera_pct="%.2f" % fuera, n_ent=len(s_tr), n_prueba=len(s_te),
                        iteraciones=its, segundos="%.1f" % (time.time() - t0))
            w.writerow(fila)
            fh.flush()
            print("  ".join("%s=%s" % (k, fila[k]) for k in ("fuente", "recorte", "metrica", "variante", "score", "acc",
                                                              "segundos")))


if __name__ == "__main__":
    main()
