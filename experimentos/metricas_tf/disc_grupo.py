# -*- coding: utf-8 -*-
"""
disc_grupo.py -- Metrica discriminativa de 3 canales para cualquier grupo de tres fases (generaliza disc_bus10.py).

Igual que disc_bus10.py (misma particion por bloques de tiempo de particion.py, mismas semillas, mismos conjuntos),
pero con --grupo BUS10|BUS14|L2V|L4V:
  real         piso: cada lado partido al azar en "real" y "sintetico" (moneda por ventana, semilla 2000 + s)
  barajado     fases barajadas por separado entre ventanas dentro de cada lado (semilla 1000 + s)
  ff_candidata results/runs/candidata_s<semilla> (20 canales; se toman los 3; s1 y s2 tienen 3991 ventanas)
  ff_acop      acoplado (a), DFT de 147:        results/runs/acople_<grupo>_s<semilla>
  ff_fft       acoplado (b), DFT de 49 por fase: results/runs/acoplefft_<grupo>_s<semilla>
  timegan      ventanas del TimeGAN (--timegan archivo.npy, forma (N, 48, 20) en el orden de CANALES); se toman los 3
               canales del grupo. --escala 01 (por defecto): escala [0,1] del TimeGAN (min/max real, (x-min)/(max-min+1e-7),
               es decir, la salida `generated_data` de timegan()); --escala fisica: unidades fisicas (se normaliza aqui).
               Mismo procedimiento que ff_*: subconjuntos aleatorios disjuntos del tamano de cada lado real (semilla
               1000 + s), --recorte no|si. La semilla del discriminador es --semilla (TimeGAN tiene un solo modelo).
Con --grupo BUS10 y sin timegan da las mismas filas que disc_bus10.py (mismo codigo; la discriminativa es determinista
con semilla fija: dos corridas de real/barajado s0 dieron el mismo score con 6 decimales).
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

GRUPOS_FASES = {"BUS10": ["BUS10Va", "BUS10Vb", "BUS10Vc"], "BUS14": ["BUS14Va", "BUS14Vb", "BUS14Vc"],
                "L2V": ["L2Va_FLT", "L2Vb_FLT", "L2Vc_FLT"], "L4V": ["L4Va_FLT", "L4Vb_FLT", "L4Vc_FLT"]}
RUNS = P.ROOT / "results" / "runs"
CAMPOS = ["fuente", "recorte", "metrica", "variante", "semilla", "score", "acc", "fuera_pct", "n_ent", "n_prueba",
          "iteraciones", "segundos"]


def cargar_timegan(ruta, escala, idx, mn, mx):
    """-> ventanas (N, 48, 3) en la escala del TimeGAN ((x-min)/(max-min+1e-7)), sin recortar."""
    z = np.load(str(ruta))
    if z.ndim != 3 or z.shape[1:] != (48, 20):
        sys.exit("--timegan: se esperaba (N, 48, 20), recibido %s" % (z.shape,))
    z = z[:, :, idx].astype(np.float64)
    if escala == "fisica":
        return P.normalizar(z, mn, mx)
    return z


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grupo", required=True, choices=sorted(GRUPOS_FASES))
    ap.add_argument("--salida", required=True)
    ap.add_argument("--fuentes", default="real,barajado,ff_candidata,ff_acop,ff_fft")
    ap.add_argument("--recorte", default="no,si")
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--iter", type=int, default=2000)
    ap.add_argument("--hidden", type=int, default=0, help="0 = regla del TimeGAN (int(dim/2) = 1)")
    ap.add_argument("--timegan", default="", help="ventanas del TimeGAN .npy (N, 48, 20); agrega la fuente 'timegan'")
    ap.add_argument("--escala", default="01", choices=["01", "fisica"])
    ap.add_argument("--dry-run", dest="dry", action="store_true")
    a = ap.parse_args()
    fases = GRUPOS_FASES[a.grupo]
    idx = [P.CANALES.index(c) for c in fases]
    patrones = {"ff_candidata": "candidata_s%d", "ff_acop": "acople_" + a.grupo + "_s%d",
                "ff_fft": "acoplefft_" + a.grupo + "_s%d"}
    fuentes = a.fuentes.split(",")
    if a.timegan and "timegan" not in fuentes:
        fuentes.append("timegan")
    if "timegan" in fuentes and not a.timegan:
        sys.exit("fuente timegan sin --timegan")
    sd = a.semilla

    def ruta(fuente):
        return RUNS / (patrones[fuente] % sd) / "pmu_sintetico.npz"

    plan = [(f, r) for f in fuentes for r in (a.recorte.split(",") if f.startswith("ff_") or f == "timegan" else ["no"])]
    hechos = hechas(a.salida)
    pend = [(f, r) for f, r in plan if (f, r, "disc", "-", str(sd)) not in hechos]
    print("grupo %s %s | planeadas %d, pendientes %d: %s" % (a.grupo, fases, len(plan), len(pend), pend))
    faltan = [f for f, _ in pend if f in patrones and not ruta(f).exists()]
    if faltan:
        print("AVISO: faltan archivos de %s (semilla %d): se omiten" % (sorted(set(faltan)), sd))
        pend = [(f, r) for f, r in pend if f not in faltan]
    if a.dry:
        return
    from discriminative_metrics import discriminative_score_metrics

    x = P.cargar_real()
    xn, mn, mx = P.minmax_timegan(x)
    xn, mn, mx = xn[:, idx], mn[idx], mx[idx]
    se, sp = P.inicios_ventanas()
    real_tr, real_te = P.ventanas(xn, se).astype(np.float32), P.ventanas(xn, sp).astype(np.float32)
    print("ventanas reales: entrenamiento %d, prueba %d, forma %s" % (len(real_tr), len(real_te), real_tr.shape[1:]))

    def sintetico(fuente, recorte):
        """Igual que disc_bus10.sintetico, con el grupo y la fuente timegan."""
        rng = np.random.RandomState(1000 + sd)
        if fuente == "barajado":
            return real_tr, real_te, barajar_canales(real_tr, rng), barajar_canales(real_te, rng), 0.0
        if fuente == "timegan":
            s = cargar_timegan(a.timegan, a.escala, idx, mn, mx)
        else:
            z = np.load(str(ruta(fuente)))
            nombres = [str(c) for c in z["canales"]]
            j = [nombres.index(c) for c in fases]
            assert np.allclose(z["minimos"][j], mn, rtol=1e-6) and np.allclose(z["maximos"][j], mx, rtol=1e-6), "min/max"
            s = P.normalizar(z["sintetico"][:, :, j], mn, mx)
        fuera = 100.0 * float(((s < 0) | (s > 1)).mean())
        perm = rng.permutation(len(s))
        if len(s) >= len(real_tr) + len(real_te):
            i_a, i_b = perm[:len(real_tr)], perm[len(real_tr):len(real_tr) + len(real_te)]
            rt, rv = real_tr, real_te
        else:
            n_tr = int(round(len(s) * len(real_tr) / float(len(real_tr) + len(real_te))))
            i_a, i_b = perm[:n_tr], perm[n_tr:]
            rt = real_tr[np.sort(rng.choice(len(real_tr), len(i_a), replace=False))]
            rv = real_te[np.sort(rng.choice(len(real_te), len(i_b), replace=False))]
        s_tr, s_te = s[i_a], s[i_b]
        if recorte == "si":
            s_tr, s_te = np.clip(s_tr, 0.0, 1.0), np.clip(s_te, 0.0, 1.0)
        return rt, rv, s_tr, s_te, fuera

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
                rt, rv, s_tr, s_te, fuera = sintetico(f, r)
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
