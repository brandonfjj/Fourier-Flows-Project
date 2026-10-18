#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
agregar_semillas.py -- Agrega validacion.csv de las corridas base (semillas 0, 1, 2) en un solo CSV.
Solo lectura y calculo (no entrena). Salida: results/agregados/semillas_base.csv

NOTA: n = 3 semillas. La desviacion (ddof=1) y el CV con tres datos son una estimacion muy gruesa;
son descriptivos, no un intervalo de confianza. La semilla 0 se cuenta UNA vez (corrida rep; orig es
identica bit a bit).

Metricas (todas salen de validacion.csv):
  fuera_pct       = fuera_rango_%
  rug_sr          = rugosidad_s/r
  d_logesp        = dist_logesp_dec
  std_sr          = std_s / std_r
  dmedia_sobre_std = |media_s - media_r| / std_r
Filas del CSV (columna "tipo"):
  canal      una fila por (canal, metrica): valores por semilla + media, desv, min, max, cv
  semilla    promedio sobre un grupo de canales, por semilla, y luego media/desv entre semillas
             grupos: indep13 (13 senales independientes), indep12 (sin L4Ia), todos20
  entre_sen  desviacion (ddof=1) entre las senales del grupo, dentro de cada semilla
"""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
CORRIDAS = [("s0", "s0_e2000_lr1e-4_p5_rep"),
            ("s1", "s1_e2000_lr1e-4_p5_base"),
            ("s2", "s2_e2000_lr1e-4_p5_base")]
SALIDA = ROOT / "results" / "agregados" / "semillas_base.csv"

INDEP13 = ["BUS10Va", "BUS10Vb", "BUS10Vc", "BUS14Va", "BUS14Vb", "BUS14Vc",
           "L2Va_FLT", "L2Vb_FLT", "L2Vc_FLT", "L4Va_FLT", "L4Vb_FLT", "L4Vc_FLT", "L4Ia_FLT"]
GRUPOS = [("indep13", INDEP13),
          ("indep12", [c for c in INDEP13 if c != "L4Ia_FLT"])]
METRICAS = ["fuera_pct", "rug_sr", "d_logesp", "std_sr", "dmedia_sobre_std"]


def leer(ruta):
    out = {}
    with open(str(ruta), newline="") as f:
        for r in csv.DictReader(f):
            std_r = float(r["std_r"])
            out[r["canal"]] = {
                "fuera_pct": float(r["fuera_rango_%"]),
                "rug_sr": float(r["rugosidad_s/r"]),
                "d_logesp": float(r["dist_logesp_dec"]),
                "std_sr": float(r["std_s"]) / std_r,
                "dmedia_sobre_std": abs(float(r["media_s"]) - float(r["media_r"])) / std_r,
            }
    return out


def estad(v):
    v = np.asarray(v, dtype=float)
    m, d = v.mean(), v.std(ddof=1)
    cv = d / abs(m) if m != 0 else float("nan")
    return [m, d, v.min(), v.max(), cv]


def main():
    val = [leer(RUNS / d / "validacion.csv") for _, d in CORRIDAS]
    canales = list(val[0].keys())
    filas = []
    for c in canales:
        for m in METRICAS:
            v = [x[c][m] for x in val]
            filas.append(["canal", c, m] + v + estad(v))
    grupos = GRUPOS + [("todos20", canales)]
    for g, miembros in grupos:
        for m in METRICAS:
            por_sem = [np.mean([x[c][m] for c in miembros]) for x in val]
            filas.append(["semilla", g, m] + por_sem + estad(por_sem))
            sd_ent = [np.std([x[c][m] for c in miembros], ddof=1) for x in val]
            filas.append(["entre_sen", g, m] + sd_ent + estad(sd_ent))

    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    with open(str(SALIDA), "w", newline="") as f:
        f.write("# n = 3 semillas (s0 = corrida rep; orig es identica y no se cuenta). "
                "desv con ddof=1; CV = desv/|media|. Descriptivo, no inferencial.\n")
        w = csv.writer(f)
        w.writerow(["tipo", "nombre", "metrica", "s0", "s1", "s2", "media", "desv", "min", "max", "cv"])
        w.writerows(filas)
    print("Guardado:", SALIDA.relative_to(ROOT))

    print("\nPromedio por semilla (media sobre el grupo) y media +- desv entre semillas:")
    for g, _ in grupos:
        print("[%s]" % g)
        for r in filas:
            if r[0] == "semilla" and r[1] == g:
                print("  %-17s s0 %9.3f  s1 %9.3f  s2 %9.3f | %9.3f +- %.3f" % (
                    r[2], r[3], r[4], r[5], r[6], r[7]))


if __name__ == "__main__":
    main()
