#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
analisis_candidata_semillas.py -- Candidata (5e-5 constante, 8000 epocas, paso 5) con las semillas 0, 1 y 2 frente a la
linea base (semillas 0, 1, 2). Solo lectura y calculo (no entrena).

Cada conjunto usa TODAS sus ventanas: base_s* y candidata_s0 tienen 19 953; candidata_s1 y _s2 tienen 3991 (se lanzaron
sin --n_muestras). Todas las metricas son promedios sobre ventanas (fuera de rango, rugosidad, potencia media por bin,
desviacion) salvo la PCA, que ya submuestrea 3000 ventanas; el numero distinto de ventanas solo cambia el ruido de
muestreo, y aqui no se corrige. Funciones reutilizadas de analisis_candidata.py / metricas_semillas.py.
Salidas en results/candidata/semillas/ (carpeta nueva; aborta si ya hay archivos): por_canal.csv, tabla.csv, tabla.md,
reporte.txt.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experimentos"))
import analisis_candidata as ac  # noqa: E402  (se puede importar: ejecuta main solo con __main__)

ms, gc, F = ac.ms, ac.gc, ac.F
CANALES, INDEP13, INDEP12 = ac.CANALES, ac.INDEP13, ac.INDEP12
OUT = ROOT / "results" / "candidata" / "semillas"
CONJ = ([("base_s%d" % i, ROOT / "results" / "runs" / d / "pmu_sintetico.npz") for i, (_, d) in enumerate(ms.CORRIDAS)] +
        [("cand_s%d" % i, ROOT / "results" / "runs" / ("candidata_s%d" % i) / "pmu_sintetico.npz") for i in range(3)])
_rep = []


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    _rep.append(s)


def main():
    if OUT.exists() and any(OUT.iterdir()):
        sys.exit("ya hay archivos en " + str(OUT))
    OUT.mkdir(parents=True, exist_ok=True)
    datos, _ = gc.cargar_real(str(ROOT / "data" / "PMU_AlexyDonald2.csv"))
    mn, mx = datos.min(axis=0), datos.max(axis=0)
    norm_real = gc.normalizar(datos, mn, mx)
    wr = F["ventanas_todas"](norm_real)
    rug_r = F["rug"](wr)
    std_r = wr.std(axis=(0, 1))
    wr_dt = F["quitar_recta"](wr)
    idx = {c: i for i, c in enumerate(CANALES)}
    i12 = [idx[c] for c in INDEP12]
    i13 = [idx[c] for c in INDEP13]

    esc, nvent, filas = {}, {}, []
    p("Conjuntos:")
    for k, ruta in CONJ:
        z = np.load(str(ruta))
        assert [str(c) for c in z["canales"]] == CANALES
        cfg = json.loads(str(z["config"]))
        fis = z["sintetico"]
        nvent[k] = len(fis)
        p("  %-8s %s | ventanas %d | epocas %s lr %s gamma %s semilla %d | no finitos %d" % (
            k, ruta.relative_to(ROOT), len(fis), cfg["epocas"], cfg["lr_inicial"],
            cfg.get("opciones_retos", {}).get("gamma", "0.999 (por defecto)"), int(z["semilla"]),
            int(np.sum(~np.isfinite(fis)))))
        s = gc.normalizar(fis, mn, mx)
        fuera = F["fuera01"](s)
        rug_sr = F["rug"](s) / rug_r
        dcr = F["dist_logesp"](wr, s)
        dsr = F["dist_logesp"](wr_dt, F["quitar_recta"](s))
        desv = s.std(axis=(0, 1)) / std_r
        for c in CANALES:
            j = idx[c]
            filas.append([k, nvent[k], c, fuera[j], rug_sr[j], dcr[j], dsr[j], desv[j]])
        r = ms.pca_radios(norm_real, s)
        e = esc.setdefault
        vals = {"Fuera de rango, 13 independientes (%)": fuera[i13].mean(),
                "Fuera de rango, 12 sin L4Ia (%)": fuera[i12].mean(),
                "Rugosidad s/r, 13": rug_sr[i13].mean(),
                "Rugosidad s/r, 12 sin L4Ia": rug_sr[i12].mean(),
                "Dist. log-espectral cruda, 13 (decadas)": dcr[i13].mean(),
                "Dist. log-espectral sin recta, 13 (decadas)": dsr[i13].mean(),
                "PCA conjunta: radio sint/real": r[1] / r[0],
                "PCA conjunta: radio control barajado/real": r[2] / r[0],
                "L4Ia: fuera de rango (%)": fuera[idx["L4Ia_FLT"]],
                "L4Ia: desv. sint/real": desv[idx["L4Ia_FLT"]],
                "L4In: fuera de rango (%)": fuera[idx["L4In_FLT"]],
                "L4In: desv. sint/real": desv[idx["L4In_FLT"]]}
        for n, v in vals.items():
            e(n, {})[k] = float(v)
        del z, fis, s

    def ms_(v, ks):
        a = np.array([v[k] for k in ks])
        return a.mean(), a.std(ddof=1)

    bs, cs = ["base_s0", "base_s1", "base_s2"], ["cand_s0", "cand_s1", "cand_s2"]
    tabla = []
    for n, v in esc.items():
        (mb, db), (mc, dc) = ms_(v, bs), ms_(v, cs)
        tabla.append([n, mb, db, mc, dc] + [v[k] for k in bs + cs])
    cab = ["metrica", "base_media", "base_desv", "cand_media", "cand_desv"] + bs + cs
    with open(str(OUT / "tabla.csv"), "w", newline="") as f:
        f.write("# Media y desv. (ddof=1) de 3 semillas. Ventanas: %s\n" % nvent)
        w = csv.writer(f)
        w.writerow(cab)
        w.writerows(tabla)
    with open(str(OUT / "por_canal.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["conjunto", "n_ventanas", "canal", "fuera_pct", "rug_sr", "dlogesp_cruda", "dlogesp_sin_recta",
                    "desv_sr"])
        w.writerows(filas)
    md = ["| Métrica | Base (media ± desv, n = 3) | Candidata (media ± desv, n = 3) | Base s0 / s1 / s2 | "
          "Candidata s0 / s1 / s2 |", "|---|---|---|---|---|"]
    for r in tabla:
        md.append("| %s | %.4g ± %.3g | %.4g ± %.3g | %s | %s |" % (
            r[0], r[1], r[2], r[3], r[4], " / ".join("%.4g" % x for x in r[5:8]),
            " / ".join("%.4g" % x for x in r[8:11])))
    (OUT / "tabla.md").write_text("\n".join(md) + "\n")
    p("\nVentanas por semilla: base %s; candidata %s" % ([nvent[k] for k in bs], [nvent[k] for k in cs]))
    p("\nTabla [medido]:")
    for l in md:
        p(l)
    (OUT / "reporte.txt").write_text("\n".join(_rep) + "\n")
    print("\nGuardado en", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
