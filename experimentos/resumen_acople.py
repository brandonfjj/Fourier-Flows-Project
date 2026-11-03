#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
resumen_acople.py -- Arma <raiz>/acople/resumen_noche.md a partir de las corridas acople_<grupo>_s<semilla> y de las
tablas de evaluar_acople.py (<raiz>/acople/<grupo>/metricas.csv). Solo lectura. Lo llama lanzar_acople_noche.sh.
Uso: resumen_acople.py RAIZ GRUPO1,GRUPO2,... SEMILLA1,SEMILLA2,...   (RAIZ = results o una carpeta temporal)
"""
import csv
import json
import os
import re
import sys

import numpy as np

raiz, grupos, semillas = sys.argv[1], sys.argv[2].split(","), [int(x) for x in sys.argv[3].split(",")]
MEDIA_DESV = ["desfase_Vb-Va_std_todas_deg", "desfase_Vc-Va_std_todas_deg", "pca_radio_sint_sobre_real"]
POR_FASE = ["rug_sr_", "dlogesp_sin_recta_", "fuera_pct_"]


def leer_estado(d):
    e = {}
    try:
        for l in open(os.path.join(d, "estado.txt")):
            if "=" in l:
                k, v = l.strip().split("=", 1)
                e[k] = v
    except IOError:
        pass
    return e


def contar(ruta, patron):
    try:
        return sum(1 for l in open(ruta) if re.search(patron, l, re.I))
    except IOError:
        return None


L = ["# Resumen de la noche (acople de fases)", "",
     "Generado automaticamente. Todo [medido] salvo lo indicado. Media +- desv con ddof=1 sobre las semillas que terminaron.", "",
     "## Corridas", "",
     "| grupo | semilla | inicio | fin | codigo | intentos | lineas con nan | reintentos (intento>=2) | perdida final |",
     "|---|---|---|---|---|---|---|---|---|"]
for g in grupos:
    for s in semillas:
        d = os.path.join(raiz, "runs", "acople_%s_s%d" % (g, s))
        e = leer_estado(d)
        log = os.path.join(d, "pmu_sintetico_canales", "fit_grupo.log")
        intentos = perdida = "-"
        try:
            j = json.load(open(os.path.join(d, "pmu_sintetico.json")))
            m = list(j["por_canal"].values())[0]
            intentos, perdida = m["intentos"], "%.3f" % m["perdida_final"]
        except Exception:
            pass
        nan = contar(log, r"\bnan\b")
        rei = contar(log, r"intento=([2-9]|\d\d)")
        L.append("| %s | %d | %s | %s | %s | %s | %s | %s | %s |" % (
            g, s, e.get("inicio", "-"), e.get("fin", "-"), e.get("codigo", "no corrio"), intentos,
            "-" if nan is None else nan, "-" if rei is None else rei, perdida))

for g in grupos:
    ruta = os.path.join(raiz, "acople", g, "metricas.csv")
    L += ["", "## %s" % g, ""]
    if not os.path.exists(ruta):
        L.append("Sin metricas.csv (evaluar_acople.py no corrio o fallo; ver noche.log).")
        continue
    val, cols, mets = {}, [], []
    for r in list(csv.reader(open(ruta)))[1:]:
        val[(r[0], r[1])] = float(r[2])
        if r[0] not in cols:
            cols.append(r[0])
        if r[1] not in mets:
            mets.append(r[1])
    L.append("| metrica | " + " | ".join(cols) + " |")
    L.append("|---|" + "---|" * len(cols))
    for m in mets:
        L.append("| %s | " % m + " | ".join("%.4g" % val[(k, m)] if (k, m) in val else "-" for k in cols) + " |")
    L += ["", "Media +- desv entre semillas (ddof=1):", "",
          "| metrica | candidata por canal | acoplado |", "|---|---|---|"]
    sel = list(MEDIA_DESV) + [m for m in mets if any(m.startswith(p) for p in POR_FASE)]
    for m in sel:
        fila = []
        for pre in ("cand_s", "acop_s"):
            v = [val[(k, m)] for k in cols if k.startswith(pre) and (k, m) in val]
            fila.append("%.4g +- %.3g (n=%d)" % (np.mean(v), np.std(v, ddof=1) if len(v) > 1 else float("nan"), len(v))
                        if v else "-")
        L.append("| %s | %s | %s |" % (m, fila[0], fila[1]))
    L += ["", "Nota: cand_s1 y cand_s2 tienen 3991 ventanas; las acopladas 19953."]
os.makedirs(os.path.join(raiz, "acople"), exist_ok=True)
with open(os.path.join(raiz, "acople", "resumen_noche.md"), "w") as f:
    f.write("\n".join(L) + "\n")
print("Escrito", os.path.join(raiz, "acople", "resumen_noche.md"))
