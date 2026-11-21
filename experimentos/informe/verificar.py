#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
verificar.py -- Paso 11 del informe: verificacion cruzada (solo lectura; no entrena nada).

A) Recalcula de forma independiente 5 numeros de numeros_clave.md con codigo propio (pandas para el CSV, ajuste de
   senoide con lstsq, ventanas y W1 escritos aqui; sin graficas_comparacion, metricas_semillas ni analisis_grupo):
   1. desv. del desfase Vb-Va de (b) en BUS10;  2. % fuera de la candidata en BUS14;  3. rugosidad s/r de (a) en L2V;
   4. discriminativa h10 de (b) en L4V (agregado recalculado desde el CSV por semilla: la red NO se reentrena);
   5. W1 del TimeGAN en BUS10Va (base de un valor por ventana).
   Compara con lo publicado en numeros_clave.md y en las tablas .md.
B) Revision estructural de cada results/informe/tablas/*.tex (no hay pdflatex en esta maquina): llaves y $ balanceados,
   caracteres especiales escapados, mismo numero de columnas en cada fila de cada tabular, solo caracteres no ASCII
   que inputenc utf8 conoce. Escribe tablas/_prueba_tablas.tex (documento minimo que incluye todas) para compilarlo.
Salida: results/informe/verificacion.md
"""
import csv
import re
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INF = ROOT / "results" / "informe"
RUNS = ROOT / "results" / "runs"
# CSV del TimeGAN: variable de entorno TIMEGAN_CSV o, si no existe, data/synthetic_pmu_data.csv (relativo a la raiz del
# repo; data/ y *.csv estan en .gitignore). Ver experimentos/LEEME_timegan.md.
CSV_TG = Path(os.environ.get("TIMEGAN_CSV", str(ROOT / "data" / "synthetic_pmu_data.csv")))
L = []


def p(s=""):
    print(s)
    L.append(s)


def real_df():
    df = pd.read_csv(str(ROOT / "data" / "PMU_AlexyDonald2.csv"))
    df.columns = df.columns.str.strip()
    return df


def sint(ruta, canales):
    z = np.load(str(ruta))
    nombres = [str(c) for c in z["canales"]]
    return z["sintetico"][:, :, [nombres.index(c) for c in canales]].astype(np.float64)


def fase(w):
    t = np.arange(48) * 5e-5
    A = np.column_stack([np.cos(2 * np.pi * 49.9 * t), np.sin(2 * np.pi * 49.9 * t)])
    coef = np.linalg.lstsq(A, w.T, rcond=None)[0]          # (2, N)
    return np.degrees(np.arctan2(-coef[1], coef[0]))


def envolver(x, ref):
    return (x - ref + 180.0) % 360.0 - 180.0 + ref


def publicado(patron):
    txt = (INF / "numeros_clave.md").read_text()
    for linea in txt.splitlines():
        if patron in linea:
            return linea.split("|")[3].strip()
    return "?"


def comparar(nombre, valor, sd, pub):
    m = re.match(r"([-\d.e]+)(?: ± ([-\d.e]+))?", pub)
    ok = False
    if m:
        pv = float(m.group(1))
        ok = abs(pv - valor) <= 0.006 * max(abs(pv), 1e-12) + 1e-9
    p("| %s | %s | %s | %s |" % (nombre, ("%.4g ± %.3g" % (valor, sd)) if sd is not None else "%.4g" % valor, pub,
                                 "coincide" if ok else "NO COINCIDE"))
    return ok


def parte_a():
    df = real_df()
    p("## A. Recalculo independiente de 5 números [medido]")
    p("")
    p("| número | recalculado | publicado (numeros_clave.md) | resultado |")
    p("|---|---|---|---|")
    oks = []
    # 1. desfase (b) BUS10
    fases = ["BUS10Va", "BUS10Vb", "BUS10Vc"]
    x = df[fases].values
    idx = np.arange(48)[None, :] + np.arange(len(x) - 47)[:, None]
    wr = x[idx]
    dr = fase(wr[:, :, 1]) - fase(wr[:, :, 0])
    ref = np.degrees(np.angle(np.mean(np.exp(1j * np.radians(dr)))))
    v = []
    for s in (0, 1, 2):
        w = sint(RUNS / ("acoplefft_BUS10_s%d" % s) / "pmu_sintetico.npz", fases)
        v.append(envolver(fase(w[:, :, 1]) - fase(w[:, :, 0]), ref).std())
    oks.append(comparar("desv. Vb−Va, (b), BUS10 (°)", np.mean(v), np.std(v, ddof=1),
                        publicado("Desv. del desfase Vb−Va en BUS10, (b)")))
    # 2. % fuera candidata BUS14
    fases = ["BUS14Va", "BUS14Vb", "BUS14Vc"]
    mn, mx = df[fases].min().values, df[fases].max().values
    v = []
    for s in (0, 1, 2):
        w = (sint(RUNS / ("candidata_s%d" % s) / "pmu_sintetico.npz", fases) - mn) / (mx - mn)
        v.append(np.mean([100.0 * ((w[:, :, j] < 0) | (w[:, :, j] > 1)).mean() for j in range(3)]))
    oks.append(comparar("% fuera, candidata, BUS14", np.mean(v), np.std(v, ddof=1),
                        publicado("% fuera de [0,1] en BUS14, candidata")))
    # 3. rugosidad (a) L2V
    fases = ["L2Va_FLT", "L2Vb_FLT", "L2Vc_FLT"]
    x = df[fases].values
    mn, mx = x.min(axis=0), x.max(axis=0)
    wr = ((x - mn) / (mx - mn))[np.arange(48)[None, :] + np.arange(len(x) - 47)[:, None]]
    rug = lambda w: np.abs(w[:, 2:, :] - 2 * w[:, 1:-1, :] + w[:, :-2, :]).mean(axis=(0, 1))
    rr = rug(wr)
    v = []
    for s in (0, 1, 2):
        w = (sint(RUNS / ("acople_L2V_s%d" % s) / "pmu_sintetico.npz", fases) - mn) / (mx - mn)
        v.append(np.mean(rug(w) / rr))
    oks.append(comparar("rugosidad s/r, (a), L2V", np.mean(v), np.std(v, ddof=1),
                        publicado("Rugosidad s/r en L2V, (a)")))
    # 4. discriminativa h10 (b) L4V
    d = pd.read_csv(str(ROOT / "results" / "acople" / "grupos" / "L4V" / "disc_l4v_h10.csv"))
    sel = d[(d.fuente == "ff_fft") & (d.recorte == "no")].sort_values("semilla")
    v = sel.score.values
    p_ = publicado("Discriminativa h10 en L4V, (b)")
    oks.append(comparar("discriminativa h10, (b), L4V (desde el CSV por semilla; sin reentrenar)", v.mean(),
                        v.std(ddof=1), p_))
    # 5. W1 TimeGAN BUS10Va
    if not CSV_TG.exists():
        sys.exit("no existe %s: definir TIMEGAN_CSV (ver experimentos/LEEME_timegan.md)" % CSV_TG)
    tg = pd.read_csv(str(CSV_TG))
    tg.columns = tg.columns.str.strip()
    a = df["BUS10Va"].values[:20000]
    mn, mx = df["BUS10Va"].min(), df["BUS10Va"].max()
    b = tg["BUS10Va"].values
    assert len(a) == len(b) == 20000
    w1 = np.mean(np.abs(np.sort((a - mn) / (mx - mn)) - np.sort((b - mn) / (mx - mn))))
    oks.append(comparar("W1 TimeGAN, BUS10Va", w1, None, publicado("W1 del TimeGAN en BUS10Va")))
    # coherencia con las tablas
    p("")
    tens = (INF / "tablas" / "T_tensiones.md").read_text()
    chk = [("12.73 ± 2.10", "T_tensiones (desv. Vb−Va BUS10, (b))"), ("20.87 ± 0.464", "T_tensiones (% fuera BUS14, cand.)"),
           ("202.2 ± 8.31", "T_tensiones (rugosidad L2V, (a))"), ("0.304 ± 0.035", "T_tensiones (disc. h10 L4V, (b))")]
    for val, donde in chk:
        p("- %s: %s en la tabla: %s" % (donde, val, "sí" if val in tens else "NO"))
    tg_tab = (ROOT / "results" / "acople" / "tabla_timegan_parcial.md").read_text()
    p("- tabla_timegan_parcial.md (W1 BUS10Va TimeGAN = 0.030): %s" %
      ("sí" if "| BUS10Va | W1 | 8.21e-03 | 0.030 |" in tg_tab else "NO"))
    return all(oks)


PERMITIDOS = set("áéíóúÁÉÍÓÚñÑüÜªº¿¡—")


def revisar_tex(ruta):
    errores = []
    txt = ruta.read_text(encoding="utf-8")
    sin_esc = re.sub(r"\\[{}%&_#$]", "", txt)
    if sin_esc.count("{") != sin_esc.count("}"):
        errores.append("llaves desbalanceadas")
    for i, linea in enumerate(txt.splitlines(), 1):
        if linea.startswith("%"):
            continue
        l2 = re.sub(r"\\[{}%&_#$]", "", linea)
        l2 = re.sub(r"\\label\{[^}]*\}", "", l2)        # en \label{...} el _ es valido
        if l2.count("$") % 2:
            errores.append("línea %d: $ impar" % i)
        if re.search(r"[%_#]", l2):
            errores.append("línea %d: %% _ o # sin escapar" % i)
        fuera_math = re.sub(r"\$[^$]*\$", "", l2)
        if "^" in fuera_math:
            errores.append("línea %d: ^ fuera de modo matemático" % i)
        for ch in linea:
            if ord(ch) > 127 and ch not in PERMITIDOS:
                errores.append("línea %d: carácter %r" % (i, ch))
    for m in re.finditer(r"\\begin\{tabular\}\{((?:[^{}]|\{[^{}]*\})*)\}(.*?)\\end\{tabular\}", txt, re.S):
        spec = re.sub(r"\{[^}]*\}", "", m.group(1))
        ncol = len(re.findall(r"[lrcp]", spec))
        for fila in m.group(2).split("\\\\"):
            fila = re.sub(r"\\(toprule|midrule|bottomrule)", "", fila).strip()
            if not fila:
                continue
            n = len(re.findall(r"(?<!\\)&", fila)) + 1
            if n != ncol:
                errores.append("fila con %d columnas (esperadas %d): %s" % (n, ncol, fila[:60]))
    return errores


def parte_b():
    p("")
    p("## B. Revisión de las tablas .tex")
    p("")
    p("pdflatex NO está instalado en esta máquina (tampoco latex, xelatex, lualatex, tectonic ni kpsewhich); no se "
      "instaló nada. En su lugar, revisión estructural automática [medido]:")
    p("")
    tex = sorted((INF / "tablas").glob("T_*.tex")) + sorted((INF / "tablas").glob("ruido_*.tex"))
    todo_ok = True
    for t in tex:
        e = revisar_tex(t)
        todo_ok &= not e
        p("- `%s`: %s" % (t.name, "sin errores" if not e else "; ".join(e[:5])))
    doc = ["\\documentclass{article}", "\\usepackage[utf8]{inputenc}", "\\usepackage[T1]{fontenc}",
           "\\usepackage[spanish]{babel}", "\\usepackage{booktabs}", "\\usepackage{array}",
           "\\usepackage[margin=2cm]{geometry}", "\\begin{document}"]
    doc += ["\\input{%s}\n\\clearpage" % t.stem for t in tex]
    doc += ["\\end{document}"]
    (INF / "tablas" / "_prueba_tablas.tex").write_text("\n".join(doc) + "\n", encoding="utf-8")
    p("")
    p("Documento mínimo para compilar: `results/informe/tablas/_prueba_tablas.tex` "
      "(`cd results/informe/tablas && pdflatex _prueba_tablas.tex`; paquetes: inputenc, fontenc, babel, booktabs, "
      "array, geometry). VERIFICAR al compilar: con babel en español, `<` y `>` dentro de $...$ no dan problema.")
    return todo_ok


def main():
    p("# Verificación cruzada (paso 11)")
    p("")
    p("Generado por `experimentos/informe/verificar.py`. Tolerancia: diferencia relativa ≤ 0.6 % frente al número "
      "publicado (que está redondeado a 3-4 cifras).")
    p("")
    a = parte_a()
    b = parte_b()
    p("")
    p("Resultado: números %s; tablas .tex %s." % ("todos coinciden" if a else "HAY DIFERENCIAS",
                                                 "sin errores estructurales" if b else "CON ERRORES"))
    (INF / "verificacion.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
