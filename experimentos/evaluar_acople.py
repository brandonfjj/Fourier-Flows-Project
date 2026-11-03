#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
evaluar_acople.py -- Metricas del acople de fases de BUS10 (Va, Vb, Vc) sobre los trozos de 48 YA separados.
Solo lectura y calculo (no entrena).

--grupo a,b,c  (3 canales cualesquiera de CANALES, tratados como fases a, b, c; por defecto BUS10Va,BUS10Vb,BUS10Vc).
  Los nombres de las metricas de desfase se conservan ("Vb-Va" = fase b menos fase a, "Vc-Va" = fase c menos fase a).
  Las candidatas por canal s0, s1, s2 se leen de results/runs/candidata_s*/ (20 canales) tomando esos tres canales.
Por conjunto (ventanas fisicas (N, 48, 3) con las tres fases, buscadas por nombre en `canales` del .npz):
  - Vb-Va y Vc-Va: media y desviacion estandar (grados) en todas las ventanas y, donde hay indice temporal, en la zona sana.
    Fase del fundamental (49.9 Hz) por minimos cuadrados (ms.fase_deg), envuelta alrededor de la media circular real
    (ms.envolver), como metricas_semillas.py. Ademas R = longitud resultante (1: desfase fijo; 0: uniforme).
  - Radio PCA de BUS10 (3 canales) sintetico/real (ms.pca_radios, 3000 ventanas, semilla 0).
  - Matriz de correlacion a desfase cero entre Va, Vb y Vc (todas las muestras de todas las ventanas).
  - Por fase: rugosidad s/r, distancia log-espectral sin recta y % fuera de [0,1] (F de analisis_rep.py via ms.F,
    unidades normalizadas con el min/max REAL de cada canal).
Conjuntos por defecto (fila de referencia): real, barajado (Vb y Vc reales mezclados entre ventanas, semilla 0),
barajado_sana (igual pero solo entre ventanas sanas) y la candidata por canal en s0, s1, s2 (s1 y s2 tienen 3991 ventanas).
Otros conjuntos: --conjunto nombre=ruta.npz (repetible). Con --solo-esos no se calculan los de referencia.
Zona sana (indices de inicio de ventana fuera de 1500-4600 y 10500-13800) solo existe para real y barajado_sana;
los sinteticos no tienen indice temporal: solo "todas".
Las columnas cand_s* y acop_s* (nombres que empiezan asi) llevan ademas media +- desv entre semillas (ddof=1).
Salidas en --salida (por defecto results/acople/referencia/ o results/acople/<grupo>/; aborta si ya hay archivos): metricas.csv y reporte.txt.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experimentos"))
import graficas_comparacion as gc  # noqa: E402
import metricas_semillas as ms  # noqa: E402

F = ms.F
FASES = ["BUS10Va", "BUS10Vb", "BUS10Vc"]   # por defecto; --grupo lo reemplaza (fases a, b, c en ese orden)
CAND = ROOT / "results" / "runs"
_rep = []


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    _rep.append(s)


def extraer_bus10(ruta):
    z = np.load(str(ruta))
    nombres = [str(c) for c in z["canales"]]
    return z["sintetico"][:, :, [nombres.index(c) for c in FASES]]


def desfase_stats(w, ref, mascara=None):
    """w: (N, 48, 3) fisico. -> {nombre: (media, desv, R)} de Vb-Va y Vc-Va envueltos alrededor de ref."""
    out = {}
    f0 = ms.fase_deg(w[:, :, 0])
    for nombre, j in (("Vb-Va", 1), ("Vc-Va", 2)):
        dif = ms.fase_deg(w[:, :, j]) - f0
        dif = ms.envolver(dif, ref[nombre])
        if mascara is not None:
            dif = dif[mascara]
        R = float(np.abs(np.mean(np.exp(1j * np.radians(dif)))))
        out[nombre] = (float(dif.mean()), float(dif.std()), R)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conjunto", action="append", default=[], help="nombre=ruta.npz (repetible)")
    ap.add_argument("--solo-esos", action="store_true", help="no calcular los conjuntos de referencia")
    ap.add_argument("--grupo", default="", help="a,b,c: tres canales de CANALES (por defecto BUS10)")
    ap.add_argument("--salida", default="")
    a = ap.parse_args()
    global FASES
    if a.grupo:
        FASES = [c.strip() for c in a.grupo.split(",")]
        if len(FASES) != 3 or any(c not in gc.CANALES for c in FASES):
            sys.exit("--grupo: tres nombres de CANALES, recibido %s" % FASES)
    if not a.salida:
        a.salida = str(ROOT / "results" / "acople" / ("_".join(FASES) if a.grupo else "referencia"))
    out = Path(a.salida)
    if out.exists() and any(out.iterdir()):
        sys.exit("ya hay archivos en " + str(out))
    out.mkdir(parents=True, exist_ok=True)

    datos20, _ = gc.cargar_real(str(ROOT / "data" / "PMU_AlexyDonald2.csv"))
    datos = datos20[:, [gc.CANALES.index(c) for c in FASES]]   # fases a, b, c
    mn, mx = datos.min(axis=0), datos.max(axis=0)
    norm_real = gc.normalizar(datos, mn, mx)
    wr_n = F["ventanas_todas"](norm_real)                     # (19953, 48, 3) normalizado
    idx48 = np.arange(48)[None, :] + np.arange(len(datos) - 47)[:, None]
    wr_f = datos[idx48]                                       # (19953, 48, 3) fisico
    sana = np.ones(len(wr_f), dtype=bool)
    sana[1500:4600] = False
    sana[10500:13800] = False
    rug_r = F["rug"](wr_n)
    wr_dt = F["quitar_recta"](wr_n)
    f0 = ms.fase_deg(wr_f[:, :, 0])
    ref = {}
    for nombre, j in (("Vb-Va", 1), ("Vc-Va", 2)):
        dr = ms.fase_deg(wr_f[:, :, j]) - f0
        ref[nombre] = float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(dr))))))

    conj = []     # (nombre, fisico (N,48,3), mascara_sana o None)
    if not a.solo_esos:
        rs = np.random.RandomState(0)
        bar = wr_f.copy()
        bar[:, :, 1] = bar[rs.permutation(len(bar)), :, 1]
        bar[:, :, 2] = bar[rs.permutation(len(bar)), :, 2]
        bar_s = wr_f.copy()
        isana = np.where(sana)[0]
        bar_s[isana, :, 1] = wr_f[rs.permutation(isana), :, 1]
        bar_s[isana, :, 2] = wr_f[rs.permutation(isana), :, 2]
        conj += [("real", wr_f, sana), ("barajado", bar, None), ("barajado_sana", bar_s, sana)]
        for s in (0, 1, 2):
            conj.append(("cand_s%d" % s, extraer_bus10(CAND / ("candidata_s%d" % s) / "pmu_sintetico.npz"), None))
    for kv in a.conjunto:
        nombre, ruta = kv.split("=", 1)
        conj.append((nombre, extraer_bus10(Path(ruta)), None))

    filas = []     # (conjunto, metrica, valor)

    def add(k, m, v):
        filas.append([k, m, float(v)])

    p("Conjuntos (%s; fisico; 48 muestras):" % ", ".join(FASES))
    for k, w, msk in conj:
        p("  %-14s ventanas %d | no finitos %d" % (k, len(w), int(np.sum(~np.isfinite(w)))))
        add(k, "n_ventanas", len(w))
        # desfases
        for nombre, (m, sd, R) in desfase_stats(w, ref).items():
            add(k, "desfase_%s_media_todas_deg" % nombre, m)
            add(k, "desfase_%s_std_todas_deg" % nombre, sd)
            add(k, "desfase_%s_R_todas" % nombre, R)
        if msk is not None:
            for nombre, (m, sd, R) in desfase_stats(w, ref, msk).items():
                add(k, "desfase_%s_media_sana_deg" % nombre, m)
                add(k, "desfase_%s_std_sana_deg" % nombre, sd)
                add(k, "desfase_%s_R_sana" % nombre, R)
        # control cruzado con la funcion existente (desviacion sintetica de ms.desfases == la calculada aqui)
        for nombre, j in (("Vb-Va", 1), ("Vc-Va", 2)):
            chk = ms.desfases(wr_f, w, j, sana)[2]
            mine = desfase_stats(w, ref)[nombre][1]
            assert abs(chk - mine) < 1e-9, (k, nombre, chk, mine)
        # PCA (3 canales)
        s_n = gc.normalizar(w, mn, mx)
        r = ms.pca_radios(norm_real, s_n)
        add(k, "pca_radio_sint_sobre_real", r[1] / r[0])
        add(k, "pca_control_barajado_sobre_real", r[2] / r[0])
        # correlacion a desfase cero
        cm = np.corrcoef(w.reshape(-1, 3).T)
        add(k, "corr_Va_Vb", cm[0, 1])
        add(k, "corr_Va_Vc", cm[0, 2])
        add(k, "corr_Vb_Vc", cm[1, 2])
        # por fase
        rug_s = F["rug"](s_n)
        dsr = F["dist_logesp"](wr_dt, F["quitar_recta"](s_n))
        fuera = F["fuera01"](s_n)
        for j, c in enumerate(FASES):
            add(k, "rug_sr_%s" % c, rug_s[j] / rug_r[j])
            add(k, "dlogesp_sin_recta_%s" % c, dsr[j])
            add(k, "fuera_pct_%s" % c, fuera[j])

    with open(str(out / "metricas.csv"), "w", newline="") as f:
        w_ = csv.writer(f)
        w_.writerow(["conjunto", "metrica", "valor"])
        w_.writerows(filas)

    nombres = [k for k, _, _ in conj]
    mets = []
    for _, m, _ in filas:
        if m not in mets:
            mets.append(m)
    val = {(k, m): v for k, m, v in filas}
    familias = [(pre, [k for k in nombres if k.startswith(pre)]) for pre in ("cand_s", "acop_s")]
    familias = [(pre, ks) for pre, ks in familias if len(ks) >= 2]
    p("\nMetricas [medido]  (columnas de media +- desv: ddof=1 sobre %s)" % [ks for _, ks in familias])
    p("%-36s" % "metrica" + "".join("%15s" % k[:14] for k in nombres) + "".join("%22s" % (pre + "* media+-desv")
                                                                              for pre, _ in familias))
    for m in mets:
        linea = "%-36s" % m
        for k in nombres:
            linea += "%15s" % ("%.4g" % val[(k, m)] if (k, m) in val else "-")
        for pre, ks in familias:
            if all((k, m) in val for k in ks):
                v = np.array([val[(k, m)] for k in ks])
                linea += "%22s" % ("%.4g +- %.3g" % (v.mean(), v.std(ddof=1)))
            else:
                linea += "%22s" % "-"
        p(linea)
    (out / "reporte.txt").write_text("\n".join(_rep) + "\n")
    print("\nGuardado en", out)


if __name__ == "__main__":
    main()
