#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
fig_agregados.py -- Figuras para la exposicion (3 semillas de la linea base), en results/agregados/figs/.
Requiere haber corrido agregar_semillas.py (lee results/agregados/semillas_base.csv). Paleta de graficas_comparacion.py.
  fig_a_pca_conjunta.png      PCA conjunta (semilla 0) con el control de canales barajados; razones de las 3 semillas
  fig_b_rugosidad_canal.png   rugosidad sintetico/real por canal, escala log, media +- desv entre semillas (n = 3)
  fig_c_fuera_canal.png       % fuera del rango real por canal, media +- desv entre semillas (n = 3)
"""
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experimentos"))
import graficas_comparacion as gc  # noqa: E402

AGR = ROOT / "results" / "agregados"
OUT = AGR / "figs"
S0 = ROOT / "results" / "runs" / "s0_e2000_lr1e-4_p5_rep" / "pmu_sintetico.npz"
APARTE = ("L4Ia_FLT", "L4In_FLT")


def leer_resumen():
    ratios = {}
    with open(str(AGR / "metricas_semillas_resumen.csv")) as f:
        f.readline()
        for r in csv.DictReader(f):
            ratios[r["metrica"]] = r
    return ratios


def leer_canales(metrica):
    d = {}
    with open(str(AGR / "semillas_base.csv")) as f:
        f.readline()
        for r in csv.DictReader(f):
            if r["tipo"] == "canal" and r["metrica"] == metrica:
                d[r["nombre"]] = (float(r["media"]), float(r["desv"]))
    return d


def grandes():
    plt.rcParams.update({"font.size": 16, "axes.titlesize": 18, "axes.labelsize": 16,
                         "legend.fontsize": 15, "xtick.labelsize": 15, "ytick.labelsize": 15})


def fig_pca(res):
    datos, _ = gc.cargar_real(str(ROOT / "data" / "PMU_AlexyDonald2.csv"))
    mn, mx = datos.min(axis=0), datos.max(axis=0)
    norm = gc.normalizar(datos, mn, mx)
    sint = gc.normalizar(np.load(str(S0))["sintetico"], mn, mx)
    rs = np.random.RandomState(0)       # misma secuencia que analisis_rep.py D
    real_w = gc.muestrear_ventanas(norm, 3000, rs)
    ff_w = gc.submuestra(sint, 3000, rs)
    for _ in range(4):
        for w in (real_w, ff_w):
            rs.choice(len(w), size=6, replace=False)
    ctrl = real_w.copy()
    for c in range(ctrl.shape[2]):
        ctrl[:, :, c] = ctrl[rs.permutation(len(ctrl)), :, c]
    X = [w.reshape(len(w), -1) for w in (real_w, ff_w, ctrl)]
    mu, comps, ratio = gc.pca_ajustar(X[0])
    fig, ax = plt.subplots(figsize=(9, 7.5))
    for x, color, nom, a in ((X[2], gc.APAGADO, "Control: canales barajados", 0.35),
                             (X[1], gc.NARANJA, "Fourier Flows (semilla 0)", 0.35),
                             (X[0], gc.AZUL, "Real", 0.6)):
        p = gc.proyectar(x, mu, comps)
        ax.scatter(p[:, 0], p[:, 1], s=8, color=color, alpha=a, linewidths=0, label=nom)
    ff, ct = res["pca_FF_sobre_real"], res["pca_control_sobre_real"]
    ax.set_title("PCA conjunta de los 20 canales\nradio / real: FF %.2f ± %.2f (3 semillas), control %.2f"
                 % (float(ff["media"]), float(ff["desv"]), float(ct["media"])))
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    lg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False, markerscale=3, columnspacing=1.0, handletextpad=0.2, fontsize=14)
    for h in lg.legendHandles:
        h.set_alpha(1)
    fig.tight_layout()
    gc.guardar(fig, str(OUT / "fig_a_pca_conjunta.png"))


def barras(metrica, titulo, xlabel, nombre, log, ref=None):
    d = leer_canales(metrica)
    normales = sorted([c for c in d if c not in APARTE], key=lambda c: d[c][0])
    orden = normales + list(APARTE)
    y = np.arange(len(orden))[::-1].astype(float)
    y[-len(APARTE):] -= 0.8                      # separacion visual de L4Ia/L4In
    m = np.array([d[c][0] for c in orden])
    s = np.array([d[c][1] for c in orden])
    cols = [gc.AQUA if c in APARTE else gc.NARANJA for c in orden]
    fig, ax = plt.subplots(figsize=(11, 9.5))
    ax.barh(y, m, height=0.65, color=cols)
    lo = np.minimum(s, m * 0.999) if log else s
    ax.errorbar(m, y, xerr=[lo, s], fmt="none", ecolor=gc.TINTA, elinewidth=1.8, capsize=4)
    if log:
        ax.set_xscale("log")
    if ref is not None:
        ax.axvline(ref, color=gc.APAGADO, lw=1.5, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels([c.replace("_FLT", "") for c in orden])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    ax.set_title(titulo)
    for c, yi, mi in zip(orden, y, m):
        if c in APARTE:
            ax.annotate("%.0f" % mi if mi >= 100 else "%.1f" % mi, (mi, yi), xytext=(34, 0),
                        textcoords="offset points", va="center", color=gc.TINTA2, fontsize=14)
    ax.text(0.99, 0.98, "verde: L4Ia y L4In (min-max fijado por la falla)\nbarras de error: ± 1 desv. entre 3 semillas",
            transform=ax.transAxes, ha="right", va="top", color=gc.TINTA2, fontsize=13)
    fig.tight_layout()
    gc.guardar(fig, str(OUT / nombre))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gc.estilo()
    grandes()
    res = leer_resumen()
    fig_pca(res)
    barras("rug_sr", "Rugosidad: sintético / real por canal", "rugosidad sintético / real (escala log; 1 = igual)",
           "fig_b_rugosidad_canal.png", True, ref=1.0)
    barras("fuera_pct", "Valores fuera del rango real, por canal", "% de valores sintéticos fuera de [mín, máx] real",
           "fig_c_fuera_canal.png", False)


if __name__ == "__main__":
    main()
