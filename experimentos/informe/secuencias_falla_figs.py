# -*- coding: utf-8 -*-
"""secuencias_falla_figs.py -- Figuras de los pasos 8 (componentes simetricas) y 9 (ventanas tipo falla).
Las llama figuras.py; leen results/informe/datos/{secuencias.csv, falla.csv, amplitud_va_bus10.npz}."""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun as C  # noqa: E402


def _filas(nombre):
    with open(str(C.DATOS_INF / nombre)) as f:
        return list(csv.DictReader(f))


def f_secuencias(plt):
    filas = _filas("secuencias.csv")
    fig, ax = plt.subplots(1, 2, figsize=(C.MEDIA, 2.6), sharey=True)
    x = np.arange(4)
    for a, (col, eti) in zip(ax, (("v0v1_media", "|V0| / |V1|"), ("v2v1_media", "|V2| / |V1|"))):
        for i, m in enumerate(C.MODELOS):
            v = [[float(r[col]) for r in filas if r["grupo"] == g and r["conjunto"] == m] for g in C.GRUPOS]
            mm = np.array([np.mean(q) for q in v])
            ss = np.array([np.std(q, ddof=1) for q in v])
            xs = x + (i - 1) * 0.26
            a.bar(xs, mm, 0.24, color=C.COLOR[m], hatch=C.TRAMA[m], edgecolor="white", lw=0,
                  label=C.ETIQ_CORTA[m], zorder=2)
            a.errorbar(xs, mm, yerr=ss, fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2, zorder=3)
        for g_i, g in enumerate(C.GRUPOS):
            r = [float(q[col]) for q in filas if q["grupo"] == g and q["conjunto"] == "real"][0]
            a.scatter(g_i, r, marker="_", s=300, color=C.COLOR["real"], lw=2.2, zorder=4,
                      label="real" if g_i == 0 else None)
        a.set_yscale("log")
        a.set_xticks(x)
        a.set_xticklabels(C.GRUPOS)
        a.set_ylabel(eti + " (media por ventana)")
        a.grid(axis="x", visible=False)
    h, l = ax[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), fontsize=7)
    return fig


def f_falla_bus10(plt):
    z = np.load(str(C.DATOS_INF / "amplitud_va_bus10.npz"))
    fig, a = plt.subplots(figsize=(C.COL1, 2.5))
    bins = np.linspace(0, 2.5, 101)
    a.hist(z["real"], bins=bins, density=True, histtype="step", color=C.COLOR["real"], lw=1.9, label="real")
    b = np.concatenate([z["fft_s%d" % s] for s in C.SEMILLAS])
    a.hist(b, bins=bins, density=True, histtype="step", color=C.COLOR["fft"], lw=1.4,
           label="(b), semillas 0-2")
    a.axvline(0.31, color="#c0392b", lw=0.9, ls="--")
    a.text(0.33, 0.6, "umbral 31 %", color="#c0392b", fontsize=6.5, transform=a.get_xaxis_transform())
    a.set_yscale("log")
    a.set_xlabel("amplitud ajustada de BUS10Va / pico sano")
    a.set_ylabel("densidad")
    a.legend(loc="upper right", fontsize=6.5)
    fig.tight_layout()
    return fig
