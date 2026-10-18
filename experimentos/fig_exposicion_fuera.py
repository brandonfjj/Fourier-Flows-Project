#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
fig_exposicion_fuera.py -- Figura simple para la exposicion: % de valores fuera del rango real (promedio de las
13 senales independientes, 3 semillas). Lee las cifras de results/diagnosticos/ (salidas de diag_retos.py, 1.2 y 1.5).
Salida: results/diagnosticos/figs/fuera_de_rango_exposicion.png
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DIAG = ROOT / "results" / "diagnosticos"
AZUL, GRIS, TEXTO, TENUE = "#2a78d6", "#9a9a94", "#1f1f1e", "#5f5e58"


def fila_media(nombre):
    filas = [r for r in csv.reader(open(str(DIAG / nombre))) if r and not r[0].startswith("#")]
    return dict(zip(filas[0], filas[-1]))   # ultima fila = MEDIA13


def main():
    f12, f15 = fila_media("1_2_fuera_de_rango.csv"), fila_media("1_5_senoide_ajustada.csv")
    barras = [
        ("Datos generados por el modelo", float(f12["fuera_pct"]), AZUL),
        ("Solo la onda lisa de 49.9 Hz que sigue\na cada tramo generado (sin el temblor)",
         float(f15["sint_fuera_senoide"]), AZUL),
        ("Datos reales con un temblor agregado\ndel mismo tamaño que el del modelo",
         float(f12["control_fuera_pct"]), GRIS),
    ]
    fig, ax = plt.subplots(figsize=(9, 3.9))
    y = range(len(barras))[::-1]
    for yi, (etq, v, col) in zip(y, barras):
        ax.barh(yi, v, height=0.56, color=col)
        ax.text(v + 0.4, yi, "%.1f %%" % v, va="center", fontsize=13, color=TEXTO, fontweight="bold")
    ax.set_yticks(list(y))
    ax.set_yticklabels([b[0] for b in barras], fontsize=11, color=TEXTO)
    ax.set_xlim(0, max(b[1] for b in barras) * 1.22)
    ax.set_xlabel("% de valores fuera del rango de los datos reales", fontsize=10, color=TENUE)
    for lado in ("top", "right", "left"):
        ax.spines[lado].set_visible(False)
    ax.spines["bottom"].set_color("#c8c7c0")
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", colors=TENUE)
    ax.grid(axis="x", color="#e6e5df", lw=0.8)
    ax.set_axisbelow(True)
    fig.text(0.02, 0.965, "Lo que se sale del rango es la onda, no el temblor", ha="left", va="top", fontsize=15,
             fontweight="bold", color=TEXTO)
    fig.text(0.02, 0.885, "Promedio de 13 señales y 3 entrenamientos.\n"
             "Los datos reales quedan 0 % fuera, por definición.", ha="left", va="top", fontsize=10,
             color=TENUE, linespacing=1.4)
    fig.tight_layout(rect=(0, 0, 1, 0.76))
    out = DIAG / "figs"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out / "fuera_de_rango_exposicion.png"), dpi=160)
    print("Guardado", (out / "fuera_de_rango_exposicion.png").relative_to(ROOT), [round(b[1], 2) for b in barras])


if __name__ == "__main__":
    main()
