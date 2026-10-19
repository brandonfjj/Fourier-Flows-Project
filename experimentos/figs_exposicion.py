#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
figs_exposicion.py -- Figuras simples para la exposicion de 5 minutos (publico fuera del area de ML).
Solo lectura y calculo; no entrena. Lee:
  results/runs/s0_e2000_lr1e-4_p5_rep/pmu_sintetico.npz   (linea base, semilla 0)
  results/runs/candidata_s0/pmu_sintetico.npz             (candidata, 8000 epocas, tasa constante 5e-5)
  results/retos/analisis/tabla_{E1,E1b,E2c,E3}.csv        (salidas de analisis_retos.py)
  results/candidata/tabla_principal.csv                   (salida de analisis_candidata.py)
Salidas (PNG, 200 dpi) en results/diagnosticos/figs/exposicion/:
  F1_ventanas_ejemplo.png    BUS10Va y L4Ia: una ventana real y 4 generadas, linea base vs candidata
  F2_retos_tres_canales.png  rugosidad s/r y fuera % de los 3 canales de prueba en las 5 condiciones
  F3_promedio_13.png         promedio de las 13 senales: linea base s0 vs candidata
  F3b_promedio_12_tensiones.png  igual, 12 tensiones sin L4Ia (fuera de rango y rugosidad)
  F4_pca_conjunta.png        PCA conjunta (misma muestra y proyeccion que metricas_semillas.pca_radios)
No toca results/diagnosticos/figs/fuera_de_rango_exposicion.png.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experimentos"))
import graficas_comparacion as gc  # noqa: E402

BASE = ROOT / "results" / "runs" / "s0_e2000_lr1e-4_p5_rep" / "pmu_sintetico.npz"
CAND = ROOT / "results" / "runs" / "candidata_s0" / "pmu_sintetico.npz"
RETOS = ROOT / "results" / "retos" / "analisis"
OUT = ROOT / "results" / "diagnosticos" / "figs" / "exposicion"
AZUL, NARANJA = "#2a78d6", "#eb6834"          # candidata, linea base (orden fijo de la paleta)
TEXTO, TENUE, GRIS, GRIS_CLARO, REJILLA = "#1f1f1e", "#5f5e58", "#9a9a94", "#d3d2cb", "#e6e5df"
DT_MS = 5e-5 * 1e3
SEL = 7                                        # semilla de seleccion de ventanas de ejemplo


def estilo():
    plt.rcParams.update({
        "font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14, "xtick.labelsize": 12,
        "ytick.labelsize": 12, "legend.fontsize": 13, "axes.edgecolor": "#c8c7c0",
        "axes.labelcolor": TENUE, "xtick.color": TENUE, "ytick.color": TENUE, "text.color": TEXTO,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": REJILLA,
        "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.facecolor": "white",
    })


def titulo(fig, t, sub):
    fig.text(0.015, 0.975, t, ha="left", va="top", fontsize=18, fontweight="bold", color=TEXTO)
    fig.text(0.015, 0.915, sub, ha="left", va="top", fontsize=12.5, color=TENUE, linespacing=1.4)


def guardar(fig, nombre):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(OUT / nombre), dpi=200, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print("Guardado", (OUT / nombre).relative_to(ROOT))


def leer_tabla(nombre):
    return [r for r in csv.DictReader(l for l in open(str(nombre)) if not l.startswith("#"))]


# ---------------------------------------------------------------------------------------------- F1
def f1(datos, zb, zc):
    canales = [str(c) for c in zb["canales"]]
    filas = [("BUS10Va", "Tensión BUS10, fase A", "Tensión (unidades del archivo)", 1.0, (5700, 10400)),
             ("L4Ia_FLT", "Corriente L4, fase A", "Corriente (unidades del archivo)", 1.0, (5700, 10400))]
    rs = np.random.RandomState(SEL)
    t = np.arange(48) * DT_MS
    fig, ejes = plt.subplots(2, 2, figsize=(14, 9.2), sharex=True)
    for i, (c, nombre, ylab, esc, zona) in enumerate(filas):
        j = canales.index(c)
        mn, mx = datos[:, j].min() * esc, datos[:, j].max() * esc
        i0 = rs.randint(zona[0], zona[1] - 48)
        real = datos[i0:i0 + 48, j] * esc
        idx = rs.choice(len(zb["sintetico"]), size=4, replace=False)
        lim = [mn, mx]
        for k, (z, col, etq) in enumerate(((zb, NARANJA, "Antes (línea base)"),
                                           (zc, AZUL, "Después (entrenamiento largo con tasa constante)"))):
            ax = ejes[i, k]
            w = z["sintetico"][idx, :, j] * esc
            lim = [min(lim[0], w.min()), max(lim[1], w.max())]
            for x in (mn, mx):
                ax.axhline(x, color=TENUE, lw=1.4, ls="--", zorder=1)
            for n, ws in enumerate(w):
                ax.plot(t, ws, color=col, lw=2, alpha=0.9, label="Generadas (4)" if n == 0 else None, zorder=2)
            ax.plot(t, real, color=TEXTO, lw=3, label="Real (zona sana)", zorder=3)
            if k == 0:
                ax.set_ylabel(ylab)
            if i == 1:
                ax.set_xlabel("Tiempo dentro de la ventana (ms)")
            fuera = 100.0 * np.mean((z["sintetico"][:, :, j] < datos[:, j].min()) |
                                    (z["sintetico"][:, :, j] > datos[:, j].max()))
            ax.set_title("%s\n%s: %.1f %% fuera del rango real"
                         % (etq, nombre, fuera), loc="left", fontsize=13.5, color=TEXTO)
        pad = 0.06 * (lim[1] - lim[0])
        for k in range(2):
            ejes[i, k].set_ylim(lim[0] - pad, lim[1] + pad)
            ejes[i, k].text(t[-1], mx, "máx. real ", ha="right", va="bottom", fontsize=11, color=TENUE)
            ejes[i, k].text(t[-1], mn, "mín. real ", ha="right", va="top", fontsize=11, color=TENUE)
    h, l = ejes[0, 1].get_legend_handles_labels()
    h0, l0 = ejes[0, 0].get_legend_handles_labels()
    fig.legend([h[1], h0[0], h[0]], ["Real (zona sana)", "4 generadas, antes", "4 generadas, después"],
               loc="upper left", ncol=3, frameon=False, bbox_to_anchor=(0.005, 0.86), fontsize=13)
    titulo(fig, "La corriente L4Ia generada deja de salirse del rango; la tensión sigue saliéndose",
           "Ventanas de 2.4 ms (48 muestras); las mismas 4 elegidas al azar en ambas columnas "
           "(algunas se enciman).\nLíneas punteadas: mínimo y máximo de los datos reales, falla incluida.")
    fig.tight_layout(rect=(0, 0, 1, 0.81), h_pad=2.0)
    guardar(fig, "F1_ventanas_ejemplo.png")


# ---------------------------------------------------------------------------------------------- F2
def f2():
    conds = [("base", "Línea base"), ("E2c", "Otra normalización"), ("E1", "Entrenamiento largo"),
             ("E1b", "Entrenamiento largo\ncon tasa constante"), ("E3", "Más ventanas de\nentrenamiento")]
    sel = {"E2c": ("zscore", "2000"), "E1": ("e8000_g0999", "8000"), "E1b": ("e8000_g1", "8000"),
           "E3": ("paso1_e2000", "2000")}
    tablas = {e: leer_tabla(RETOS / ("tabla_%s.csv" % e)) for e in sel}
    canales = [("BUS10Va", "Tensión BUS10, fase A"), ("BUS10Vc", "Tensión BUS10, fase C"),
               ("L4Ia_FLT", "Corriente L4, fase A")]
    metricas = [("rug_sr", "Temblor: rugosidad generada / real\n(1 = igual que lo real)"),
                ("fuera_pct", "% de valores fuera del rango real\n(0 = ninguno)")]

    def valor(e, c, m):
        if e == "base":
            r = [r for r in tablas["E1"] if r["canal"] == c and r["metrica"] == m][0]
            return float(r["base_media"]), float(r["base_desv"])
        cond, ep = sel[e]
        r = [r for r in tablas[e] if r["condicion"] == cond and r["epoca"] == ep and r["canal"] == c
             and r["metrica"] == m][0]
        d = float(r["desv"])
        return float(r["media"]), (d if np.isfinite(d) else None)

    fig, ejes = plt.subplots(2, 3, figsize=(15, 9.2), sharey=True)
    y = np.arange(len(conds))[::-1]
    for i, (m, mlab) in enumerate(metricas):
        for k, (c, cnom) in enumerate(canales):
            ax = ejes[i, k]
            vals = [valor(e, c, m) for e, _ in conds]
            for yi, (e, _), (v, d) in zip(y, conds, vals):
                col = AZUL if e == "E1b" else (TENUE if e == "base" else GRIS_CLARO)
                ax.barh(yi, v, height=0.62, color=col, xerr=d,
                        error_kw=dict(ecolor=TEXTO, lw=1.6, capsize=5))
                ax.text(v + (d or 0) + 0.02 * max(a + (b or 0) for a, b in vals), yi, "%.3g" % v, va="center",
                        fontsize=12.5, color=TEXTO, fontweight="bold" if e == "E1b" else "normal")
            ax.set_xlim(0, 1.25 * max(a + (b or 0) for a, b in vals))
            ax.grid(False, axis="y")
            ax.tick_params(axis="y", length=0)
            if i == 0:
                ax.set_title(cnom, fontsize=15, color=TEXTO)
            ax.set_xlabel(mlab, fontsize=12)
    ejes[0, 0].set_yticks(y)
    ejes[0, 0].set_yticklabels([n for _, n in conds], fontsize=13)
    titulo(fig, "Solo el entrenamiento largo con tasa constante baja claramente el temblor en las tres señales",
           "Cada barra: promedio de 3 entrenamientos (barra de error = variación entre ellos); "
           "'Otra normalización' es 1 solo entrenamiento.\nEn L4Ia también baja mucho el % fuera de rango; "
           "en las tensiones casi no cambia.")
    fig.tight_layout(rect=(0, 0, 1, 0.83), h_pad=2.5)
    guardar(fig, "F2_retos_tres_canales.png")


# ---------------------------------------------------------------------------------------------- F3
def barras_antes_despues(paneles, nombre, tit, sub, ancho):
    """paneles: [(fila de tabla_principal.csv, titulo del panel, valor ideal, etiqueta del ideal)]"""
    t = {r["metrica"]: r for r in leer_tabla(ROOT / "results" / "candidata" / "tabla_principal.csv")}
    fig, ejes = plt.subplots(1, len(paneles), figsize=(ancho, 5.6))
    for ax, (clave, lab, ideal, etq_ideal) in zip(ejes, paneles):
        r = t[clave]
        vals = [(float(r["base_s0"]), NARANJA), (float(r["cand_8000"]), AZUL)]
        tope = max(max(v for v, _ in vals), ideal) * 1.25
        for x, (v, col) in enumerate(vals):
            ax.bar(x, v, width=0.6, color=col)
            ax.text(x, v + 0.02 * tope, "%.3g" % v, ha="center", va="bottom", fontsize=15, color=TEXTO,
                    fontweight="bold")
        if ideal > 0:
            ax.axhline(ideal, color=TEXTO, lw=1.6, ls="--")
            ax.text(-0.55, ideal, etq_ideal, ha="left", va="bottom", fontsize=12, color=TEXTO)
        ax.set_ylim(0, tope)
        ax.set_xlim(-0.6, 1.6)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Antes\n(línea base)", "Después\n(candidata)"], fontsize=13)
        ax.set_title(lab, fontsize=14, color=TEXTO)
        ax.grid(False, axis="x")
    titulo(fig, tit, sub)
    fig.tight_layout(rect=(0, 0, 1, 0.80), w_pad=2.5)
    guardar(fig, nombre)


def f3():
    t = {r["metrica"]: r for r in leer_tabla(ROOT / "results" / "candidata" / "tabla_principal.csv")}
    f12 = t["Fuera de rango sin L4Ia (12) (%)"]
    barras_antes_despues(
        [("Fuera de rango (%)", "Valores fuera del\nrango real (%)", 0.0, "real: 0"),
         ("Rugosidad s/r", "Temblor\n(rugosidad generada / real)", 1.0, "real: 1"),
         ("Dist. log-espectral sin recta (decadas)", "Diferencia de contenido\nen frecuencia (décadas)",
          0.0, "real: 0"),
         ("PCA conjunta: radio sint/real", "Variedad conjunta de las\n20 señales (generada / real)", 1.0,
          "real: 1")],
        "F3_promedio_13.png",
        "Baja el temblor; el promedio fuera de rango casi no cambia porque L4Ia baja y las tensiones suben",
        "Promedio de 13 señales independientes (12 tensiones y la corriente L4Ia), un entrenamiento de cada uno "
        "(semilla 0).\nDespués = entrenamiento largo con tasa constante. Línea punteada: valor de datos idénticos "
        "a los reales (en las otras dos métricas es 0).", 15)
    barras_antes_despues(
        [("Fuera de rango sin L4Ia (12) (%)", "Valores fuera del\nrango real (%)", 0.0, "real: 0"),
         ("Rugosidad s/r sin L4Ia (12)", "Temblor\n(rugosidad generada / real)", 1.0, "real: 1")],
        "F3b_promedio_12_tensiones.png",
        "En las 12 tensiones baja el temblor, pero sube el fuera de rango (%.1f %% a %.1f %%)"
        % (float(f12["base_s0"]), float(f12["cand_8000"])),
        "Promedio de las 12 tensiones independientes (sin L4Ia), un entrenamiento de cada uno (semilla 0).\n"
        "Fuera de rango: sube en 10 de las 12; la variación entre 3 entrenamientos de la línea base es ±%.1f puntos."
        % float(f12["base_desv"]), 10.5)


# ---------------------------------------------------------------------------------------------- F4
def proyecciones(norm_real, sint_n):
    """Misma secuencia aleatoria y proyeccion que metricas_semillas.pca_radios (real y generado)."""
    rs = np.random.RandomState(0)
    real_w = gc.muestrear_ventanas(norm_real, 3000, rs)
    ff_w = gc.submuestra(sint_n, 3000, rs)
    mu, comps, var = gc.pca_ajustar(real_w.reshape(len(real_w), -1))
    pr = gc.proyectar(real_w.reshape(len(real_w), -1), mu, comps)
    ps = gc.proyectar(ff_w.reshape(len(ff_w), -1), mu, comps)
    return pr, ps, var


def f4(datos, zb, zc):
    mn, mx = datos.min(axis=0), datos.max(axis=0)
    norm_real = gc.normalizar(datos, mn, mx)
    pr, pb, var = proyecciones(norm_real, gc.normalizar(zb["sintetico"], mn, mx))
    _, pc, _ = proyecciones(norm_real, gc.normalizar(zc["sintetico"], mn, mx))
    rr = np.mean(np.hypot(pr[:, 0], pr[:, 1]))
    fig, ejes = plt.subplots(1, 3, figsize=(15, 6.0), sharex=True, sharey=True)
    paneles = [(None, TEXTO, "Datos reales"), (pb, NARANJA, "Generados antes (línea base)"),
               (pc, AZUL, "Generados después (candidata)")]
    for ax, (p_, col, nom) in zip(ejes, paneles):
        ax.scatter(pr[:, 0], pr[:, 1], s=9, color=GRIS if p_ is not None else TEXTO,
                   alpha=0.35 if p_ is not None else 0.55, lw=0)
        if p_ is not None:
            ax.scatter(p_[:, 0], p_[:, 1], s=9, color=col, alpha=0.55, lw=0)
            r = np.mean(np.hypot(p_[:, 0], p_[:, 1]))
            txt = "distancia media al centro: %.0f %% de la real" % (100 * r / rr)
        else:
            txt = "cada punto = 2.4 ms de las 20 señales a la vez"
        ax.set_title("%s\n%s" % (nom, txt), fontsize=13.5, color=TEXTO)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Dirección principal 1 (sin unidades)")
    ejes[0].set_ylabel("Dirección principal 2 (sin unidades)")
    titulo(fig, "Lo generado sigue concentrado en el centro: no reproduce cómo se mueven juntas las 20 señales",
           "Mapa de las ventanas en sus 2 direcciones principales (las de los datos reales, %.0f %% de su "
           "variación). En gris, los reales como referencia." % (100 * var.sum()))
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    guardar(fig, "F4_pca_conjunta.png")


def main():
    estilo()
    datos, _ = gc.cargar_real(str(ROOT / "data" / "PMU_AlexyDonald2.csv"))
    zb, zc = np.load(str(BASE)), np.load(str(CAND))
    for z in (zb, zc):
        if [str(c) for c in z["canales"]] != gc.CANALES:
            sys.exit("Canales en orden distinto")
    f1(datos, zb, zc)
    f2()
    f3()
    f4(datos, zb, zc)


if __name__ == "__main__":
    main()
