#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
figuras.py -- Figuras del informe final (results/informe/figs/) y del poster (results/informe/figs_poster/).
Solo lectura y calculo; no entrena ningun modelo. Necesita antes experimentos/informe/calculos.py (datos/).

Estilo: texto en espanol, colores fijos (comun.COLOR), sin titulos largos dentro de la figura, ejes con unidades,
una columna (3.5 in) o media pagina (7 in). Cada figura en PDF vectorial + PNG 300 dpi.
Poster: letra >= 16 pt, lineas gruesas, sin detalles finos.

Uso: python figuras.py [--solo F_pipeline,F_resumen_grupos,...] [--sin-poster]
"""
import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun as C  # noqa: E402

sys.path.insert(0, str(C.ROOT / "experimentos"))
import graficas_comparacion as gc  # noqa: E402
import metricas_semillas as ms  # noqa: E402

FIGS = C.INFORME / "figs"
POSTER = C.INFORME / "figs_poster"
plt = None


def leer_csv(ruta):
    with open(str(ruta)) as f:
        return list(csv.DictReader(f))


# ================================================================== a) diagrama del metodo
def f_pipeline():
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(C.MEDIA, 2.5))
    ax.set_xlim(0, 10.1)
    ax.set_ylim(0, 3.45)
    ax.axis("off")
    cajas = [
        ("Datos PMU\n20 kHz, 1 s\n(HYPERSIM)", "#eeeeee"),
        ("Ventanas de 48\n(se entrenan\ncomo 49), paso 5", "#eeeeee"),
        ("Normalización\nmin–max por canal", "#eeeeee"),
        ("DFT por fase\n3 × 25 compon.\n(Re, Im) → 150", "#d7f0e6"),
        ("Flujo\nnormalizante\n3 capas, ocultas 200", "#d7f0e6"),
        ("Muestreo\nz ~ N(0, I)\ny flujo inverso", "#d7f0e6"),
        ("DFT inversa\npor fase → 3 × 49", "#d7f0e6"),
        ("Recorte a 48 y\ndesnormalización\n(unidades físicas)", "#eeeeee"),
        ("Métricas\nfase, ruido, rango,\nPCA, discriminativa", "#e8e0f3"),
    ]
    w, h = 1.85, 1.15
    pos = [(0.15 + i * 2.0, 2.25) for i in range(5)] + [(0.15 + (8 - i) * 2.0 - 2.0 * 0, 0.35)
                                                         for i in range(5, 9)]
    pos = pos[:5] + [(8.15 - 2.0 * (i - 5), 0.35) for i in range(5, 9)]
    for (txt, col), (x, y) in zip(cajas, pos):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=col, ec="#555555", lw=0.8))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=6.6, linespacing=1.15)
    flecha = dict(arrowstyle="-|>", color="#444444", lw=0.9, shrinkA=0, shrinkB=0, mutation_scale=9)
    for i in range(4):
        x, y = pos[i]
        ax.annotate("", xy=(pos[i + 1][0], y + h / 2), xytext=(x + w, y + h / 2), arrowprops=flecha)
    x4, y4 = pos[4]
    ax.annotate("", xy=(x4 + w / 2, pos[5][1] + h), xytext=(x4 + w / 2, y4), arrowprops=flecha)
    for i in range(5, 8):
        x, y = pos[i]
        ax.annotate("", xy=(pos[i + 1][0] + w, y + h / 2), xytext=(x, y + h / 2), arrowprops=flecha)
    ax.text(0.15, 1.95, "verde: Fourier Flows con acople (b),\nun flujo por grupo de tres fases",
            fontsize=6.3, color="#555555", va="top")
    return fig


# ================================================================== b) ventanas de ejemplo
def ventanas_ejemplo():
    """Una ventana real (zona sana, inicio 7000) y, por modelo (semilla 0), una ventana al azar (semilla 13) entre
    las que tienen la fase de Va a +-10 grados de la del real (para que los arcos sean comparables)."""
    fases = C.FASES["BUS10"]
    wr = C.ventanas_reales(fases)
    i_real = 7000
    phi_r = ms.fase_deg(wr[i_real:i_real + 1, :, 0])[0]
    out = [("real", wr[i_real])]
    rs = np.random.RandomState(13)
    for m in C.MODELOS:
        w = C.ventanas_modelo(m, "BUS10", 0)
        d = np.abs(((ms.fase_deg(w[:, :, 0]) - phi_r) + 180) % 360 - 180)
        cand = np.where(d < 10)[0]
        out.append((m, w[rs.choice(cand)]))
    return out


def f_ejemplo_ventanas(poster=False):
    ej = ventanas_ejemplo()
    t = np.arange(48) / C.FS * 1e3
    if poster:
        fig, ax = plt.subplots(1, 4, figsize=(18, 5.0), sharey=True)
    else:
        fig, ax = plt.subplots(2, 2, figsize=(C.MEDIA, 4.4), sharex=True, sharey=True)
    ax = ax.ravel()
    estilos = ["-", "--", ":"]
    for a, (k, w) in zip(ax, ej):
        for j, c in enumerate(C.CORTO):
            a.plot(t, w[:, j] / 1e3, color=C.COLOR[k], ls=estilos[j], lw=(3.5 if poster else 1.6),
                   label=c)
        a.text(0.03, 0.95, C.ETIQ_CORTA[k] if poster else C.ETIQ[k], transform=a.transAxes, va="top",
               fontsize=(17 if poster else 8.5), color="#222222", fontweight="bold")
        a.set_xlim(0, t[-1])
    mn, mx = C.minmax(C.FASES["BUS10"])
    for a in ax:
        a.set_ylim(-26, 26)
    for i, a in enumerate(ax):
        if poster or i >= 2:
            a.set_xlabel("tiempo (ms)")
        if poster and i == 0 or (not poster and i % 2 == 0):
            a.set_ylabel("tensión (kV)")
    h = [plt.Line2D([0], [0], color="#444444", ls=s, lw=(3.5 if poster else 1.6)) for s in estilos]
    fig.legend(h, ["Va", "Vb", "Vc"], loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.04 if poster else 1.03))
    fig.tight_layout()
    return fig


# ================================================================== c) resumen por grupos
def datos_resumen():
    """{panel: {fam: (medias por grupo, desv por grupo)}}, y referencias del real."""
    paneles = [("desf", "desv. del desfase Vb−Va (°)", lambda g, f: C.por_semilla(g, f, "desfase_Vb-Va_std")),
               ("fuera", "valores fuera de [0, 1] (%)", lambda g, f: C.por_semilla(g, f, "fuera_pct_%s", True)),
               ("rug", "rugosidad sintético/real", lambda g, f: C.por_semilla(g, f, "rug_sr_%s", True)),
               ("disc", "discriminativa |acc − 0.5|", lambda g, f: C.disc_por_semilla(g, f, True))]
    res = {}
    for clave, _, fn in paneles:
        res[clave] = {}
        for f in C.MODELOS + ["real"]:
            vals = [fn(g, f) for g in C.GRUPOS]
            res[clave][f] = (np.array([np.mean(v) for v in vals]),
                             np.array([np.std(v, ddof=1) if len(v) > 1 else 0.0 for v in vals]))
    return paneles, res


def barras(a, x, res_p, fams, poster, ancho=0.26, valores=False, fmtv="%.1f", logy=False):
    for i, f in enumerate(fams):
        m, s = res_p[f]
        xs = x + (i - (len(fams) - 1) / 2.0) * ancho
        a.bar(xs, m, ancho * 0.92, color=C.COLOR[f], hatch=C.TRAMA[f], edgecolor="white",
              lw=0, label=C.ETIQ_CORTA[f], zorder=2)
        a.errorbar(xs, m, yerr=s, fmt="none", ecolor="#222222", elinewidth=(2.2 if poster else 0.9),
                   capsize=(5 if poster else 2), zorder=3)
        if valores:
            for xx, mm, ss in zip(xs, m, s):
                y = (mm + ss) * (1.15 if logy else 1.0)
                a.text(xx, y, fmtv % mm, ha="center", va="bottom", fontsize=(16 if poster else 7))


def f_resumen_grupos():
    paneles, res = datos_resumen()
    fig, ax = plt.subplots(2, 2, figsize=(C.MEDIA, 4.8))
    x = np.arange(4)
    for a, (clave, eti, _) in zip(ax.ravel(), paneles):
        barras(a, x, res[clave], C.MODELOS, False)
        if clave == "desf":
            a.scatter(x, res[clave]["real"][0], marker="_", s=260, color=C.COLOR["real"], lw=2.2, zorder=4,
                      label="real")
        if clave == "rug":
            a.set_yscale("log")
            a.axhline(1.0, color=C.COLOR["real"], lw=1.2, ls="-", zorder=1, label="real (= 1)")
            a.set_ylim(0.8, 600)
        if clave == "disc":
            a.scatter(x, res[clave]["real"][0], marker="_", s=260, color=C.COLOR["real"], lw=2.2, zorder=4)
            a.set_ylim(0, 0.52)
        if clave == "fuera":
            a.text(0.02, 0.97, "real: 0 %", transform=a.transAxes, va="top", fontsize=7, color="#444444")
        a.set_xticks(x)
        a.set_xticklabels(C.GRUPOS)
        a.set_ylabel(eti)
        a.grid(axis="x", visible=False)
    from matplotlib.patches import Patch
    h = [Patch(fc=C.COLOR[f], hatch=C.TRAMA[f], ec="white", label=C.ETIQ_CORTA[f]) for f in C.MODELOS]
    h += [plt.Line2D([0], [0], color=C.COLOR["real"], lw=2.2, label="real (desfase: valor; rugosidad: 1; "
                     "discriminativa: piso real vs real)")]
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.legend(handles=h, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), fontsize=7, handlelength=1.6,
               columnspacing=1.0)
    return fig


def f_resumen_grupos_poster():
    paneles, res = datos_resumen()
    fig, ax = plt.subplots(1, 4, figsize=(22, 6.2))
    x = np.arange(4)
    for a, (clave, eti, _) in zip(ax, paneles):
        barras(a, x, res[clave], C.MODELOS, True, ancho=0.27)
        if clave in ("desf", "disc"):
            a.scatter(x, res[clave]["real"][0], marker="_", s=900, color=C.COLOR["real"], lw=4, zorder=4,
                      label="real")
        if clave == "rug":
            a.set_yscale("log")
            a.axhline(1.0, color=C.COLOR["real"], lw=3, label="real")
            a.set_ylim(0.8, 600)
        if clave == "disc":
            a.set_ylim(0, 0.52)
        a.set_xticks(x)
        a.set_xticklabels(["BUS10", "BUS14", "L2V", "L4V"])
        a.set_title(eti, fontsize=18)
        a.grid(axis="x", visible=False)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.08), fontsize=18)
    fig.tight_layout()
    return fig


# ================================================================== d) desfases BUS10
def f_desfases_bus10(poster=False):
    z = np.load(str(C.DATOS_INF / "desfases_bus10.npz"))
    ref = float(z["ref"][0])
    fig, a = plt.subplots(figsize=(10, 6.2) if poster else (C.COL1, 2.6))
    bins = np.linspace(ref - 180, ref + 180, 121 if not poster else 73)
    for k in ["real"] + C.MODELOS:
        e = z["real_VbVa"] if k == "real" else z["%s_s0_VbVa" % k]
        a.hist(e, bins=bins, density=True, histtype="step", color=C.COLOR[k], ls=C.LINEA[k],
               lw=(4 if poster else 1.4) if k != "real" else (5 if poster else 1.9),
               label="%s (desv. %.1f°)" % (C.ETIQ_CORTA[k], e.std()))
    a.set_yscale("log")
    a.set_ylim(1e-4, 3.0)
    a.set_xlim(ref - 180, ref + 180)
    a.set_xlabel("desfase Vb − Va (°)")
    a.set_ylabel("densidad (1/°)")
    a.legend(loc="upper left", fontsize=(16 if poster else 6.5), handlelength=1.6)
    fig.tight_layout()
    return fig


# ================================================================== e) PCA BUS10 (ventanas de 3 canales)
def pca_ventanas(canales, conjuntos):
    """Misma secuencia aleatoria que metricas_semillas.pca_radios: los puntos dibujados son los que dan el radio."""
    datos = C.real20()[:, C.idx(canales)]
    mn, mx = datos.min(axis=0), datos.max(axis=0)
    norm_real = gc.normalizar(datos, mn, mx)
    out = {}
    for k, w in conjuntos:
        rs = np.random.RandomState(0)
        real_w = gc.muestrear_ventanas(norm_real, 3000, rs)
        ff_w = gc.submuestra(gc.normalizar(w, mn, mx), 3000, rs)
        for _ in range(4):
            for ww in (real_w, ff_w):
                rs.choice(len(ww), size=6, replace=False)
        ctrl = real_w.copy()
        for c in range(ctrl.shape[2]):
            ctrl[:, :, c] = ctrl[rs.permutation(len(ctrl)), :, c]
        mu, comps, var = gc.pca_ajustar(real_w.reshape(len(real_w), -1))
        pr = gc.proyectar(real_w.reshape(len(real_w), -1), mu, comps)
        ps = gc.proyectar(ff_w.reshape(len(ff_w), -1), mu, comps)
        pc = gc.proyectar(ctrl.reshape(len(ctrl), -1), mu, comps)
        rr = np.mean(np.hypot(pr[:, 0], pr[:, 1]))
        out[k] = (pr, ps, pc, np.mean(np.hypot(ps[:, 0], ps[:, 1])) / rr,
                  np.mean(np.hypot(pc[:, 0], pc[:, 1])) / rr, var)
    return out


def f_pca_bus10():
    conj = [(m, C.ventanas_modelo(m, "BUS10", 0)) for m in C.MODELOS]
    res = pca_ventanas(C.FASES["BUS10"], conj)
    fig, ax = plt.subplots(1, 3, figsize=(C.MEDIA, 2.55), sharex=True, sharey=True)
    for a, (m, _) in zip(ax, conj):
        pr, ps, _, r, _, var = res[m]
        a.scatter(pr[:, 0], pr[:, 1], s=2, color=C.COLOR["real"], alpha=0.35, lw=0, label="real")
        a.scatter(ps[:, 0], ps[:, 1], s=2, color=C.COLOR[m], alpha=0.35, lw=0,
                  label="%s: radio %.2f" % (C.ETIQ_CORTA[m], r))
        a.set_xlabel("CP1 (escala min–max)")
        a.set_aspect("equal", adjustable="box")
        a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), markerscale=5, fontsize=7, ncol=1,
                 handletextpad=0.2)
    ax[0].set_ylabel("CP2 (escala min–max)")
    fig.tight_layout()
    return fig


# ================================================================== f) ruido
def f_ruido_espectro():
    filas = [r for r in leer_csv(C.ACOPLE / "ruido" / "cociente_espectral.csv") if r["variante"] == "sin_recta"]
    fig, ax = plt.subplots(2, 2, figsize=(C.MEDIA, 4.6), sharex=True, sharey=True)
    for a, g in zip(ax.ravel(), C.GRUPOS):
        for m in C.MODELOS:
            sel = [r for r in filas if r["grupo"] == g and r["modelo"] == m and int(r["k"]) >= 1]
            k = np.arange(1, 25)
            M = np.zeros((len(C.SEMILLAS) * 3, 24))
            i = 0
            for s in C.SEMILLAS:
                for fase in C.FASES[g]:
                    v = {int(r["k"]): float(r["cociente"]) for r in sel if int(r["semilla"]) == s and r["fase"] == fase}
                    M[i] = [v[kk] for kk in k]
                    i += 1
            geo = np.exp(np.log(M).mean(axis=0))
            f = k * C.FS / 48 / 1e3
            a.plot(f, geo, color=C.COLOR[m], ls=C.LINEA[m], lw=1.6, label=C.ETIQ_CORTA[m])
        a.axhline(1, color=C.COLOR["real"], lw=1.0)
        a.axvspan(13 * C.FS / 48 / 1e3, 10.05, color="#f2f2f2", lw=0, zorder=0)
        a.set_yscale("log")
        a.text(0.03, 0.95, g, transform=a.transAxes, va="top", fontweight="bold")
    for a in ax[1]:
        a.set_xlabel("frecuencia (kHz)")
    for a in ax[:, 0]:
        a.set_ylabel("potencia sintética / real")
    h, l = ax[0, 0].get_legend_handles_labels()
    h.append(plt.Line2D([0], [0], color=C.COLOR["real"], lw=1.0))
    l.append("real (= 1)")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), fontsize=7)
    return fig


def f_ruido_posicion():
    filas = [r for r in leer_csv(C.ACOPLE / "ruido" / "rugosidad_posicion.csv") if r["tipo"] == "d2"]
    fig, ax = plt.subplots(2, 2, figsize=(C.MEDIA, 4.6), sharex=True)
    k = np.arange(1, 47)
    for a, g in zip(ax.ravel(), C.GRUPOS):
        for m in C.MODELOS:
            sel = [r for r in filas if r["grupo"] == g and r["modelo"] == m]
            M = []
            for s in C.SEMILLAS:
                for fase in C.FASES[g]:
                    v = {int(r["posicion"]): float(r["s_r"]) for r in sel if int(r["semilla"]) == s and r["fase"] == fase}
                    M.append([v[kk] for kk in k])
            a.plot(k, np.mean(M, axis=0), color=C.COLOR[m], ls=C.LINEA[m], lw=1.6, label=C.ETIQ_CORTA[m])
        a.set_yscale("log")
        a.text(0.97, 0.04, g, transform=a.transAxes, ha="right", va="bottom", fontweight="bold")
        a.axvline(24.5, color="#999999", lw=0.6, ls=":")
    for a in ax[1]:
        a.set_xlabel("posición en la ventana (muestra)")
    for a in ax[:, 0]:
        a.set_ylabel("rugosidad sintético/real")
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), fontsize=7)
    return fig


# ================================================================== g) PCA de valores puntuales (base del TimeGAN)
def base_timegan(g):
    j = C.idx(C.FASES[g])
    mn, mx = C.minmax(C.FASES[g])
    real = (C.real20()[:20000][:, j] - mn) / (mx - mn)
    tg = (C.timegan_filas()[:, j] - mn) / (mx - mn)
    ff = {m: (np.round(C.desventanear(C.ventanas_modelo(m, g, 0)), 5) - mn) / (mx - mn) for m in ("cand", "fft")}
    return real, tg, ff


def f_pca_timegan(poster=False):
    tb = {(r["grupo"], r["conjunto"], int(r["semilla"])): float(r["radio_sobre_real"])
          for r in leer_csv(C.DATOS_INF / "timegan_base.csv")}
    grupos = ["BUS10", "BUS14"]
    fig, ax = plt.subplots(2, 2, figsize=(12, 11) if poster else (C.MEDIA * 0.78, 5.0), sharex=True, sharey=True)
    rs = np.random.RandomState(0)
    for fila, g in enumerate(grupos):
        real, tg, ff = base_timegan(g)
        mu = real.mean(axis=0)
        _, _, Vt = np.linalg.svd(real - mu, full_matrices=False)
        P = lambda x: (x - mu).dot(Vt[:2].T)
        sel = rs.choice(20000, 3000, replace=False)
        pr = P(real[sel])
        for col, (k, x, r) in enumerate([("tg", tg, tb[(g, "tg", -1)]), ("fft", ff["fft"], tb[(g, "fft", 0)])]):
            a = ax[fila, col]
            ps = P(x[sel])
            a.scatter(pr[:, 0], pr[:, 1], s=(10 if poster else 2), color=C.COLOR["real"], alpha=0.35, lw=0,
                      label="real")
            a.scatter(ps[:, 0], ps[:, 1], s=(10 if poster else 2), color=C.COLOR[k], alpha=0.35, lw=0,
                      label="%s%s: radio %.2f" % (C.ETIQ_CORTA[k], "" if k == "tg" else " s0", r))
            a.set_aspect("equal", adjustable="box")
            a.legend(loc="upper right", markerscale=(3 if poster else 5), fontsize=(15 if poster else 6.5),
                     handletextpad=0.2, borderaxespad=0.1)
            a.text(0.03, 0.04, g, transform=a.transAxes, fontweight="bold", fontsize=(17 if poster else 8.5))
            if fila == 1:
                a.set_xlabel("CP1 (escala min–max)")
            if col == 0:
                a.set_ylabel("CP2 (escala min–max)")
    for a in ax.ravel():
        a.set_ylim(-1.15, 1.35)
    fig.tight_layout()
    return fig


# ================================================================== h) histogramas de valores (base del TimeGAN)
def f_hist_timegan():
    real, tg, ff = base_timegan("BUS10")
    fig, ax = plt.subplots(1, 3, figsize=(C.MEDIA, 2.3), sharey=True)
    bins = np.linspace(-0.6, 1.6, 89)
    for j, a in enumerate(ax):
        for k, x in (("real", real), ("tg", tg), ("cand", ff["cand"]), ("fft", ff["fft"])):
            a.hist(x[:, j], bins=bins, density=True, histtype="step", color=C.COLOR[k], ls=C.LINEA[k],
                   lw=1.9 if k == "real" else 1.3, label=C.ETIQ_CORTA[k] + ("" if k in ("real", "tg") else " s0"))
        a.axvspan(-0.6, 0, color="#f2f2f2", lw=0, zorder=0)
        a.axvspan(1, 1.6, color="#f2f2f2", lw=0, zorder=0)
        a.set_xlim(-0.6, 1.6)
        a.set_xlabel("BUS10%s (escala min–max)" % C.CORTO[j])
    ax[0].set_ylabel("densidad")
    ax[0].legend(loc="upper left", fontsize=6.5, ncol=1)
    fig.tight_layout()
    return fig


# ================================================================== i) convergencia
def leer_fit(ruta):
    """-> lista de intentos: (lr, pasos, perdidas)"""
    intentos = []
    for linea in open(str(ruta)):
        m = re.match(r"# canal=\S+ intento=(\d+) lr=(\S+)", linea)
        if m:
            intentos.append((float(m.group(2)), [], []))
            continue
        m = re.match(r"step: (\d+) / \d+\s+loss: (\S+)", linea)
        if m and intentos:
            intentos[-1][1].append(int(m.group(1)))
            intentos[-1][2].append(float(m.group(2)))
    return intentos


def f_convergencia():
    import json
    e1 = C.ROOT / "results" / "retos" / "E1" / "s0_e8000_g0999"
    e1b = C.ROOT / "results" / "retos" / "E1b" / "s0_e8000_g1"
    if not (e1 / "pmu_sintetico_canales" / "fit_00_BUS10Va.log").exists():
        print("F_convergencia: faltan logs; se omite")
        return None
    a1 = leer_fit(e1 / "pmu_sintetico_canales" / "fit_00_BUS10Va.log")
    a2 = leer_fit(e1b / "pmu_sintetico_canales" / "fit_00_BUS10Va.log")
    v1 = json.load(open(str(e1 / "pmu_sintetico.json")))["por_canal"]["BUS10Va"]["registro_puntos"]
    v2 = json.load(open(str(e1b / "pmu_sintetico.json")))["por_canal"]["BUS10Va"]["registro_puntos"]
    fig, a = plt.subplots(figsize=(C.COL1, 2.7))
    c_dec, c_nan, c_cte = "#7a7a7a", "#c0392b", C.COLOR["cand"]
    lr, p, l = a1[0]
    a.plot(p, l, color=c_dec, ls="--", lw=1.3, label="1e-4, decaimiento 0.999")
    lr, p, l = a2[0]
    p, l = np.array(p), np.array(l)
    ok = np.isfinite(l)
    a.plot(p[ok], l[ok], color=c_nan, ls=":", lw=1.4, label="1e-4 constante")
    p_nan = p[~ok][0]
    a.axvline(p_nan, color=c_nan, lw=0.8, ls="-", alpha=0.6)
    a.text(p_nan + 80, -25, "NaN desde\nel paso %d" % p_nan, color=c_nan, fontsize=6.5, va="top")
    lr, p, l = a2[1]
    a.plot(p, l, color=c_cte, ls="-", lw=1.4, label="5e-5 constante (final)")
    for v, col in ((v1, c_dec), (v2, c_cte)):
        a.plot([q["epoca"] for q in v], [q["perdida_valid"] for q in v], ls="none", marker="o", ms=4.5,
               mfc="white", mec=col, mew=1.2)
    a.plot([], [], ls="none", marker="o", ms=4.5, mfc="white", mec="#444444", label="validación (bloque sano)")
    a.set_xlabel("época (= paso de Adam)")
    a.set_ylabel("pérdida (−log-verosimilitud)")
    a.set_xlim(0, 8000)
    a.legend(loc="upper right", fontsize=6.3)
    fig.tight_layout()
    return fig


# ================================================================== j) corrientes
def f_corrientes(poster=False):
    d = C.real20()
    l2i, l2v = d[:, C.CANALES.index("L2Ia_FLT")], d[:, C.CANALES.index("L2Va_FLT")]
    l4i, l4v = d[:, C.CANALES.index("L4Ia_FLT")], d[:, C.CANALES.index("L4Va_FLT")]
    fig, ax = plt.subplots(1, 2, figsize=(16, 6.2) if poster else (C.MEDIA, 2.7),
                           gridspec_kw={"width_ratios": [1, 1.6]})
    a = ax[0]
    sel = np.random.RandomState(0).choice(len(d), 4000, replace=False)
    a.scatter(l2v[sel] * 1e-6 * 1e3, l2i[sel] * 1e3, s=(12 if poster else 2), color=C.COLOR["real"], alpha=0.5,
              lw=0, label="muestras (4000 al azar)")
    lim = np.array([-0.022, 0.022]) * 1e3
    a.plot(lim, lim, color="#c0392b", lw=(2.5 if poster else 0.9), ls="--", label="y = x")
    a.set_xlabel("L2Va · 10⁻⁶ (×10⁻³)")
    a.set_ylabel("L2Ia (×10⁻³)")
    a.set_aspect("equal")
    err = np.abs(l2i - l2v * 1e-6).max() / (l2i.max() - l2i.min())
    a.legend(loc="upper left", fontsize=(15 if poster else 6.5), markerscale=(2 if poster else 4))
    if not poster:
        a.text(0.97, 0.04, "error máx. / rango\n= %.1e" % err, transform=a.transAxes, ha="right", fontsize=6.5)
    a = ax[1]
    i0, i1 = 1500, 4600
    t = np.arange(i0, i1) / C.FS * 1e3
    # tramo donde L4Ia deja de ser L4Va*1e-6, medido sobre el CSV (|L4Ia - L4Va*1e-6| > 1e-6; igual con 1e-5..1e-3)
    dif = np.where(np.abs(l4i - l4v * 1e-6) > 1e-6)[0]
    t_ini, t_fin = int(dif.min()), int(dif.max())
    a.axvspan(t_ini / C.FS * 1e3, t_fin / C.FS * 1e3, color="#f0e6e6", lw=0, zorder=0,
              label="L4Ia ≠ L4Va · 10⁻⁶ (muestras %d–%d)" % (t_ini, t_fin))
    a.plot(t, l4i[i0:i1], color=C.COLOR["real"], lw=(2.5 if poster else 0.9), label="L4Ia")
    a.plot(t, l4v[i0:i1] * 1e-6, color="#c0392b", lw=(2.5 if poster else 0.9), ls="--", label="L4Va · 10⁻⁶")
    a.set_yscale("symlog", linthresh=0.02, linscale=2.5)
    a.set_yticks([-1e3, -1e1, -0.02, 0, 0.02, 1e1, 1e3])
    a.set_yticklabels(["−10³", "−10", "−0.02", "0", "0.02", "10", "10³"])
    a.set_xlabel("tiempo (ms)")
    a.set_ylabel("valor (unidades del CSV, escala symlog)")
    a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=(14 if poster else 6.5), ncol=3,
             handlelength=1.5, columnspacing=0.8)
    a.set_xlim(t[0], t[-1])
    fig.tight_layout()
    return fig


# ================================================================== k) PCA de 20 canales
def f_pca20():
    zc = np.load(str(C.RUNS / "candidata_s0" / "pmu_sintetico.npz"))
    nombres = [str(c) for c in zc["canales"]]
    w = zc["sintetico"][:, :, [nombres.index(c) for c in C.CANALES]].astype(np.float64)
    res = pca_ventanas(C.CANALES, [("cand", w)])
    pr, ps, pc, r, rc, var = res["cand"]
    fig, ax = plt.subplots(1, 3, figsize=(C.MEDIA, 2.6), sharex=True, sharey=True)
    for a, (k, p_, txt) in zip(ax, [("real", pr, "real"), ("cand", ps, "candidata s0: radio %.2f" % r),
                                    ("barajado", pc, "barajado: radio %.2f" % rc)]):
        if k != "real":
            a.scatter(pr[:, 0], pr[:, 1], s=2, color=C.COLOR["real"], alpha=0.25, lw=0)
        a.scatter(p_[:, 0], p_[:, 1], s=2, color=C.COLOR[k] if k != "barajado" else "#9a9a9a", alpha=0.45, lw=0)
        a.set_title(txt, fontsize=7.5)
        a.set_xlabel("CP1 (escala min–max)")
        a.set_aspect("equal", adjustable="box")
    ax[0].set_ylabel("CP2 (escala min–max)")
    fig.tight_layout()
    return fig, r, rc, var


# ================================================================== poster: mensaje principal
def f_mensaje_principal():
    desf = {f: C.por_semilla("BUS10", f, "desfase_Vb-Va_std") for f in ("cand", "fft")}
    fuera = {f: C.por_semilla("BUS10", f, "fuera_pct_%s", True) for f in ("cand", "fft")}
    # rugosidad ABSOLUTA (media |2.a dif.|, escala min-max, x 1e3), media de 3 fases por semilla (datos/ruido_absoluto.csv)
    ra = leer_csv(C.DATOS_INF / "ruido_absoluto.csv")
    rug = {f: [1e3 * np.mean([float(r["rug_abs_sint"]) for r in ra if r["grupo"] == "BUS10" and r["modelo"] == f and
                              int(r["semilla"]) == s]) for s in C.SEMILLAS] for f in ("cand", "fft")}
    rug_real = 1e3 * np.mean([float(r["rug_abs_real"]) for r in ra if r["grupo"] == "BUS10" and r["modelo"] == "cand"
                              and int(r["semilla"]) == 0])
    real = {"desf": C.por_semilla("BUS10", "real", "desfase_Vb-Va_std")[0], "fuera": 0.0, "rug": rug_real}
    fig, ax = plt.subplots(1, 3, figsize=(16, 6.4))
    pan = [("Desfase Vb−Va:\ndesviación (°)", desf, "desf", "%.0f°"),
           ("Valores fuera\nde [0, 1] (%)", fuera, "fuera", "%.1f %%"),
           ("Rugosidad absoluta\n(×10⁻³ del rango)", rug, "rug", "%.1f")]
    for a, (tit, d, k, fv) in zip(ax, pan):
        ms_ = {f: (np.mean(d[f]), np.std(d[f], ddof=1)) for f in ("cand", "fft")}
        top = max(m + s for m, s in ms_.values()) * 1.3
        a.set_ylim(0, top)
        for i, f in enumerate(("cand", "fft")):
            m, s = ms_[f]
            a.bar(i, m, 0.62, color=C.COLOR[f], zorder=2)
            a.errorbar(i, m, yerr=s, fmt="none", ecolor="#222222", elinewidth=2.5, capsize=7, zorder=3)
            a.text(i, m + s + 0.02 * top, fv % m, ha="center", va="bottom", fontsize=20, fontweight="bold")
        a.axhline(real[k], color=C.COLOR["real"], lw=3.5, zorder=4)
        a.text(1.42, real[k] + 0.04 * top, "real: " + (fv if k != "rug" else "%.2f") % real[k], va="bottom",
               fontsize=15, color=C.COLOR["real"])
        a.set_xticks([0, 1])
        a.set_xticklabels(["candidata\n(por canal)", "(b) DFT\npor fase"], fontsize=17)
        a.set_xlim(-0.55, 2.0)
        a.set_title(tit, fontsize=19)
        a.grid(axis="both", visible=False)
        a.set_yticks([])
        a.spines["left"].set_visible(False)
    fig.tight_layout(w_pad=3)
    return fig


# ================================================================== main
def main():
    global plt
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--solo", default="")
    ap.add_argument("--sin-poster", action="store_true")
    a = ap.parse_args()
    solo = set(x for x in a.solo.split(",") if x)
    hacer = lambda n: not solo or n in solo
    plt = C.estilo(poster=False)
    informe = [("F_pipeline", f_pipeline), ("F_ejemplo_ventanas", f_ejemplo_ventanas),
               ("F_resumen_grupos", f_resumen_grupos), ("F_desfases_bus10", f_desfases_bus10),
               ("F_pca_bus10", f_pca_bus10), ("F_ruido_espectro", f_ruido_espectro),
               ("F_ruido_posicion", f_ruido_posicion), ("F_pca_timegan", f_pca_timegan),
               ("F_hist_timegan", f_hist_timegan), ("F_convergencia", f_convergencia),
               ("F_corrientes", f_corrientes)]
    for n, fn in informe:
        if hacer(n):
            fig = fn()
            if fig is not None:
                C.guardar(fig, n, FIGS)
                plt.close(fig)
                print("figs/", n)
    if hacer("F_pca20_semana10"):
        fig, r, rc, var = f_pca20()
        C.guardar(fig, "F_pca20_semana10", FIGS)
        plt.close(fig)
        print("figs/ F_pca20_semana10: radio candidata %.4f, barajado %.4f, var 2 CP %.3f" % (r, rc, var.sum()))
    if hacer("F_secuencias") or hacer("F_falla_bus10"):
        import secuencias_falla_figs as sf
        for n, fn in (("F_secuencias", sf.f_secuencias), ("F_falla_bus10", sf.f_falla_bus10)):
            if hacer(n):
                fig = fn(plt)
                C.guardar(fig, n, FIGS)
                plt.close(fig)
                print("figs/", n)
    if a.sin_poster:
        return
    plt = C.estilo(poster=True)
    poster = [("P_ejemplo_ventanas", lambda: f_ejemplo_ventanas(True)),
              ("P_resumen_grupos", f_resumen_grupos_poster),
              ("P_desfases_bus10", lambda: f_desfases_bus10(True)),
              ("P_pca_timegan", lambda: f_pca_timegan(True)),
              ("P_corrientes", lambda: f_corrientes(True)),
              ("P_mensaje_principal", f_mensaje_principal)]
    for n, fn in poster:
        if hacer(n):
            fig = fn()
            C.guardar(fig, n, POSTER)
            plt.close(fig)
            print("figs_poster/", n)


if __name__ == "__main__":
    main()
