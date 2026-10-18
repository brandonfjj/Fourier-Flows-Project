#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
analisis_retos.py -- Tablas y figuras de los experimentos E1, E1b, E2, E3 (lanzar_retos.sh). Solo lectura y calculo.

Para cada experimento presente en results/retos/<EXP>/s<semilla>_<condicion>/ y para la linea base
(results/runs/, semillas 0, 1, 2; solo los 3 canales de prueba) calcula por canal y semilla:
  fuera_pct          % de valores sinteticos fuera de [min, max] REAL del canal
  rug_sint, rug_sr   media |segunda diferencia| (absoluta y sintetico/real)
  dlogesp_cruda      distancia log-espectral (decadas)
  dlogesp_sin_recta  igual, restando a cada ventana su recta de minimos cuadrados
  perdida_entren / perdida_valid  (solo corridas con --valid-bloque; en cada punto guardado)
Las metricas se calculan sobre el sintetico DESNORMALIZADO (unidades fisicas) y luego reescalado con el min-max
REAL del CSV, que es fijo: no depende de la normalizacion usada al entrenar (asi E2 es comparable).
Referencia real: todas las ventanas de 48 con paso 1 (como validar_salida.py y metricas_semillas.py).

Regla de decision: una condicion tiene "efecto" en una metrica y canal si |media_cond - media_base| > desv_base
(desviacion entre las 3 semillas de la linea base, ddof=1). Descriptivo (n = 3), no una prueba estadistica.
Salidas: results/retos/analisis/tabla_<EXP>.csv, figs/<EXP>_*.png, reporte.txt
"""
import argparse
import csv
import glob
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experimentos"))
import graficas_comparacion as gc  # noqa: E402
import metricas_semillas as ms  # noqa: E402

CH3 = ["BUS10Va", "BUS10Vc", "L4Ia_FLT"]
METRICAS = ["fuera_pct", "rug_sint", "rug_sr", "dlogesp_cruda", "dlogesp_sin_recta"]
COLORES = {"BUS10Va": "#2a78d6", "BUS10Vc": "#eb6834", "L4Ia_FLT": "#1baf7a"}  # orden fijo por canal
F = ms.F
_rep = []


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    _rep.append(s)


class Referencia(object):
    def __init__(self):
        datos, _ = gc.cargar_real(str(ROOT / "data" / "PMU_AlexyDonald2.csv"))
        self.mn, self.mx = datos.min(axis=0), datos.max(axis=0)
        norm = gc.normalizar(datos, self.mn, self.mx)
        self.wr = F["ventanas_todas"](norm)
        self.wr_dt = F["quitar_recta"](self.wr)
        self.rug_r = F["rug"](self.wr)

    def metricas(self, sint_fis, canales):
        """sint_fis: (N, 48, c) en unidades fisicas -> {canal: {metrica: valor}}"""
        j = [gc.CANALES.index(c) for c in canales]
        s = gc.normalizar(sint_fis, self.mn[j], self.mx[j])
        rug_s = F["rug"](s)
        out = {}
        dc = F["dist_logesp"](self.wr[:, :, j], s)
        dd = F["dist_logesp"](self.wr_dt[:, :, j], F["quitar_recta"](s))
        fu = F["fuera01"](s)
        for k, c in enumerate(canales):
            out[c] = {"fuera_pct": fu[k], "rug_sint": rug_s[k], "rug_sr": rug_s[k] / self.rug_r[j[k]],
                      "dlogesp_cruda": dc[k], "dlogesp_sin_recta": dd[k]}
        return out


def cargar(ruta):
    z = np.load(ruta)
    canales = [str(c) for c in z["canales"]]
    usar = [c for c in CH3 if c in canales]
    return z["sintetico"][:, :, [canales.index(c) for c in usar]], usar, json.loads(str(z["config"]))


def perdidas_registro(dir_corrida):
    """{(canal, epoca): (entren, valid)} desde la meta de los checkpoints por canal."""
    out = {}
    for ruta in glob.glob(os.path.join(dir_corrida, "pmu_sintetico_canales", "canal_*.npz")):
        meta = json.loads(str(np.load(ruta)["meta"]))
        for r in meta.get("registro_puntos", []):
            out[(meta["nombre"], r["epoca"])] = (r["perdida_entren"], r["perdida_valid"])
    return out


def estad(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan"), 0
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else float("nan"), len(v)


def linea_base(ref):
    """{canal: {metrica: [s0, s1, s2]}} de las corridas base."""
    base = {}
    for _, d in ms.CORRIDAS:
        s, can, _ = cargar(str(ROOT / "results" / "runs" / d / "pmu_sintetico.npz"))
        for c, m in ref.metricas(s, can).items():
            for n, v in m.items():
                base.setdefault(c, {}).setdefault(n, []).append(v)
    return base


def recoger(ref, dir_exp):
    """filas: dict(cond, semilla, epoca, canal, metricas..., perdidas)"""
    filas = []
    for dir_c in sorted(glob.glob(os.path.join(dir_exp, "s*_*"))):
        m = re.match(r"s(\d+)_(.+)$", os.path.basename(dir_c))
        if not m or not os.path.exists(os.path.join(dir_c, "pmu_sintetico.npz")):
            continue
        sem, cond = int(m.group(1)), m.group(2)
        perd = perdidas_registro(dir_c)
        for ruta in sorted(glob.glob(os.path.join(dir_c, "pmu_sintetico*.npz"))):
            s, can, cfg = cargar(ruta)
            ep = cfg.get("epoca_punto", cfg["epocas"])
            for c, met in ref.metricas(s, can).items():
                pe, pv = perd.get((c, ep), (None, None))
                filas.append(dict(met, cond=cond, semilla=sem, epoca=ep, canal=c,
                                  perdida_entren=pe, perdida_valid=pv,
                                  no_finitos=int(np.sum(~np.isfinite(s[:, :, can.index(c)])))))
    return filas


def tabla(exp, filas, base, out):
    grupos = sorted({(f["cond"], f["epoca"]) for f in filas}, key=lambda t: (t[0], t[1]))
    cab = ["condicion", "epoca", "canal", "metrica", "n", "media", "desv", "base_media", "base_desv",
           "diferencia", "efecto"]
    filas_t = []
    for cond, ep in grupos:
        for c in CH3:
            sel = [f for f in filas if f["cond"] == cond and f["epoca"] == ep and f["canal"] == c]
            if not sel:
                continue
            for n in METRICAS + ["perdida_entren", "perdida_valid"]:
                m, d, k = estad([f[n] for f in sel])
                if k == 0:
                    continue
                bm, bd, _ = estad(base[c][n]) if n in base[c] else (float("nan"), float("nan"), 0)
                dif = m - bm
                ef = "" if not np.isfinite(bm) else ("si" if abs(dif) > bd else "no")
                filas_t.append([cond, ep, c, n, k, m, d, bm, bd, dif, ef])
    with open(str(out / ("tabla_%s.csv" % exp)), "w", newline="") as f:
        f.write("# media +- desv entre semillas (ddof=1). base = results/runs semillas 0-2 (paso 5, min-max, 2000 ep). "
                "efecto = |diferencia| > base_desv.\n")
        w = csv.writer(f)
        w.writerow(cab)
        w.writerows(filas_t)
    p("\n[%s] %-14s %6s %-9s %-18s %2s %11s %10s | %11s %10s | %s" % (
        exp, "condicion", "epoca", "canal", "metrica", "n", "media", "desv", "base", "desv_b", "efecto"))
    for r in filas_t:
        p("[%s] %-14s %6d %-9s %-18s %2d %11.4g %10.3g | %11.4g %10.3g | %s" % tuple([exp] + r[:9] + [r[10]]))
    return filas_t


def figura_e1(exp, filas_t, base, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    paneles = ["fuera_pct", "rug_sr", "dlogesp_sin_recta", "perdida_entren", "perdida_valid"]
    titulos = {"fuera_pct": "% fuera del rango real", "rug_sr": "rugosidad sint./real",
               "dlogesp_sin_recta": "dist. log-espectral sin recta (dec.)",
               "perdida_entren": "perdida de entrenamiento", "perdida_valid": "perdida en bloque de validacion"}
    fig, ejes = plt.subplots(1, len(paneles), figsize=(4.2 * len(paneles), 3.6))
    for ax, n in zip(ejes, paneles):
        for c in CH3:
            sel = sorted([r for r in filas_t if r[2] == c and r[3] == n], key=lambda r: r[1])
            if not sel:
                continue
            x = [r[1] for r in sel]
            ax.errorbar(x, [r[5] for r in sel], yerr=[0 if not np.isfinite(r[6]) else r[6] for r in sel],
                        color=COLORES[c], lw=2, marker="o", ms=6, capsize=3, label=c)
            if n in base[c]:
                bm, bd, _ = estad(base[c][n])
                ax.axhspan(bm - bd, bm + bd, xmin=0, xmax=1, color=COLORES[c], alpha=0.12, lw=0)
                ax.axhline(bm, color=COLORES[c], lw=1, ls="--")
        ax.set_title(titulos[n], fontsize=9)
        ax.set_xlabel("epocas")
        ax.grid(alpha=0.25)
    ejes[0].legend(fontsize=8, frameon=False)
    fig.suptitle("%s: media +- desv entre semillas; franja y linea discontinua = linea base (2000 ep., paso 5)" % exp,
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(str(out / "figs" / ("%s_vs_epocas.png" % exp)), dpi=130)
    plt.close(fig)


def figura_barras(exp, filas_t, base, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    conds = sorted({r[0] for r in filas_t})
    variantes = ["base"] + conds
    paneles = ["fuera_pct", "rug_sr", "dlogesp_cruda", "dlogesp_sin_recta"]
    fig, ejes = plt.subplots(1, len(paneles), figsize=(4.2 * len(paneles), 3.6))
    ancho = 0.8 / len(variantes)
    for ax, n in zip(ejes, paneles):
        for iv, v in enumerate(variantes):
            for ic, c in enumerate(CH3):
                if v == "base":
                    m, d, _ = estad(base[c][n])
                else:
                    sel = [r for r in filas_t if r[0] == v and r[2] == c and r[3] == n]
                    if not sel:
                        continue
                    m, d = sel[-1][5], sel[-1][6]
                ax.bar(ic + (iv - (len(variantes) - 1) / 2.0) * ancho, m, ancho * 0.92,
                       yerr=d if np.isfinite(d) else 0, capsize=2, color=COLORES[c],
                       alpha=0.35 + 0.65 * iv / max(len(variantes) - 1, 1), edgecolor="white", linewidth=1,
                       label=v if ic == 0 else None)
        ax.set_xticks(range(len(CH3)))
        ax.set_xticklabels(CH3, fontsize=8)
        ax.set_title(n, fontsize=9)
        ax.grid(alpha=0.25, axis="y")
    ejes[0].legend(fontsize=8, frameon=False, title="variante (tono mas claro = base)")
    fig.suptitle("%s: media +- desv entre semillas por canal y variante" % exp, fontsize=9)
    fig.tight_layout()
    fig.savefig(str(out / "figs" / ("%s_barras.png" % exp)), dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raiz", default=str(ROOT / "results" / "retos"), help="Carpeta con E1/, E2/, ...")
    ap.add_argument("--salida", default=None, help="Por defecto <raiz>/analisis")
    a = ap.parse_args()
    out = Path(a.salida or os.path.join(a.raiz, "analisis"))
    (out / "figs").mkdir(parents=True, exist_ok=True)

    ref = Referencia()
    base = linea_base(ref)
    p("Linea base (3 canales, semillas 0-2): media +- desv")
    for c in CH3:
        p("  %-9s " % c + "  ".join("%s %.4g+-%.2g" % (n, np.mean(base[c][n]), np.std(base[c][n], ddof=1))
                                    for n in METRICAS))
    hechos = 0
    for exp in ("E1", "E1b", "E2", "E3"):
        d = os.path.join(a.raiz, exp)
        if not os.path.isdir(d):
            p("\n[%s] sin corridas en %s" % (exp, d))
            continue
        filas = recoger(ref, d)
        if not filas:
            p("\n[%s] carpeta sin salidas terminadas" % exp)
            continue
        malos = sorted({(f["cond"], f["semilla"], f["epoca"], f["canal"]) for f in filas if f["no_finitos"]})
        if malos:
            p("[%s] AVISO: valores no finitos en %s" % (exp, malos))
        ft = tabla(exp, filas, base, out)
        if exp.startswith("E1"):
            figura_e1(exp, ft, base, out)
        else:
            figura_barras(exp, ft, base, out)
        hechos += 1
    with open(str(out / "reporte.txt"), "w") as f:
        f.write("\n".join(_rep) + "\n")
    p("\nExperimentos analizados: %d. Salida en %s" % (hechos, out))


if __name__ == "__main__":
    main()
