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
Ademas:
  pareadas_<EXP>.csv (E1, E1b): por semilla y canal, (metrica en 4000) - (en 2000) y (8000) - (2000) de la MISMA
                                corrida; media +- desv sobre semillas y si las 3 semillas tienen el mismo signo
  E1_vs_E1b.csv                 por punto (2000, 4000, 8000): E1 y E1b lado a lado (solo cambia gamma) y la
                                diferencia pareada por semilla (E1b - E1)
  comparable = "no comparable" si alguna corrida usada (o la linea base de ese canal) activo la guardia de NaN
               (intentos >= 2 o lr_usado distinta de la lr inicial). intentos empieza en 1 (= sin reintento).
               Excepcion: si TODAS las corridas de una condicion usaron la guardia y terminaron con los mismos
               intentos y la misma lr, la condicion es homogenea (el reintento reinicia el modelo desde cero con la
               misma semilla) y se reporta con su etiqueta real, p. ej. "si (E1b: tasa constante 5e-05)".
Salidas: results/retos/analisis/{tabla_<EXP>,pareadas_<EXP>,E1_vs_E1b}.csv, figs/<EXP>_*.png,
         figs/E1_vs_E1b_perdida.png, reporte.txt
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


def uso_guardia(cfg, canal):
    """True si el canal se reentreno por NaN (intentos >= 2) o termino con una lr distinta de la inicial."""
    m = cfg["por_canal"][canal]
    return int(m.get("intentos", 1)) >= 2 or not np.isclose(float(m["lr_usado"]), float(cfg["lr_inicial"]))


def marca(sel_flags, etiquetas=()):
    if any(sel_flags):
        return "no comparable"
    et = sorted({e for e in etiquetas if e})
    return "si (%s)" % "; ".join(et) if et else "si"


def etiqueta_condicion(cfg, lr):
    g = float(cfg.get("opciones_retos", {}).get("gamma", 0.999))
    return "tasa constante %g" % lr if g == 1.0 else "tasa inicial %g, decaimiento %g por paso" % (lr, g)


def homologar(exp, filas):
    """Condiciones donde TODAS las corridas usaron la guardia con el mismo resultado (intentos, lr_usado):
    se quitan de 'no comparable' y se etiquetan con la condicion que corrio de verdad. Si alguna difiere, nada cambia."""
    for cond in sorted({f["cond"] for f in filas}):
        sel = [f for f in filas if f["cond"] == cond]
        if not all(f["guardia"] for f in sel):
            continue
        res = {(f["intentos"], f["lr_usado"]) for f in sel}
        if len(res) != 1:
            p("[%s] %s: guardia con resultados distintos %s; se mantiene 'no comparable'" % (exp, cond, sorted(res)))
            continue
        for f in sel:
            f["guardia"] = False
            f["etiqueta"] = "%s: %s" % (exp, f["etiqueta_real"])
        p("[%s] %s: las %d corridas x canal usaron la guardia con el mismo resultado (intentos %d, lr %g); "
          "se reporta como '%s'" % (exp, cond, len({(f["semilla"], f["canal"]) for f in sel}), list(res)[0][0],
                                   list(res)[0][1], sel[0]["etiqueta_real"]))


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
        s, can, cfg = cargar(str(ROOT / "results" / "runs" / d / "pmu_sintetico.npz"))
        for c, m in ref.metricas(s, can).items():
            for n, v in m.items():
                base.setdefault(c, {}).setdefault(n, []).append(v)
            base[c].setdefault("_guardia", []).append(uso_guardia(cfg, c))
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
        _, can_f, cfg_f = cargar(os.path.join(dir_c, "pmu_sintetico.npz"))   # la guardia se juzga por corrida
        guardia_c = {c: uso_guardia(cfg_f, c) for c in can_f}
        pc = cfg_f["por_canal"]
        for ruta in sorted(glob.glob(os.path.join(dir_c, "pmu_sintetico*.npz"))):
            s, can, cfg = cargar(ruta)
            ep = cfg.get("epoca_punto", cfg["epocas"])
            for c, met in ref.metricas(s, can).items():
                pe, pv = perd.get((c, ep), (None, None))
                filas.append(dict(met, cond=cond, semilla=sem, epoca=ep, canal=c,
                                  perdida_entren=pe, perdida_valid=pv, guardia=guardia_c[c],
                                  intentos=int(pc[c].get("intentos", 1)), lr_usado=float(pc[c]["lr_usado"]),
                                  etiqueta=None, etiqueta_real=etiqueta_condicion(cfg_f, float(pc[c]["lr_usado"])),
                                  no_finitos=int(np.sum(~np.isfinite(s[:, :, can.index(c)])))))
    return filas


def tabla(exp, filas, base, out):
    grupos = sorted({(f["cond"], f["epoca"]) for f in filas}, key=lambda t: (t[0], t[1]))
    cab = ["condicion", "epoca", "canal", "metrica", "n", "media", "desv", "base_media", "base_desv",
           "diferencia", "efecto", "comparable"]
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
                filas_t.append([cond, ep, c, n, k, m, d, bm, bd, dif, ef,
                                marca([f["guardia"] for f in sel] + base[c]["_guardia"], [f["etiqueta"] for f in sel])])
    with open(str(out / ("tabla_%s.csv" % exp)), "w", newline="") as f:
        f.write("# media +- desv entre semillas (ddof=1). base = results/runs semillas 0-2 (paso 5, min-max, 2000 ep). "
                "efecto = |diferencia| > base_desv.\n")
        w = csv.writer(f)
        w.writerow(cab)
        w.writerows(filas_t)
    p("\n[%s] %-14s %6s %-9s %-18s %2s %11s %10s | %11s %10s | %-6s %s" % (
        exp, "condicion", "epoca", "canal", "metrica", "n", "media", "desv", "base", "desv_b", "efecto", "comparable"))
    for r in filas_t:
        p("[%s] %-14s %6d %-9s %-18s %2d %11.4g %10.3g | %11.4g %10.3g | %-6s %s" % tuple([exp] + r[:9] + r[10:]))
    return filas_t


def mismo_signo(v):
    if len(v) < 3:
        return "n<3"
    return "si" if (all(x > 0 for x in v) or all(x < 0 for x in v)) else "no"


def pareadas(exp, filas, out):
    """(metrica en epoca k) - (metrica en la primera epoca guardada) dentro de la misma corrida, por semilla."""
    cab = ["condicion", "canal", "metrica", "comparacion", "n", "media", "desv", "mismo_signo", "por_semilla",
           "comparable"]
    filas_p = []
    for cond in sorted({f["cond"] for f in filas}):
        eps = sorted({f["epoca"] for f in filas if f["cond"] == cond})
        if len(eps) < 2:
            continue
        e0 = eps[0]
        for c in CH3:
            for n in METRICAS + ["perdida_entren", "perdida_valid"]:
                for ek in eps[1:]:
                    difs, sems, flags, ets = [], [], [], []
                    for sem in sorted({f["semilla"] for f in filas if f["cond"] == cond}):
                        a = [f for f in filas if f["cond"] == cond and f["semilla"] == sem and f["canal"] == c
                             and f["epoca"] == e0]
                        b = [f for f in filas if f["cond"] == cond and f["semilla"] == sem and f["canal"] == c
                             and f["epoca"] == ek]
                        if a and b and a[0][n] is not None and b[0][n] is not None:
                            difs.append(b[0][n] - a[0][n])
                            sems.append("s%d:%+.4g" % (sem, difs[-1]))
                            flags += [a[0]["guardia"], b[0]["guardia"]]
                            ets += [a[0]["etiqueta"], b[0]["etiqueta"]]
                    if not difs:
                        continue
                    m, d, k = estad(difs)
                    filas_p.append([cond, c, n, "%d-%d" % (ek, e0), k, m, d, mismo_signo(difs), " ".join(sems),
                                    marca(flags, ets)])
    with open(str(out / ("pareadas_%s.csv" % exp)), "w", newline="") as f:
        f.write("# diferencia pareada dentro de la misma corrida (misma semilla y canal); media +- desv sobre semillas\n")
        w = csv.writer(f)
        w.writerow(cab)
        w.writerows(filas_p)
    p("\n[%s pareadas] %-12s %-9s %-18s %-10s %2s %11s %10s %6s %s" % (
        exp, "condicion", "canal", "metrica", "comparac.", "n", "media", "desv", "signo", "comparable"))
    for r in filas_p:
        p("[%s pareadas] %-12s %-9s %-18s %-10s %2d %+11.4g %10.3g %6s %s" % tuple([exp] + r[:8] + r[9:]))


def e1_vs_e1b(f1, f1b, out):
    """E1 y E1b por punto; solo cambia gamma. Diferencia pareada por semilla: E1b - E1."""
    cab = ["epoca", "canal", "metrica", "E1_media", "E1_desv", "E1b_media", "E1b_desv", "dif_medias",
           "dif_pareada_media", "dif_pareada_desv", "n_pares", "mismo_signo", "comparable"]
    filas_x = []
    for ep in sorted({f["epoca"] for f in f1} & {f["epoca"] for f in f1b}):
        for c in CH3:
            for n in METRICAS + ["perdida_entren", "perdida_valid"]:
                a = {f["semilla"]: f for f in f1 if f["epoca"] == ep and f["canal"] == c and f[n] is not None}
                b = {f["semilla"]: f for f in f1b if f["epoca"] == ep and f["canal"] == c and f[n] is not None}
                if not a or not b:
                    continue
                ma, da, _ = estad([x[n] for x in a.values()])
                mb, db, _ = estad([x[n] for x in b.values()])
                comunes = sorted(set(a) & set(b))
                difs = [b[s][n] - a[s][n] for s in comunes]
                mp, dp, k = estad(difs)
                todas = list(a.values()) + list(b.values())
                filas_x.append([ep, c, n, ma, da, mb, db, mb - ma, mp, dp, k, mismo_signo(difs),
                                marca([x["guardia"] for x in todas], [x["etiqueta"] for x in todas])])
    with open(str(out / "E1_vs_E1b.csv"), "w", newline="") as f:
        f.write("# E1 (gamma 0.999) vs E1b (gamma 1.0); dif = E1b - E1; pareada = misma semilla\n")
        w = csv.writer(f)
        w.writerow(cab)
        w.writerows(filas_x)
    p("\n[E1 vs E1b] %6s %-9s %-18s %11s %11s %11s %11s %6s %s" % (
        "epoca", "canal", "metrica", "E1", "E1b", "dif_par", "desv_par", "signo", "comparable"))
    for r in filas_x:
        p("[E1 vs E1b] %6d %-9s %-18s %11.4g %11.4g %+11.4g %11.3g %6s %s" % (
            r[0], r[1], r[2], r[3], r[5], r[8], r[9], r[11], r[12]))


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


def curvas_perdida(dir_exp, cada=100):
    """{canal: (pasos, entren (semillas, pasos), {epoca: [valid por semilla]})} desde los checkpoints por canal.
    'perdidas' guarda la perdida de entrenamiento de cada paso del intento que se uso; se toma una cada `cada`."""
    out = {}
    for dir_c in sorted(glob.glob(os.path.join(dir_exp, "s*_*"))):
        for ruta in glob.glob(os.path.join(dir_c, "pmu_sintetico_canales", "canal_*.npz")):
            z = np.load(ruta)
            meta = json.loads(str(z["meta"]))
            if "perdidas" not in z.files:
                continue
            per = z["perdidas"]
            pasos = sorted(set(range(0, len(per), cada)) | {len(per) - 1})
            d = out.setdefault(meta["nombre"], [pasos, [], {}])
            d[1].append(per[pasos])
            for r in meta.get("registro_puntos", []):
                if r["perdida_valid"] is not None:
                    d[2].setdefault(r["epoca"], []).append(r["perdida_valid"])
    return out


def figura_perdida_e1_e1b(raiz, filas1b, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    et = sorted({f["etiqueta"] or f["etiqueta_real"] for f in filas1b})
    variantes = [("E1", "E1: tasa 1e-4, decaimiento 0.999 por paso", "#2a78d6"),
                 ("E1b", "E1b: " + "; ".join(e.replace("E1b: ", "") for e in et), "#eb6834")]
    curvas = {v: curvas_perdida(os.path.join(raiz, v)) for v, _, _ in variantes}
    fig, ejes = plt.subplots(1, len(CH3), figsize=(5.2 * len(CH3), 4.0))
    for ax, c in zip(ejes, CH3):
        for v, etq, col in variantes:
            if c not in curvas[v]:
                continue
            pasos, tr, va = curvas[v][c]
            tr = np.asarray(tr)
            m, d = tr.mean(axis=0), tr.std(axis=0, ddof=1) if len(tr) > 1 else np.zeros(tr.shape[1])
            ax.plot(pasos, m, color=col, lw=2, label="%s, entrenamiento (n=%d)" % (etq, len(tr)))
            ax.fill_between(pasos, m - d, m + d, color=col, alpha=0.18, lw=0)
            eps = sorted(va)
            vm = [np.mean(va[e]) for e in eps]
            vd = [np.std(va[e], ddof=1) if len(va[e]) > 1 else 0 for e in eps]
            ax.errorbar(eps, vm, yerr=vd, color=col, ls="none", marker="o", ms=8, mfc="white", mew=2,
                        capsize=3, label="%s, validacion" % v)
        ax.set_title(c, fontsize=10)
        ax.set_xlabel("epocas (= actualizaciones)")
        ax.grid(alpha=0.25)
    ejes[0].set_ylabel("perdida (NLL media por ventana)")
    ejes[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Perdida contra epocas: media de 3 semillas, franja = +- desv. Entrenamiento cada 100 pasos; "
                 "validacion solo en 2000, 4000 y 8000 (unicos puntos registrados)", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(str(out / "figs" / "E1_vs_E1b_perdida.png"), dpi=130)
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
    if any(any(base[c]["_guardia"]) for c in CH3):
        p("AVISO: la linea base uso la guardia de NaN en %s" % [c for c in CH3 if any(base[c]["_guardia"])])
    hechos, por_exp = 0, {}
    for exp in ("E1", "E1b", "E2", "E2c", "E3"):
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
        homologar(exp, filas)
        guard = sorted({(f["cond"], f["semilla"], f["canal"]) for f in filas if f["guardia"]})
        if guard:
            p("[%s] AVISO: guardia de NaN usada (no comparable): %s" % (exp, guard))
        ft = tabla(exp, filas, base, out)
        if exp.startswith("E1"):
            pareadas(exp, filas, out)
            figura_e1(exp, ft, base, out)
        else:
            figura_barras(exp, ft, base, out)
        por_exp[exp] = filas
        hechos += 1
    if "E1" in por_exp and "E1b" in por_exp:
        e1_vs_e1b(por_exp["E1"], por_exp["E1b"], out)
        figura_perdida_e1_e1b(a.raiz, por_exp["E1b"], out)
    with open(str(out / "reporte.txt"), "w") as f:
        f.write("\n".join(_rep) + "\n")
    p("\nExperimentos analizados: %d. Salida en %s" % (hechos, out))


if __name__ == "__main__":
    main()
