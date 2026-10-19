#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
analisis_candidata.py -- Metricas de la corrida candidata (results/runs/candidata_s0/: 20 canales, semilla 0, tasa
constante 5e-5, 8000 epocas, paso 5) en sus puntos 2000, 4000 y 8000, frente a la linea base (semillas 0, 1, 2).
Solo lectura y calculo (no entrena).

El punto 2000 de la candidata NO es la linea base (otra tasa de aprendizaje): se reporta como su propio punto.
Comparaciones: (a) pareada contra la linea base s0 (misma semilla por canal); (b) contra media +- desv (ddof=1,
n = 3) de la linea base, como referencia de variacion.

Reutiliza, sin reescribirlas, las funciones de metricas_semillas.py (y por ella las de analisis_rep.py y
graficas_comparacion.py): ventanas_todas, rug, dist_logesp, quitar_recta, fuera01, pca_radios, desfases, fase_deg,
envolver. Distancia log-espectral: dist_logesp de analisis_rep.py (unidades normalizadas, igual que
metricas_semillas.py y analisis_retos.py). validar_salida.py usa unidades fisicas: difiere solo en el bin 0.
Nuevo en este script (no existia):
  - desv_sr: desviacion estandar sintetica / real del canal (sobre todos los valores de las ventanas).
  - desfase Vb-Va y Vc-Va: ademas de la desviacion estandar (ms.desfases), media circular y longitud resultante R
    del sintetico (R = 1: desfase fijo; R = 0: desfase uniforme, cuya desviacion estandar seria 180/sqrt(3) = 103.9).
  - identidades fisicas, en unidades fisicas, con las 7 senales derivadas generadas por el modelo:
      e = derivada - f(fuentes);  err_pct_rango = 100 * media|e| / (max - min real de la derivada)
                                  err_rms_sobre_std = rms(e) / desviacion real de la derivada
    Real (mismas formulas sobre el CSV) como referencia.
Salidas en results/candidata/:
  por_canal.csv       una fila por (conjunto, canal): fuera_pct, rug_real, rug_sint, rug_sr, dlogesp_cruda,
                      dlogesp_sin_recta, desv_sr
  identidades.csv     una fila por (conjunto, identidad), mas la fila real
  escalares.csv       PCA, desfases y promedios por conjunto
  tabla_principal.csv / .md   filas = metricas, columnas = base s0 | base media +- desv | candidata 2000 | 4000 | 8000
  fuera_12.csv        fuera de rango por canal de las 12 independientes sin L4Ia y su promedio, con el signo del
                      cambio base s0 -> candidata 8000
  distribucion_l4.csv L4Ia y L4In (real, base s0, candidata 8000): mediana, percentiles 1/5/25/75/95/99 (unidades del
                      archivo), % de valores a menos de 1 % del rango real de 0 y de la mediana real, Wasserstein-1
                      contra el real dividido por el rango real, y diversidad entre ventanas: desviacion de la media
                      por ventana / rango, % de ventanas con media a menos de 1 % del rango de la mediana de esas
                      medias, numero de niveles distintos de la media por ventana (redondeada a 0.1 % del rango) y
                      desviacion media dentro de cada ventana / rango
  figs/hist_L4.png    histograma superpuesto (real / base s0 / candidata 8000) de L4Ia y L4In
  reporte.txt
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experimentos"))
import graficas_comparacion as gc  # noqa: E402
import metricas_semillas as ms  # noqa: E402

F = ms.F
CANALES = gc.CANALES
INDEP13 = ms.INDEP13
INDEP12 = [c for c in INDEP13 if c != "L4Ia_FLT"]
CAND = ROOT / "results" / "runs" / "candidata_s0"
OUT = ROOT / "results" / "candidata"
CONJUNTOS = ([("base_s%d" % i, ROOT / "results" / "runs" / d / "pmu_sintetico.npz")
              for i, (_, d) in enumerate(ms.CORRIDAS)] +
             [("cand_2000", CAND / "pmu_sintetico_e2000.npz"),
              ("cand_4000", CAND / "pmu_sintetico_e4000.npz"),
              ("cand_8000", CAND / "pmu_sintetico.npz")])
# derivada -> [(coeficiente, fuente), ...]
IDENTIDADES = [("L2Ia_FLT", [(1e-6, "L2Va_FLT")]), ("L2Ib_FLT", [(1e-6, "L2Vb_FLT")]),
               ("L2Ic_FLT", [(1e-6, "L2Vc_FLT")]), ("L4Ib_FLT", [(1e-6, "L4Vb_FLT")]),
               ("L4Ic_FLT", [(1e-6, "L4Vc_FLT")]),
               ("L2In_FLT", [(1.0, "L2Ia_FLT"), (1.0, "L2Ib_FLT"), (1.0, "L2Ic_FLT")]),
               ("L4In_FLT", [(1.0, "L4Ia_FLT"), (1.0, "L4Ib_FLT"), (1.0, "L4Ic_FLT")])]
METRICAS_C = ["fuera_pct", "rug_real", "rug_sint", "rug_sr", "dlogesp_cruda", "dlogesp_sin_recta", "desv_sr"]
_rep = []


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    _rep.append(s)


def error_identidad(x, idx, rango, std_real):
    """x: (..., C) en unidades fisicas -> {derivada: (err_pct_rango, err_rms_sobre_std)}"""
    out = {}
    for d, fuentes in IDENTIDADES:
        e = x[..., idx[d]] - sum(k * x[..., idx[f]] for k, f in fuentes)
        out[d] = (100.0 * float(np.mean(np.abs(e))) / rango[idx[d]],
                  float(np.sqrt(np.mean(e ** 2))) / std_real[idx[d]])
    return out


def desfase_media_R(ws, j, ref):
    """Media circular (envuelta alrededor de la media real) y longitud resultante del desfase sintetico."""
    ds = ms.fase_deg(ws[:, :, j]) - ms.fase_deg(ws[:, :, 0])
    z = np.mean(np.exp(1j * np.radians(ds)))
    return float(ms.envolver(np.degrees(np.angle(z)), ref)), float(np.abs(z))


def fuera_12(filas_c):
    """Fuera de rango por canal de las 12 independientes sin L4Ia: base s0, base media +- desv, candidata."""
    k5 = ["base_s0", "base_s1", "base_s2", "cand_2000", "cand_4000", "cand_8000"]
    col = 2 + METRICAS_C.index("fuera_pct")
    v = {(r[0], r[1]): r[col] for r in filas_c}
    cab = ["canal", "base_s0", "base_media", "base_desv", "cand_2000", "cand_4000", "cand_8000",
           "cand_8000_menos_base_s0"]
    filas = []
    for c in INDEP12 + ["PROMEDIO12"]:
        x = ({k: np.mean([v[(k, cc)] for cc in INDEP12]) for k in k5} if c == "PROMEDIO12"
             else {k: v[(k, c)] for k in k5})
        b = [x["base_s0"], x["base_s1"], x["base_s2"]]
        filas.append([c, x["base_s0"], np.mean(b), np.std(b, ddof=1), x["cand_2000"], x["cand_4000"],
                      x["cand_8000"], x["cand_8000"] - x["base_s0"]])
    with open(str(OUT / "fuera_12.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cab)
        w.writerows(filas)
    p("\nFuera de rango (%), 12 independientes sin L4Ia [medido]:")
    p("  %-10s %8s %16s %9s %9s %9s %9s" % ("canal", "base s0", "base media+-desv", "c2000", "c4000", "c8000",
                                             "8000-s0"))
    for r in filas:
        p("  %-10s %8.2f %9.2f +- %4.2f %9.2f %9.2f %9.2f %+9.2f" % tuple(r))
    d = np.array([r[7] for r in filas[:-1]])
    p("  base s0 -> candidata 8000: suben %d, bajan %d, iguales %d (de 12)" % ((d > 0).sum(), (d < 0).sum(),
                                                                            (d == 0).sum()))
    pr = filas[-1]
    p("  promedio: cambio %+.2f; desv entre semillas de la base %.2f; cand 8000 - base media = %+.2f"
      % (pr[7], pr[3], pr[6] - pr[2]))


def distribucion_l4(datos, mn, mx):
    """Distribucion de valores de L4Ia y L4In y diversidad entre ventanas (real, base s0, candidata 8000)."""
    from scipy.stats import wasserstein_distance
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    conj = [("real", None), ("base_s0", CONJUNTOS[0][1]), ("cand_8000", CONJUNTOS[5][1])]
    canales = ["L4Ia_FLT", "L4In_FLT"]
    idx48 = np.arange(48)[None, :] + np.arange(datos.shape[0] - 47)[:, None]
    ventanas = {}
    for k, ruta in conj:
        if ruta is None:
            ventanas[k] = {c: datos[:, CANALES.index(c)][idx48] for c in canales}
        else:
            z = np.load(str(ruta))
            ventanas[k] = {c: z["sintetico"][:, :, CANALES.index(c)].copy() for c in canales}
    cab = ["canal", "conjunto", "mediana", "p1", "p5", "p25", "p75", "p95", "p99", "pct_cerca_de_0", "pct_cerca_de_mediana_real",
           "w1_sobre_rango", "desv_media_ventana_sobre_rango", "pct_ventanas_media_cerca_mediana",
           "niveles_media_ventana_0p1pct", "desv_dentro_ventana_sobre_rango"]
    filas = []
    for c in canales:
        j = CANALES.index(c)
        rango = mx[j] - mn[j]
        real = ventanas["real"][c].ravel()
        med_real = np.median(real)
        for k, _ in conj:
            w = ventanas[k][c]
            x = w.ravel()
            m = w.mean(axis=1)
            q = np.percentile(x, [50, 1, 5, 25, 75, 95, 99])
            filas.append([c, k] + list(q) + [
                100.0 * np.mean(np.abs(x) < 0.01 * rango),
                100.0 * np.mean(np.abs(x - med_real) < 0.01 * rango),
                wasserstein_distance(x, real) / rango,
                m.std() / rango,
                100.0 * np.mean(np.abs(m - np.median(m)) < 0.01 * rango),
                len(np.unique(np.round(m / rango, 3))),
                w.std(axis=1).mean() / rango])
    with open(str(OUT / "distribucion_l4.csv"), "w", newline="") as f:
        f.write("# Unidades del archivo para mediana y percentiles; el resto relativo al rango real del canal "
                "(max - min, falla incluida). Real: todas las ventanas de 48 con paso 1.\n")
        w = csv.writer(f)
        w.writerow(cab)
        w.writerows(filas)
    p("\nDistribucion de L4Ia y L4In [medido] (mediana y percentiles en unidades del archivo):")
    p("  %-9s %-9s %8s %8s %8s %8s %8s %8s %8s | %6s %6s | %7s | %8s %6s %6s %8s" % (
        "canal", "conjunto", "mediana", "p1", "p5", "p25", "p75", "p95", "p99", "%~0", "%~med", "W1/rng", "dmV/rng", "%vMed",
        "nivel", "dV/rng"))
    for r in filas:
        p("  %-9s %-9s %8.3g %8.3g %8.3g %8.3g %8.3g %8.3g %8.3g | %6.1f %6.1f | %7.4f | %8.4f %6.1f %6d %8.5f" % tuple(r))
    p("  %~0: valores a < 1 % del rango de 0; %~med: de la mediana real; dmV: desv de la media por ventana; "
      "%vMed: ventanas con media a < 1 % del rango de la mediana de las medias; nivel: niveles distintos de la "
      "media por ventana a 0.1 % del rango; dV: desv dentro de la ventana (media)")

    colores = {"real": "#1f1f1e", "base_s0": "#eb6834", "cand_8000": "#2a78d6"}
    nombres = {"real": "Real", "base_s0": "Línea base s0", "cand_8000": "Candidata 8000"}
    fig, ejes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, c in zip(ejes, canales):
        j = CANALES.index(c)
        rango = mx[j] - mn[j]
        lo, hi = mn[j] - 0.5 * rango, mx[j] + 0.5 * rango
        bordes = np.linspace(lo, hi, 161)
        for k, _ in conj:
            x = ventanas[k][c].ravel()
            fuera_vista = 100.0 * np.mean((x < lo) | (x > hi))
            ax.hist(np.clip(x, lo, hi), bins=bordes, histtype="step", lw=2, color=colores[k],
                    weights=np.full(len(x), 100.0 / len(x)),
                    label="%s (%.1f %% fuera de la vista, en los extremos)" % (nombres[k], fuera_vista))
        for v in (mn[j], mx[j]):
            ax.axvline(v, color="#5f5e58", ls="--", lw=1.2)
        ax.set_yscale("log")
        ax.set_title(c.replace("_FLT", ""), loc="left")
        ax.set_xlabel("Valor (unidades del archivo); punteadas: mín. y máx. reales\n(los valores fuera de la vista se acumulan en los bordes)")
        ax.set_ylabel("% de los valores (escala log)")
    h, l = ejes[0].get_legend_handles_labels()
    fig.legend(h, [x.split(" (")[0] for x in l], loc="lower center", ncol=3, frameon=False, fontsize=11)
    for ax, c in zip(ejes, canales):
        ax.text(0.99, 0.98, "\n".join(x.split(" (")[1].rstrip(")").replace("fuera de la vista, en los extremos",
                                                                             "fuera de la vista") + ": " +
                                      x.split(" (")[0] for x in ax.get_legend_handles_labels()[1]),
                transform=ax.transAxes, ha="right", va="top", fontsize=9, color="#5f5e58")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    (OUT / "figs").mkdir(parents=True, exist_ok=True)
    fig.savefig(str(OUT / "figs" / "hist_L4.png"), dpi=150)
    plt.close(fig)
    p("  Figura: results/candidata/figs/hist_L4.png")


def fmt(v):
    return "%.4g" % v


def main():
    datos, _ = gc.cargar_real(str(ROOT / "data" / "PMU_AlexyDonald2.csv"))
    mn, mx = datos.min(axis=0), datos.max(axis=0)
    rango = mx - mn
    idx = {c: i for i, c in enumerate(CANALES)}
    norm_real = gc.normalizar(datos, mn, mx)
    wr_all = F["ventanas_todas"](norm_real)
    rug_r = F["rug"](wr_all)
    std_r_norm = wr_all.std(axis=(0, 1))
    wr_dt = F["quitar_recta"](wr_all)
    std_fis = datos.std(axis=0)

    idx48 = np.arange(48)[None, :] + np.arange(datos.shape[0] - 47)[:, None]
    wr_fis = datos[:, :3][idx48]
    sana = np.ones(len(wr_fis), dtype=bool)
    sana[1500:4600] = False
    sana[10500:13800] = False
    ref_desf = {}
    for nombre, j in (("Vb-Va", 1), ("Vc-Va", 2)):
        dr = ms.fase_deg(wr_fis[:, :, j]) - ms.fase_deg(wr_fis[:, :, 0])
        ref_desf[nombre] = float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(dr))))))

    filas_c, filas_i, esc = [], [], {}
    e_real = error_identidad(datos, idx, rango, std_fis)
    for d, (a, b) in e_real.items():
        filas_i.append(["real", d, a, b])

    p("Conjuntos:")
    for k, ruta in CONJUNTOS:
        z = np.load(str(ruta))
        if [str(c) for c in z["canales"]] != CANALES:
            sys.exit("Canales en orden distinto en " + str(ruta))
        cfg = json.loads(str(z["config"]))
        p("  %-10s %s | epoca_punto=%s epocas=%s lr=%s gamma=%s | forma %s | no finitos %d" % (
            k, ruta.relative_to(ROOT), cfg.get("epoca_punto", cfg["epocas"]), cfg["epocas"], cfg["lr_inicial"],
            cfg.get("opciones_retos", {}).get("gamma", "0.999 (por defecto)"), z["sintetico"].shape,
            int(np.sum(~np.isfinite(z["sintetico"])))))
        fis = z["sintetico"]
        s = gc.normalizar(fis, mn, mx)
        rug_s = F["rug"](s)
        d_cruda = F["dist_logesp"](wr_all, s)
        d_sinrecta = F["dist_logesp"](wr_dt, F["quitar_recta"](s))
        fuera = F["fuera01"](s)
        std_s = s.std(axis=(0, 1))
        val = {}
        for c in CANALES:
            j = idx[c]
            val[c] = dict(fuera_pct=fuera[j], rug_real=rug_r[j], rug_sint=rug_s[j], rug_sr=rug_s[j] / rug_r[j],
                          dlogesp_cruda=d_cruda[j], dlogesp_sin_recta=d_sinrecta[j], desv_sr=std_s[j] / std_r_norm[j])
            filas_c.append([k, c] + [val[c][m] for m in METRICAS_C])

        def guarda(n, v):
            esc.setdefault(n, {})[k] = float(v)

        for m in ("fuera_pct", "rug_sr", "dlogesp_cruda", "dlogesp_sin_recta"):
            guarda("indep13_" + m, np.mean([val[c][m] for c in INDEP13]))
        guarda("indep12_rug_sr", np.mean([val[c]["rug_sr"] for c in INDEP13 if c != "L4Ia_FLT"]))
        guarda("indep12_fuera_pct", np.mean([val[c]["fuera_pct"] for c in INDEP12]))

        radios = ms.pca_radios(norm_real, s)
        guarda("pca_radio_real", radios[0])
        guarda("pca_radio_FF", radios[1])
        guarda("pca_radio_control", radios[2])
        guarda("pca_FF_sobre_real", radios[1] / radios[0])
        guarda("pca_control_sobre_real", radios[2] / radios[0])

        for nombre, j in (("Vb-Va", 1), ("Vc-Va", 2)):
            sr_, srs_, ss_, mr_ = ms.desfases(wr_fis, fis[:, :, :3], j, sana)
            med, R = desfase_media_R(fis[:, :, :3], j, ref_desf[nombre])
            guarda("desfase_%s_std_real_deg" % nombre, sr_)
            guarda("desfase_%s_std_real_zona_sana_deg" % nombre, srs_)
            guarda("desfase_%s_media_real_deg" % nombre, mr_)
            guarda("desfase_%s_std_sint_deg" % nombre, ss_)
            guarda("desfase_%s_media_circ_sint_deg" % nombre, med)
            guarda("desfase_%s_R_sint" % nombre, R)

        for c in ("L4Ia_FLT", "L4In_FLT"):
            guarda("%s_fuera_pct" % c, val[c]["fuera_pct"])
            guarda("%s_desv_sr" % c, val[c]["desv_sr"])

        e_s = error_identidad(fis, idx, rango, std_fis)
        for d, (a, b) in e_s.items():
            filas_i.append([k, d, a, b])
        guarda("ident7_err_pct_rango", np.mean([v[0] for v in e_s.values()]))
        guarda("ident7_err_rms_sobre_std", np.mean([v[1] for v in e_s.values()]))
        del z, fis, s

    # Control: la linea base recalculada debe coincidir con metricas_semillas_canales.csv
    previo = list(csv.DictReader(open(str(ROOT / "results" / "agregados" / "metricas_semillas_canales.csv"))))
    dif_max = 0.0
    for f in previo:
        k = "base_" + f["semilla"]
        mia = [r for r in filas_c if r[0] == k and r[1] == f["canal"]][0]
        for m in ("fuera_pct", "rug_sr", "dlogesp_cruda", "dlogesp_sin_recta"):
            a, b = float(f[m]), mia[2 + METRICAS_C.index(m)]
            dif_max = max(dif_max, abs(a - b) / max(abs(a), 1e-12))
    p("\nControl: maxima diferencia relativa con metricas_semillas_canales.csv (linea base, 4 metricas x 60):"
      " %.2e" % dif_max)

    # ------------------------------------------------------------------ salidas
    OUT.mkdir(parents=True, exist_ok=True)
    with open(str(OUT / "por_canal.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["conjunto", "canal", "independiente"] + METRICAS_C)
        for r in filas_c:
            w.writerow(r[:2] + ["si" if r[1] in INDEP13 else "no"] + r[2:])
    with open(str(OUT / "identidades.csv"), "w", newline="") as f:
        f.write("# e = derivada - f(fuentes), unidades fisicas. err_pct_rango = 100 media|e| / rango real de la "
                "derivada; err_rms_sobre_std = rms(e) / desv real de la derivada\n")
        w = csv.writer(f)
        w.writerow(["conjunto", "derivada", "formula", "err_pct_rango", "err_rms_sobre_std"])
        formula = {d: " + ".join("%g*%s" % (k, s_) for k, s_ in fu) for d, fu in IDENTIDADES}
        for r in filas_i:
            w.writerow([r[0], r[1], formula[r[1]], r[2], r[3]])

    claves = [k for k, _ in CONJUNTOS]
    bases = ["base_s0", "base_s1", "base_s2"]
    with open(str(OUT / "escalares.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metrica"] + claves + ["base_media", "base_desv"])
        for n, v in esc.items():
            b = [v[k] for k in bases]
            w.writerow([n] + [v[k] for k in claves] + [np.mean(b), np.std(b, ddof=1)])

    filas_t = [
        ("Fuera de rango (%)", "indep13_fuera_pct"),
        ("Fuera de rango sin L4Ia (12) (%)", "indep12_fuera_pct"),
        ("Rugosidad s/r", "indep13_rug_sr"),
        ("Rugosidad s/r sin L4Ia (12)", "indep12_rug_sr"),
        ("Dist. log-espectral cruda (decadas)", "indep13_dlogesp_cruda"),
        ("Dist. log-espectral sin recta (decadas)", "indep13_dlogesp_sin_recta"),
        ("PCA conjunta: radio sint/real", "pca_FF_sobre_real"),
        ("PCA conjunta: radio control barajado/real", "pca_control_sobre_real"),
        ("Desfase Vb-Va BUS10: desv. estandar sint (grados)", "desfase_Vb-Va_std_sint_deg"),
        ("Desfase Vb-Va BUS10: media circular sint (grados)", "desfase_Vb-Va_media_circ_sint_deg"),
        ("Desfase Vb-Va BUS10: R sint (1 fijo, 0 uniforme)", "desfase_Vb-Va_R_sint"),
        ("Desfase Vc-Va BUS10: desv. estandar sint (grados)", "desfase_Vc-Va_std_sint_deg"),
        ("L4Ia: fuera de rango (%)", "L4Ia_FLT_fuera_pct"),
        ("L4Ia: desv. sint/real", "L4Ia_FLT_desv_sr"),
        ("L4In: fuera de rango (%)", "L4In_FLT_fuera_pct"),
        ("L4In: desv. sint/real", "L4In_FLT_desv_sr"),
        ("Identidades (7): error medio, % del rango", "ident7_err_pct_rango"),
        ("Identidades (7): rms(e)/desv real", "ident7_err_rms_sobre_std"),
    ]
    cab = ["metrica", "base_s0", "base_media", "base_desv", "cand_2000", "cand_4000", "cand_8000",
           "cand_8000_menos_base_s0"]
    tabla = []
    for etq, n in filas_t:
        v = esc[n]
        b = [v[k] for k in bases]
        tabla.append([etq, v["base_s0"], np.mean(b), np.std(b, ddof=1), v["cand_2000"], v["cand_4000"],
                      v["cand_8000"], v["cand_8000"] - v["base_s0"]])
    with open(str(OUT / "tabla_principal.csv"), "w", newline="") as f:
        f.write("# Promedio de las 13 senales independientes salvo indicacion. base media +- desv: semillas 0-2, "
                "ddof=1. cand_2000 NO es la linea base (tasa constante 5e-5).\n")
        w = csv.writer(f)
        w.writerow(cab)
        w.writerows(tabla)
    md = ["| Métrica | Base s0 | Base media ± desv (n = 3) | Candidata 2000 | Candidata 4000 | Candidata 8000 | "
          "8000 − base s0 |", "|---|---|---|---|---|---|---|"]
    for r in tabla:
        md.append("| %s | %s | %s ± %s | %s | %s | %s | %s |" % (r[0], fmt(r[1]), fmt(r[2]), fmt(r[3]), fmt(r[4]),
                                                                 fmt(r[5]), fmt(r[6]), fmt(r[7])))
    (OUT / "tabla_principal.md").write_text("\n".join(md) + "\n")

    p("\nReferencias reales: desfase Vb-Va media %.2f, desv %.2f (todas) / %.2f (zona sana); Vc-Va media %.2f, "
      "desv %.2f / %.2f" % (esc["desfase_Vb-Va_media_real_deg"]["base_s0"], esc["desfase_Vb-Va_std_real_deg"]["base_s0"],
                            esc["desfase_Vb-Va_std_real_zona_sana_deg"]["base_s0"],
                            esc["desfase_Vc-Va_media_real_deg"]["base_s0"], esc["desfase_Vc-Va_std_real_deg"]["base_s0"],
                            esc["desfase_Vc-Va_std_real_zona_sana_deg"]["base_s0"]))
    p("PCA radio real %.4f; control barajado %.4f" % (esc["pca_radio_real"]["base_s0"],
                                                      esc["pca_radio_control"]["base_s0"]))
    p("\nTabla principal [medido]:")
    for linea in md:
        p(linea)

    p("\nPor canal (13 independientes; base s0 | cand 2000 | 4000 | 8000):")
    for m in ("fuera_pct", "rug_sr", "dlogesp_cruda", "dlogesp_sin_recta"):
        p("  %s" % m)
        for c in INDEP13:
            v = [r[2 + METRICAS_C.index(m)] for k in ("base_s0", "cand_2000", "cand_4000", "cand_8000")
                 for r in filas_c if r[0] == k and r[1] == c]
            p("    %-9s " % c + " | ".join("%9.4g" % x for x in v))
    p("\nIdentidades (err_pct_rango | err_rms_sobre_std):")
    for d, _ in IDENTIDADES:
        p("  %-9s " % d + " | ".join("%s %.3g %.3g" % (k, r[2], r[3]) for r in filas_i if r[1] == d
                                    for k in [r[0]] if k in ("real", "base_s0", "cand_8000")))
    fuera_12(filas_c)
    distribucion_l4(datos, mn, mx)
    (OUT / "reporte.txt").write_text("\n".join(_rep) + "\n")
    print("\nGuardado en", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
