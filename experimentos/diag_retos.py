#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
diag_retos.py -- Fase 1 de los retos del profesor (2026-10-18). Solo lectura y calculo (no entrena).
Usa las corridas base ya hechas (semillas 0, 1, 2; s0 = rep). Salidas en results/diagnosticos/.

  1.1 referencia de las metricas: ventanas reales con paso 1 (19 953) vs paso 5 (3 991)
  1.2 donde caen los valores fuera de [0,1] (13 senales independientes, normalizado min-max real)
      a) exceso por borde  b) margen [-m, 1+m]  c) cresta vs resto (promedio movil de 5)  d) control con ruido
  1.3 diagnostico de normalizacion de los datos reales (20 canales) -> normalizacion_real.csv
  1.4 convergencia con los fit_*.log guardados (6 puntos por canal: pasos 0, 400, ..., 1999)

Reutiliza de metricas_semillas.py: CORRIDAS, INDEP13, F (funciones de analisis_rep.py) y pca_radios.
"""
import csv
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experimentos"))
import graficas_comparacion as gc  # noqa: E402
import metricas_semillas as ms  # noqa: E402

RUNS = ROOT / "results" / "runs"
OUT = ROOT / "results" / "diagnosticos"
CANALES = gc.CANALES
INDEP13 = ms.INDEP13
F = ms.F
V = 48
OUT.mkdir(parents=True, exist_ok=True)
_reporte = open(str(OUT / "diag_retos.txt"), "w")


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    _reporte.write(s + "\n")


def titulo(t):
    p("\n" + "=" * 100 + "\n" + t + "\n" + "=" * 100)


def guardar_csv(nombre, cab, filas, nota=None):
    with open(str(OUT / nombre), "w", newline="") as f:
        if nota:
            f.write("# " + nota + "\n")
        w = csv.writer(f)
        w.writerow(cab)
        w.writerows(filas)
    p("(tabla guardada en %s)" % (OUT / nombre).relative_to(ROOT))


def ms_(v):
    v = np.asarray(v, dtype=float)
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)


def ventanas_paso(norm, paso):
    """Ventanas de 48 con los MISMOS inicios que el entrenamiento (ventanas de 49, paso dado, recorte a 48)."""
    inicios = np.arange(0, norm.shape[0] - 49 + 1, paso)
    return norm[inicios[:, None] + np.arange(V)[None, :]], inicios


def pca_radios_inicios(norm_real, sint_n, inicios):
    """Como ms.pca_radios, pero las 3000 ventanas reales salen de un conjunto de inicios dado."""
    rs = np.random.RandomState(0)
    ini = rs.choice(inicios, size=3000, replace=len(inicios) < 3000)
    real_w = norm_real[ini[:, None] + np.arange(V)[None, :]]
    ff_w = gc.submuestra(sint_n, 3000, rs)
    ctrl = real_w.copy()
    for c in range(ctrl.shape[2]):
        ctrl[:, :, c] = ctrl[rs.permutation(len(ctrl)), :, c]
    mu, comps, _ = gc.pca_ajustar(real_w.reshape(len(real_w), -1))
    r = [float(np.mean(np.hypot(*gc.proyectar(w.reshape(len(w), -1), mu, comps)[:, :2].T)))
         for w in (real_w, ff_w, ctrl)]
    return r


def prom_movil5(w):
    """Promedio movil centrado de 5 muestras, solo posiciones validas: (N, 48, C) -> (N, 44, C), t = 2..45."""
    return sum(w[:, k:k + V - 4, :] for k in range(5)) / 5.0


# ----------------------------------------------------------------------------------------------
datos, _ = gc.cargar_real(str(ROOT / "data" / "PMU_AlexyDonald2.csv"))
mn, mx = datos.min(axis=0), datos.max(axis=0)
rango = mx - mn
norm_real = gc.normalizar(datos, mn, mx)
j13 = [CANALES.index(c) for c in INDEP13]
sint = {}
for k, d in ms.CORRIDAS:
    z = np.load(str(RUNS / d / "pmu_sintetico.npz"))
    assert [str(c) for c in z["canales"]] == CANALES
    sint[k] = gc.normalizar(z["sintetico"], mn, mx)
SEM = [k for k, _ in ms.CORRIDAS]
p("Semillas:", ", ".join("%s=%s" % kd for kd in ms.CORRIDAS))
p("Ventanas sinteticas por canal y semilla:", sint[SEM[0]].shape[0])

# ============================== 1.1 ==============================
titulo("1.1 Referencia real: paso 1 (todas las ventanas de 48) vs paso 5 (inicios del entrenamiento)")
w1 = F["ventanas_todas"](norm_real)
w5, ini5 = ventanas_paso(norm_real, 5)
p("Ventanas reales: paso 1 = %d | paso 5 = %d" % (len(w1), len(w5)))
refs = {"paso1": w1, "paso5": w5}
rug_r = {r: F["rug"](w) for r, w in refs.items()}
dt_r = {r: F["quitar_recta"](w) for r, w in refs.items()}
filas11, prom = [], {}
for k in SEM:
    s = sint[k]
    rug_s = F["rug"](s)
    s_dt = F["quitar_recta"](s)
    fuera = F["fuera01"](s)
    for r in refs:
        met = {"fuera_pct": fuera,
               "rug_sr": rug_s / rug_r[r],
               "rug_real": rug_r[r],
               "dlogesp_cruda": F["dist_logesp"](refs[r], s),
               "dlogesp_sin_recta": F["dist_logesp"](dt_r[r], s_dt)}
        for n, v in met.items():
            prom.setdefault((r, n), []).append(float(np.mean(v[j13])))
    del s_dt
    ra = ms.pca_radios(norm_real, s)                         # metodo actual (paso 1, randint)
    prom.setdefault(("paso1", "pca_FF_sobre_real"), []).append(ra[1] / ra[0])
    rb = pca_radios_inicios(norm_real, s, ini5)
    prom.setdefault(("paso5", "pca_FF_sobre_real"), []).append(rb[1] / rb[0])
    rc = pca_radios_inicios(norm_real, s, np.arange(len(w1)))  # paso 1 con el mismo muestreo que paso 5
    prom.setdefault(("paso1_mismo_muestreo", "pca_FF_sobre_real"), []).append(rc[1] / rc[0])
p("Promedio de las 13 senales independientes por semilla; media +- desv (ddof=1, n=3):")
p("%-20s %-22s %10s %10s %10s | %10s %8s" % ("referencia", "metrica", "s0", "s1", "s2", "media", "desv"))
for (r, n), v in sorted(prom.items(), key=lambda t: (t[0][1], t[0][0])):
    m, d = ms_(v)
    filas11.append([r, n] + v + [m, d])
    p("%-20s %-22s %10.4g %10.4g %10.4g | %10.4g %8.3g" % tuple([r, n] + v + [m, d]))
p("\nCambio paso 5 - paso 1 (media sobre semillas):")
for n in ("rug_real", "rug_sr", "dlogesp_cruda", "dlogesp_sin_recta", "pca_FF_sobre_real", "fuera_pct"):
    a, b = np.mean(prom[("paso1", n)]), np.mean(prom[("paso5", n)])
    p("  %-20s paso1 %10.4g  paso5 %10.4g  cambio %+9.3g (%+.2f %%)" % (n, a, b, b - a, 100 * (b - a) / a))
guardar_csv("1_1_referencia_paso.csv", ["referencia", "metrica", "s0", "s1", "s2", "media", "desv"], filas11,
            "Promedio de las 13 senales independientes; unidades normalizadas con el min-max real. "
            "fuera_pct no usa ventanas reales (es igual con ambas referencias).")
del w5, dt_r

# ============================== 1.2 ==============================
titulo("1.2 Valores fuera de [0,1]: donde caen (13 senales, normalizado con el min-max real)")
MARGENES = [0.01, 0.02, 0.05, 0.10]
filas12, res = [], {}
for k in SEM:
    s13 = sint[k][:, :, j13]
    ma = prom_movil5(s13)                      # (N, 44, 13), t = 2..45
    sc = s13[:, 2:V - 2, :]                    # valores en las mismas posiciones
    resid = sc - ma
    sig_res = resid.std(axis=(0, 1))           # desviacion del "ruido" de alta frecuencia sintetico
    for c, j in enumerate(j13):
        x = s13[:, :, c].ravel()
        arriba, abajo = x[x > 1] - 1.0, -x[x < 0]
        n_fuera = len(arriba) + len(abajo)
        r = res.setdefault(CANALES[j], {})
        r.setdefault("fuera_pct", []).append(100.0 * n_fuera / x.size)
        r.setdefault("frac_arriba", []).append(len(arriba) / max(n_fuera, 1))
        for nom, e in (("sup", arriba), ("inf", abajo)):
            for q in (50, 90, 99):
                r.setdefault("exceso_%s_p%d" % (nom, q), []).append(
                    100.0 * np.percentile(e, q) if len(e) else np.nan)
        exc = np.concatenate([arriba, abajo])
        for m in MARGENES:
            r.setdefault("dentro_m%g" % (100 * m), []).append(float(np.mean(exc <= m)) if n_fuera else np.nan)
        # c) cresta: valor suavizado a menos de 0.1 de un borde
        xs, xm = sc[:, :, c].ravel(), ma[:, :, c].ravel()
        f = (xs < 0) | (xs > 1)
        cerca = (xm < 0.1) | (xm > 0.9)
        r.setdefault("fuera_en_cresta", []).append(float(np.mean(cerca[f])) if f.any() else np.nan)
        r.setdefault("fuera_con_suavizado_fuera", []).append(  # la onda suave ya se sale (no es el temblor)
            float(np.mean((xm[f] < 0) | (xm[f] > 1))) if f.any() else np.nan)
        r.setdefault("base_cresta_sint", []).append(float(np.mean(cerca)))
        r.setdefault("fuera_en_bordes_ventana", []).append(  # fuera en t = 0,1,46,47 (sin promedio movil)
            1.0 - f.sum() / max(n_fuera, 1))
        # d) control: real + ruido gaussiano con la desviacion del residuo sintetico
        rs = np.random.RandomState(1000 + SEM.index(k) * 100 + c)
        real_c = norm_real[:, j]
        ruido = real_c + rs.normal(0.0, sig_res[c], size=real_c.shape)
        r.setdefault("control_fuera_pct", []).append(100.0 * float(np.mean((ruido < 0) | (ruido > 1))))
        r.setdefault("sigma_resid_sint", []).append(float(sig_res[c]))
        mr = (real_c[:-4] + real_c[1:-3] + real_c[2:-2] + real_c[3:-1] + real_c[4:]) / 5.0
        r.setdefault("sigma_resid_real", []).append(float((real_c[2:-2] - mr).std()))
        r.setdefault("base_cresta_real", []).append(float(np.mean((mr < 0.1) | (mr > 0.9))))
cols = list(res[INDEP13[0]].keys())
for c in INDEP13:
    filas12.append([c] + [float(np.nanmean(res[c][n])) for n in cols])
media13 = [float(np.nanmean([f[i + 1] for f in filas12])) for i in range(len(cols))]
filas12.append(["MEDIA13"] + media13)
guardar_csv("1_2_fuera_de_rango.csv", ["canal"] + cols, filas12,
            "Promedio de las 3 semillas por canal. Excesos en % del rango; fracciones en [0,1]. "
            "cresta = promedio movil de 5 a menos de 0.1 de un borde.")
p("a) Exceso sobre el borde (% del rango) y fraccion de los fuera que estan arriba:")
p("%-10s %7s %6s | %6s %6s %6s | %6s %6s %6s" % ("canal", "fuera%", "arriba", "sup50", "sup90", "sup99",
                                                 "inf50", "inf90", "inf99"))
ic = {n: i + 1 for i, n in enumerate(cols)}
for f in filas12:
    p("%-10s %7.2f %6.2f | %6.2f %6.2f %6.2f | %6.2f %6.2f %6.2f" % tuple(
        [f[0]] + [f[ic[n]] for n in ("fuera_pct", "frac_arriba", "exceso_sup_p50", "exceso_sup_p90",
                                     "exceso_sup_p99", "exceso_inf_p50", "exceso_inf_p90", "exceso_inf_p99")]))
p("\nb) Fraccion de los valores fuera que quedaria dentro con [-m, 1+m]:")
p("%-10s %7s %7s %7s %7s" % ("canal", "m=1%", "m=2%", "m=5%", "m=10%"))
for f in filas12:
    p("%-10s %7.3f %7.3f %7.3f %7.3f" % tuple([f[0]] + [f[ic["dentro_m%g" % (100 * m)]] for m in MARGENES]))
p("\nc) Ubicacion (t = 2..45): fraccion de los fuera cuyo promedio movil esta a < 0.1 de un borde,")
p("   comparada con la fraccion de TODAS las muestras (sint. y real) en esa franja:")
p("%-10s %10s %12s %12s %12s %12s" % ("canal", "fuera_cresta", "base_sint", "base_real", "suave_fuera",
                                       "fuera_t<2|>45"))
for f in filas12:
    p("%-10s %10.3f %12.3f %12.3f %12.3f %12.3f" % (
        f[0], f[ic["fuera_en_cresta"]], f[ic["base_cresta_sint"]], f[ic["base_cresta_real"]],
        f[ic["fuera_con_suavizado_fuera"]], f[ic["fuera_en_bordes_ventana"]]))
p("suave_fuera = fraccion de los fuera cuyo promedio movil de 5 TAMBIEN esta fuera de [0,1].")
p("\nd) Control: real + ruido gaussiano con sigma = desviacion del residuo sintetico (senal - promedio movil 5)")
p("%-10s %10s %10s %10s %10s" % ("canal", "sigma_sint", "sigma_real", "fuera_sint", "fuera_ctrl"))
for f in filas12:
    p("%-10s %10.4f %10.5f %10.2f %10.2f" % (f[0], f[ic["sigma_resid_sint"]], f[ic["sigma_resid_real"]],
                                            f[ic["fuera_pct"]], f[ic["control_fuera_pct"]]))

# ============================== 1.3 ==============================
titulo("1.3 Normalizacion de los datos reales (min-max sobre todo el canal), zona sana = muestras 0-2000")
filas13 = []
SANA = slice(0, 2001)
for j, c in enumerate(CANALES):
    x = norm_real[:, j]
    zs = x[SANA]
    zs2 = x[0:1501]
    filas13.append([c, x.min(), x.max(), x.mean(), x.std(), zs.max() - zs.min(), zs.std(),
                    zs2.max() - zs2.min()])
guardar_csv("normalizacion_real.csv", ["canal", "min_n", "max_n", "media_n", "desv_n", "banda_sana_0_2000",
                                       "desv_sana_0_2000", "banda_sana_0_1500"], filas13,
            "Unidades normalizadas con el min-max de todo el canal. banda = (max-min) en la zona / rango total.")
p("%-10s %7s %7s %7s %7s | %9s %9s | %9s" % ("canal", "min", "max", "media", "desv", "banda0-2k", "desv0-2k",
                                            "banda0-1.5k"))
for f in filas13:
    p("%-10s %7.3f %7.3f %7.3f %7.3f | %9.4f %9.4f | %9.4f" % tuple(f))
bandas = np.array([f[5] for f in filas13])
en = [f[0] for f in filas13 if 0.875 <= f[5] <= 0.998]
p("\nCanales con banda sana en [0.875, 0.998]: %d de 20" % len(en))
p("Fuera de ese intervalo:", ["%s=%.4f" % (f[0], f[5]) for f in filas13 if f[0] not in en])
p("Minimo y maximo de la banda entre los que estan dentro: %.4f, %.4f"
  % (min(f[5] for f in filas13 if f[0] in en), max(f[5] for f in filas13 if f[0] in en)))
for c in ("L4Ia_FLT", "L4In_FLT"):
    j = CANALES.index(c)
    zs = datos[SANA, j]
    val = float(np.median(zs))
    cerca = float(np.mean(np.abs(datos[:, j] - val) < 0.01 * rango[j]))
    p("%s: zona sana min %.6g max %.6g (unidades fisicas); valor tipico (mediana) %.6g; rango total %.6g; "
      "muestras a < 1 %% del rango de ese valor: %.2f %% de %d"
      % (c, zs.min(), zs.max(), val, rango[j], 100 * cerca, len(datos)))
    z15 = datos[0:1501, j]
    p("   muestras 0-1500: min %.6g max %.6g (banda/rango %.2e); primera muestra con |x - mediana| > 1 %% del "
      "rango: %d" % (z15.min(), z15.max(), (z15.max() - z15.min()) / rango[j],
                     int(np.argmax(np.abs(datos[:, j] - val) > 0.01 * rango[j]))))

# ============================== 1.4 ==============================
titulo("1.4 Convergencia con los fit_*.log (pasos registrados: 0, 400, 800, 1200, 1600, 1999)")


def leer_log(ruta):
    pasos, perd = [], []
    for linea in open(str(ruta)):
        if linea.startswith("# canal") and pasos:      # nuevo intento: quedarse con el ultimo
            pasos, perd = [], []
        m = re.search(r"step:\s*(\d+)\s*/\s*\d+.*loss:\s*(\S+)", linea)
        if m:
            pasos.append(int(m.group(1)))
            perd.append(float(m.group(2)))
    return np.array(pasos), np.array(perd)


LR0, GAMMA = 1e-4, 0.999
lr_paso = LR0 * GAMMA ** np.arange(2000)          # tasa usada en la actualizacion del paso k
UMBRALES = [0.01, 0.05, 0.10]
filas14 = []
for k, d in ms.CORRIDAS:
    for i, c in enumerate(CANALES):
        pasos, L = leer_log(RUNS / d / "pmu_sintetico_canales" / ("fit_%02d_%s.log" % (i, c)))
        assert list(pasos) == [0, 400, 800, 1200, 1600, 1999], (d, c, pasos)
        total = L[0] - L[-1]
        u20 = L[-2] - L[-1]           # 1600 -> 1999: ultimo 20 % de los pasos
        u40 = L[-3] - L[-1]           # 1200 -> 1999: ultimo 40 %
        # descenso por unidad de "tasa acumulada": ultimo tramo vs promedio de todo el entrenamiento
        lr_tot, lr_u20 = lr_paso[0:1999].sum(), lr_paso[1600:1999].sum()
        efic = (u20 / lr_u20) / (total / lr_tot)
        filas14.append([k, c, L[0], L[-1], total, u20, u20 / total, u40, u40 / total, efic]
                       + [bool(u20 > t * total) for t in UMBRALES])
cab14 = ["semilla", "canal", "perdida_inicial", "perdida_final", "descenso_total", "descenso_ult20",
         "frac_ult20", "descenso_ult40", "frac_ult40", "descenso_por_lr_ult20_sobre_promedio"] + \
        ["sigue_bajando_u%g" % (100 * t) for t in UMBRALES]
guardar_csv("1_4_convergencia.csv", cab14, filas14,
            "ult20 = paso 1600 -> 1999; ult40 = 1200 -> 1999 (los logs solo tienen 6 puntos; el ultimo 10 % no "
            "esta registrado). sigue_bajando_uX: descenso_ult20 > X % del descenso total.")
p("%-4s %-10s %9s %9s %9s %9s %7s %7s %7s" % ("sem", "canal", "inicial", "final", "total", "ult20",
                                             "f_ult20", "f_ult40", "ef_lr"))
for f in filas14:
    p("%-4s %-10s %9.2f %9.2f %9.2f %9.2f %7.3f %7.3f %7.2f" % tuple(f[:6] + [f[6], f[8], f[9]]))
p("\nCriterio: 'sigue bajando' si el descenso en el ultimo 20 %% de los pasos (1600->1999) supera u del total.")
for ti, t in enumerate(UMBRALES):
    for k in SEM:
        si = [f[1] for f in filas14 if f[0] == k and f[10 + ti]]
        s13 = [c for c in si if c in INDEP13]
        p("u=%2d%%  %s: %2d de 20 siguen bajando (%2d de 13 indep.) | no bajan: %s"
          % (100 * t, k, len(si), len(s13), [f[1] for f in filas14 if f[0] == k and not f[10 + ti]]))
p("\nfrac_ult20 por semilla (20 canales): " + " | ".join(
    "%s min %.3f mediana %.3f max %.3f" % (k, min(f[6] for f in filas14 if f[0] == k),
                                           np.median([f[6] for f in filas14 if f[0] == k]),
                                           max(f[6] for f in filas14 if f[0] == k)) for k in SEM))
p("ef_lr = (descenso ultimo 20 %% / suma de lr en ese tramo) / (descenso total / suma de lr total). ~1 = la perdida "
  "baja en proporcion a la tasa disponible (limitada por el decaimiento); << 1 = se aplana por si misma.")
p("ef_lr por semilla: " + " | ".join(
    "%s mediana %.2f (min %.2f, max %.2f)" % (k, np.median([f[9] for f in filas14 if f[0] == k]),
                                              min(f[9] for f in filas14 if f[0] == k),
                                              max(f[9] for f in filas14 if f[0] == k)) for k in SEM))
p("\nTasa de aprendizaje: inicial %.3g; paso 1600 %.3g; paso 1999 %.3g; tasa acumulada pasos 0-1999 = %.4f; "
  "pasos 2000-7999 = %.4f; 2000-infinito = %.4f"
  % (LR0, lr_paso[1600], lr_paso[1999], lr_paso.sum(), (LR0 * GAMMA ** np.arange(2000, 8000)).sum(),
     LR0 * GAMMA ** 2000 / (1 - GAMMA)))

# ============================== 1.5 ==============================
titulo("1.5 Senoide ajustada por ventana: a + b cos(2 pi 49.9 t) + c sin(2 pi 49.9 t), minimos cuadrados")
# Misma frecuencia y vector de tiempo que el estudio del desfase Vb-Va (metricas_semillas._T: 48 muestras, dt = 5e-5 s)
BASE_SEN = np.column_stack([np.ones(V), np.cos(2 * np.pi * 49.9 * ms._T), np.sin(2 * np.pi * 49.9 * ms._T)])
PINV_SEN = np.linalg.pinv(BASE_SEN)                       # (3, 48)
p("Base: 48 muestras = %.3f ciclos de 49.9 Hz; numero de condicion de la base = %.3g"
  % (48 * 5e-5 * 49.9, np.linalg.cond(BASE_SEN)))


def ajuste_seno(w):
    """w: (N, 48) -> coeficientes (N, 3) [a, b, c], senoide ajustada (N, 48), R^2 (N,)"""
    coef = w.dot(PINV_SEN.T)
    aj = coef.dot(BASE_SEN.T)
    ss_res = ((w - aj) ** 2).sum(axis=1)
    ss_tot = ((w - w.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
    return coef, aj, 1.0 - ss_res / np.maximum(ss_tot, 1e-30)


def regimen_real(canal, n):
    """Regimen por inicio de ventana (limites de CLAUDE.md / metricas_semillas): sano, falla, sobretension."""
    r = np.array(["sano"] * n, dtype=object)
    fin_falla = 5700 if canal.startswith("L4") else 4600     # en L4 la falla se extiende hasta ~5600
    r[1500:fin_falla] = "falla"
    r[10500:13800] = "sobretension"
    return r


def fuera_pct(x):
    return 100.0 * float(np.mean((x < 0) | (x > 1)))


filas15, res15 = [], {}
for c, j in zip(INDEP13, j13):
    coef_r, aj_r, r2_r = ajuste_seno(w1[:, :, j])
    amp_r, niv_r = np.hypot(coef_r[:, 1], coef_r[:, 2]), coef_r[:, 0]
    reg = regimen_real(c, len(w1))
    sano = reg == "sano"
    amp_ref, niv_ref = float(np.median(amp_r[sano])), float(np.median(niv_r[sano]))
    r = res15.setdefault(c, {})
    for k in SEM:
        s = sint[k][:, :, j]
        coef_s, aj_s, r2_s = ajuste_seno(s)
        amp_s, niv_s = np.hypot(coef_s[:, 1], coef_s[:, 2]), coef_s[:, 0]
        f_tot = (s < 0) | (s > 1)
        f_aj = (aj_s < 0) | (aj_s > 1)
        # Contrafactuales: solo un parametro se lleva al valor tipico del real sano (la fase sintetica se conserva)
        osc = aj_s - niv_s[:, None]                                   # parte oscilante ajustada
        con_nivel_real = niv_ref + osc
        con_amp_real = niv_s[:, None] + osc * (amp_ref / np.maximum(amp_s, 1e-12))[:, None]
        con_ambos_real = niv_ref + osc * (amp_ref / np.maximum(amp_s, 1e-12))[:, None]   # solo queda la fase
        for n, v in (("fuera_total", 100.0 * f_tot.mean()), ("fuera_senoide", 100.0 * f_aj.mean()),
                     ("fuera_senoide_nivel_real", fuera_pct(con_nivel_real)),
                     ("fuera_senoide_amp_real", fuera_pct(con_amp_real)),
                     ("fuera_senoide_ambos_real", fuera_pct(con_ambos_real)),
                     ("corr_nivel_amp", float(np.corrcoef(niv_s, amp_s)[0, 1])),
                     ("frac_fuera_explicada", float(np.mean(f_aj[f_tot])) if f_tot.any() else np.nan),
                     ("amp_p5", np.percentile(amp_s, 5)), ("amp_p50", np.percentile(amp_s, 50)),
                     ("amp_p95", np.percentile(amp_s, 95)), ("niv_p5", np.percentile(niv_s, 5)),
                     ("niv_p50", np.percentile(niv_s, 50)), ("niv_p95", np.percentile(niv_s, 95)),
                     ("r2_p5", np.percentile(r2_s, 5)), ("r2_p50", np.percentile(r2_s, 50))):
            r.setdefault("sint_" + n, []).append(float(v))
    # Control: real + ruido gaussiano con la desviacion del temblor sintetico (1.2 d); mide cuanto dispersa el
    # ruido por si solo la amplitud y el nivel estimados en 0.12 ciclos
    rs = np.random.RandomState(500 + j)
    sig = float(np.mean(res[c]["sigma_resid_sint"]))
    coef_c, _, _ = ajuste_seno(w1[:, :, j] + rs.normal(0.0, sig, size=w1[:, :, j].shape))
    amp_c, niv_c = np.hypot(coef_c[:, 1], coef_c[:, 2]), coef_c[:, 0]
    for n, v in (("amp_p5", np.percentile(amp_c[sano], 5)), ("amp_p95", np.percentile(amp_c[sano], 95)),
                 ("niv_p5", np.percentile(niv_c[sano], 5)), ("niv_p95", np.percentile(niv_c[sano], 95))):
        r["ctrl_ruido_sano_" + n] = [float(v)]
    for nreg, m in (("todas", np.ones(len(w1), dtype=bool)), ("sano", sano), ("falla", reg == "falla"),
                    ("sobretension", reg == "sobretension")):
        r["real_%s_n" % nreg] = [int(m.sum())]
        for n, v in (("amp_p5", np.percentile(amp_r[m], 5)), ("amp_p50", np.percentile(amp_r[m], 50)),
                     ("amp_p95", np.percentile(amp_r[m], 95)), ("niv_p5", np.percentile(niv_r[m], 5)),
                     ("niv_p50", np.percentile(niv_r[m], 50)), ("niv_p95", np.percentile(niv_r[m], 95)),
                     ("r2_p5", np.percentile(r2_r[m], 5)), ("r2_p50", np.percentile(r2_r[m], 50)),
                     ("fuera_senoide", fuera_pct(aj_r[m]))):
            r["real_%s_%s" % (nreg, n)] = [float(v)]
cols15 = list(res15[INDEP13[0]].keys())
for c in INDEP13:
    filas15.append([c] + [float(np.nanmean(res15[c][n])) for n in cols15])
filas15.append(["MEDIA13"] + [float(np.nanmean([f[i + 1] for f in filas15])) for i in range(len(cols15))])
guardar_csv("1_5_senoide_ajustada.csv", ["canal"] + cols15, filas15,
            "Unidades normalizadas con el min-max real; sint = promedio de 3 semillas; amp = sqrt(b^2+c^2), niv = a. "
            "Contrafactuales: nivel o amplitud llevados a la mediana del real sano, fase sintetica conservada.")
i15 = {n: i + 1 for i, n in enumerate(cols15)}
g = lambda f, n: f[i15[n]]  # noqa: E731
p("a) Amplitud sqrt(b^2+c^2) y nivel a (percentiles 5/50/95), sintetico vs real (todas las ventanas paso 1):")
p("%-9s | %6s %6s %6s | %6s %6s %6s || %6s %6s %6s | %6s %6s %6s" % (
    "canal", "Ap5_s", "Ap50_s", "Ap95_s", "Ap5_r", "Ap50_r", "Ap95_r", "ap5_s", "ap50_s", "ap95_s",
    "ap5_r", "ap50_r", "ap95_r"))
for f in filas15:
    p("%-9s | %6.3f %6.3f %6.3f | %6.3f %6.3f %6.3f || %6.3f %6.3f %6.3f | %6.3f %6.3f %6.3f" % tuple(
        [f[0]] + [g(f, "sint_amp_p%d" % q) for q in (5, 50, 95)] + [g(f, "real_todas_amp_p%d" % q) for q in (5, 50, 95)]
        + [g(f, "sint_niv_p%d" % q) for q in (5, 50, 95)] + [g(f, "real_todas_niv_p%d" % q) for q in (5, 50, 95)]))
p("\nb) Calidad del ajuste (R^2 p5 / p50) y % fuera de [0,1] de la senoide ajustada del REAL, por regimen:")
p("%-9s | %11s | %11s %7s | %11s %7s | %11s %7s | %11s %7s" % (
    "canal", "sint R2", "real sano", "fuera", "falla", "fuera", "sobret.", "fuera", "todas", "fuera"))
for f in filas15:
    p("%-9s | %5.3f %5.3f | %5.3f %5.3f %7.2f | %5.3f %5.3f %7.2f | %5.3f %5.3f %7.2f | %5.3f %5.3f %7.2f" % tuple(
        [f[0], g(f, "sint_r2_p5"), g(f, "sint_r2_p50")] + sum(
            [[g(f, "real_%s_r2_p5" % r_), g(f, "real_%s_r2_p50" % r_), g(f, "real_%s_fuera_senoide" % r_)]
             for r_ in ("sano", "falla", "sobretension", "todas")], [])))
p("\nc) % fuera de [0,1] en el sintetico: completo, solo la senoide ajustada, y contrafactuales:")
p("%-9s %8s %9s %10s %10s %10s %10s %9s %9s %9s" % ("canal", "completo", "senoide", "explicada", "nivel_real",
                                                    "amp_real", "ambos_real", "corr(a,A)", "anchoA/r",
                                                    "anchoa/r"))
for f in filas15:
    p("%-9s %8.2f %9.2f %10.3f %10.2f %10.2f %10.2f %9.2f %9.1f %9.1f" % (
        f[0], g(f, "sint_fuera_total"), g(f, "sint_fuera_senoide"), g(f, "sint_frac_fuera_explicada"),
        g(f, "sint_fuera_senoide_nivel_real"), g(f, "sint_fuera_senoide_amp_real"),
        g(f, "sint_fuera_senoide_ambos_real"), g(f, "sint_corr_nivel_amp"),
        (g(f, "sint_amp_p95") - g(f, "sint_amp_p5")) / max(g(f, "real_sano_amp_p95") - g(f, "real_sano_amp_p5"), 1e-12),
        (g(f, "sint_niv_p95") - g(f, "sint_niv_p5")) / max(g(f, "real_sano_niv_p95") - g(f, "real_sano_niv_p5"), 1e-12)))
p("ambos_real = nivel y amplitud a la vez en el valor tipico del real sano (solo queda la fase sintetica).")
p("anchoA/r, anchoa/r = ancho p5-p95 de amplitud / nivel del sintetico entre el del real sano (en MEDIA13, con los "
  "percentiles promedio; en L4Ia no tiene sentido: el real sano es constante).")
p("explicada = fraccion de los valores fuera del sintetico cuya senoide ajustada tambien esta fuera.")
p("nivel_real / amp_real = % fuera de la senoide ajustada si SOLO el nivel / SOLO la amplitud toma el valor tipico del "
  "real sano (mediana); lo demas queda como en el sintetico.")
p("Las ventanas sinteticas no tienen posicion temporal: su regimen es no determinado.")
p("\nd) Control: real sano + ruido con la desviacion del temblor sintetico. Rango p5-p95 de amplitud y nivel:")
p("%-9s | %15s %15s | %15s %15s" % ("canal", "amp real sano", "amp ctrl ruido", "niv real sano", "niv ctrl ruido"))
for f in filas15:
    p("%-9s | %7.3f-%-7.3f %7.3f-%-7.3f | %7.3f-%-7.3f %7.3f-%-7.3f" % (
        f[0], g(f, "real_sano_amp_p5"), g(f, "real_sano_amp_p95"), g(f, "ctrl_ruido_sano_amp_p5"),
        g(f, "ctrl_ruido_sano_amp_p95"), g(f, "real_sano_niv_p5"), g(f, "real_sano_niv_p95"),
        g(f, "ctrl_ruido_sano_niv_p5"), g(f, "ctrl_ruido_sano_niv_p95")))
_reporte.close()
