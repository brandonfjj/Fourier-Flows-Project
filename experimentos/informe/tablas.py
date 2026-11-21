#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
tablas.py -- Tablas del informe final (results/informe/tablas/, cada una en .tex con booktabs y en .md) y
results/informe/numeros_clave.md. Solo lectura de resultados existentes (no entrena nada).
Necesita antes experimentos/informe/calculos.py (results/informe/datos/).

Fuentes: results/acople/grupos/<G>/metricas_<g>.csv y disc_*.csv (analisis_grupo.py, disc_grupo.py),
results/acople/tabla_timegan_parcial.csv (timegan_parcial.py), results/metricas_tf/temporales_s0.csv
(correr_metricas_tf.py), results/retos/analisis/reporte.txt (analisis_retos.py), results/runs/*/pmu_sintetico.json y
comando.txt, results/informe/datos/*.csv.
"""
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun as C  # noqa: E402

TAB = C.INFORME / "tablas"
NUM = []          # numeros clave: (descripcion, valor, unidad, marca, archivo)


def num(desc, valor, unidad, marca, archivo):
    NUM.append((desc, valor, unidad, marca, archivo))


# ------------------------------------------------------------------ formato
def f3(v):
    return C.fmt(v)


def fsci(v, cifras=3):
    if v is None or not np.isfinite(v):
        return "-"
    if v == 0:
        return "0"
    a = abs(v)
    if 0.01 <= a < 1000:
        return C.fmt(v)
    return ("%." + str(cifras - 1) + "e") % v


def pm(v, f=f3):
    v = np.asarray([x for x in v if np.isfinite(x)], dtype=float)
    if v.size == 0:
        return "-"
    if v.size == 1:
        return f(v[0])
    return "%s ± %s" % (f(v.mean()), f(v.std(ddof=1)))


TEX_REEMPLAZOS = [("{", "\\{"), ("}", "\\}"), ("^", "\\textasciicircum{}"), ("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#"),
                  ("±", "$\\pm$"), ("−", "$-$"), ("–", "--"), ("°", "$^{\\circ}$"), ("×", "$\\times$"),
                  ("·", "$\\cdot$"), ("≈", "$\\approx$"), ("≤", "$\\le$"), ("≥", "$\\ge$"), ("→", "$\\to$"),
                  ("|", "$|$"), ("~", "\\textasciitilde{}"), ("<", "$<$"), (">", "$>$"), ("⁻⁶", "$^{-6}$"),
                  ("µ", "$\\mu$"), ("∠", "$\\angle$"), ("†", "$^{\\dagger}$"), ("²", "$^{2}$"), ("³", "$^{3}$")]


def tex(s):
    s = str(s)
    for a, b in TEX_REEMPLAZOS:
        s = s.replace(a, b)
    s = re.sub(r"(\d)e([+-]?)0*(\d+)", lambda m: "%s$\\times$10$^{%s%s}$" % (m.group(1), "-" if m.group(2) == "-" else "",
                                                                        m.group(3)), s)
    return s


def md(s):
    return str(s).replace("|", "\\|")


def escribir_tabla(nombre, titulo, bloques, notas, etiqueta_tex=None, pequena=True):
    """bloques: lista de (subtitulo o None, cabecera, filas, alineacion). Una fila '---' = separador (\\midrule)."""
    TAB.mkdir(parents=True, exist_ok=True)
    L = ["# %s" % titulo, ""]
    for sub, cab, filas, _ in bloques:
        if sub:
            L += ["**%s**" % sub, ""]
        L.append("| " + " | ".join(md(c) for c in cab) + " |")
        L.append("|" + "---|" * len(cab))
        for f in filas:
            if f == "---":
                continue
            assert len(f) == len(cab), (nombre, f)
            L.append("| " + " | ".join(md(c) for c in f) + " |")
        L.append("")
    if notas:
        L += ["Notas:", ""] + ["- " + n for n in notas]
    (TAB / (nombre + ".md")).write_text("\n".join(L) + "\n", encoding="utf-8")
    T = ["% " + nombre + ": generado por experimentos/informe/tablas.py (no editar a mano)",
         "\\begin{table}[htbp]", "\\centering", "\\small" if pequena else "", "\\caption{%s}" % tex(titulo),
         "\\label{tab:%s}" % (etiqueta_tex or nombre)]
    for i, (sub, cab, filas, alin) in enumerate(bloques):
        if i:
            T.append("\\par\\medskip")
        if sub:
            T.append("\\textit{%s}\\par\\smallskip" % tex(sub))
        T.append("\\begin{tabular}{%s}" % (alin or ("l" + "r" * (len(cab) - 1))))
        T.append("\\toprule")
        T.append(" & ".join("\\textbf{%s}" % tex(c) for c in cab) + " \\\\")
        T.append("\\midrule")
        for f in filas:
            if f == "---":
                T.append("\\midrule")
            else:
                T.append(" & ".join(tex(c) for c in f) + " \\\\")
        T.append("\\bottomrule")
        T.append("\\end{tabular}")
    if notas:
        T.append("\\par\\smallskip")
        T.append("\\parbox{\\linewidth}{\\footnotesize " + " ".join(tex(n) for n in notas) + "}")
    T.append("\\end{table}")
    (TAB / (nombre + ".tex")).write_text("\n".join(t for t in T if t != "") + "\n", encoding="utf-8")
    print("tabla", nombre)


def leer(ruta):
    with open(str(ruta)) as f:
        return list(csv.DictReader(f))


# ================================================================== paso 1: ruido absoluto
def t_ruido_absoluto():
    filas_csv = leer(C.DATOS_INF / "ruido_absoluto.csv")
    filas = []
    res = {}
    for g in C.GRUPOS:
        def vals(m, col):
            out = []
            for s in C.SEMILLAS:
                v = [float(r[col]) for r in filas_csv if r["grupo"] == g and r["modelo"] == m and int(r["semilla"]) == s]
                out.append(np.mean(v))
            return out
        rr = vals("cand", "rug_abs_real")[0]
        pr = vals("cand", "p_alta_real")[0]
        qr = vals("cand", "rms_alta_real")[0]
        filas.append([g, "real", fsci(rr), "1", fsci(pr), fsci(qr), "1"])
        res[(g, "real")] = (rr, pr, qr)
        for m in C.MODELOS:
            ra, rs_, pa, qa, ps = (vals(m, c) for c in ("rug_abs_sint", "rug_sr", "p_alta_sint", "rms_alta_sint",
                                                         "p_alta_sr"))
            filas.append([g, C.ETIQ_CORTA[m], pm(ra, fsci), pm(rs_), pm(pa, fsci), pm(qa, fsci), pm(ps)])
            res[(g, m)] = (np.mean(ra), np.mean(pa), np.mean(qa))
        filas.append("---")
    escribir_tabla(
        "ruido_absoluto", "Ruido absoluto: rugosidad y potencia de la banda alta (5.4–10 kHz), real y modelos",
        [(None, ["grupo", "conjunto", "rugosidad abs.", "rugosidad s/r", "potencia banda alta", "RMS banda alta",
                 "potencia s/r"], filas[:-1], "llrrrrr")],
        ["Todo [medido] en escala min–max (fracción del rango real de cada canal); media de las 3 fases dentro de "
         "cada semilla y luego media ± desv. entre semillas 0-2 (ddof=1).",
         "Rugosidad abs. = media de |2.ª diferencia| sobre ventanas y posiciones. Potencia banda alta = suma, en los "
         "componentes k = 13–24 de la rfft de 48 muestras (5.4–10 kHz), de la media de |X_k|² de la ventana sin su recta "
         "de mínimos cuadrados (rfft sin normalizar). RMS banda alta = raíz de la potencia media equivalente por "
         "Parseval [cálculo], en fracción del rango.",
         "Fuente: results/acople/ruido/{rugosidad_posicion,cociente_espectral}.csv (ruido_acople.py) → "
         "results/informe/datos/ruido_absoluto.csv. s/r = sintético/real."])
    return res


# ================================================================== tensiones (compacta) y BUS10
def real_w1(g):
    val = C.metricas(g)
    return float(np.mean([val[("real_vs_real_401", "w1_" + c)] for c in C.CORTO]))


METR_TENS = [
    ("desv. Vb−Va (°)", lambda g, f: C.por_semilla(g, f, "desfase_Vb-Va_std")),
    ("desv. Vc−Va (°)", lambda g, f: C.por_semilla(g, f, "desfase_Vc-Va_std")),
    ("% fuera de [0,1]", lambda g, f: C.por_semilla(g, f, "fuera_pct_%s", True)),
    ("rugosidad s/r", lambda g, f: C.por_semilla(g, f, "rug_sr_%s", True)),
    ("dist. log-espectral sin recta (déc.)", lambda g, f: C.por_semilla(g, f, "dlogesp_sin_recta_%s", True)),
    ("W1 (min–max)", lambda g, f: [real_w1(g)] if f == "real" else C.por_semilla(g, f, "w1_%s", True)),
    ("curtosis en exceso", lambda g, f: C.por_semilla(g, f, "curt_%s", True)),
    ("radio PCA 3 canales (s/r)", lambda g, f: C.por_semilla(g, f, "pca_radio")),
    ("discriminativa h10 |acc−0.5|", lambda g, f: C.disc_por_semilla(g, f, True)),
]


def t_tensiones():
    filas = []
    for nombre, fn in METR_TENS:
        for g in C.GRUPOS:
            r = fn(g, "real")
            celda_r = pm(r) if len(r) > 1 else f3(r[0])
            if nombre.startswith("discriminativa"):
                celda_r = pm(r) + " (piso)"
            filas.append([nombre if g == "BUS10" else "", g, celda_r] + [pm(fn(g, m)) for m in C.MODELOS])
        filas.append("---")
    escribir_tabla(
        "T_tensiones", "Grupos de tensión: métricas clave de la candidata por canal, (a) DFT 147 y (b) DFT por fase",
        [(None, ["métrica", "grupo", "real", "candidata", "(a)", "(b)"], filas[:-1], "llrrrr")],
        ["Todo [medido] (analisis_grupo.py; resumen en results/acople/tabla_tensiones.md). Modelos: media ± desv. "
         "entre semillas 0-2 (ddof=1); las métricas por fase se promedian primero sobre las 3 fases de cada semilla.",
         "Real: desfases y curtosis del real; % fuera 0 y rugosidad 1 por construcción; W1 real = real contra real "
         "(bloques de 401 muestras pares vs impares); PCA real = muestra real contra el ajuste; discriminativa real = "
         "piso real contra real (3 semillas).",
         "Discriminativa: GRU con hidden = 10, 2000 iteraciones, partición por bloques de tiempo, sin recorte "
         "(calibrada solo con BUS10, semilla 0). (b) es el modelo principal."])


def t_bus10():
    g = "BUS10"
    fams = ["real", "barajado"] + C.MODELOS
    filas = []

    def fila(nombre, fn):
        filas.append([nombre] + [(f3(fn(f)[0]) if f in ("real", "barajado") else pm(fn(f))) for f in fams])

    for c in C.CORTO:
        fila("% fuera — " + c, lambda f: C.por_semilla(g, f, "fuera_pct_" + c))
    filas.append("---")
    for c in C.CORTO:
        fila("rugosidad s/r — %s" % c, lambda f: C.por_semilla(g, f, "rug_sr_" + c))
    for c in C.CORTO:
        fila("dist. log-esp. sin recta — %s" % c, lambda f: C.por_semilla(g, f, "dlogesp_sin_recta_" + c))
    filas.append("---")
    val = C.metricas(g)
    for c in C.CORTO:
        fila("W1 — %s" % c, lambda f: [val[("real_vs_real_401", "w1_" + c)]] if f == "real"
             else C.por_semilla(g, f, "w1_" + c))
    for c in C.CORTO:
        fila("curtosis — %s" % c, lambda f: C.por_semilla(g, f, "curt_" + c))
    fila("radio PCA 3 canales (s/r)", lambda f: C.por_semilla(g, f, "pca_radio"))
    filas.append("---")
    for m, n in (("desfase_Vb-Va_media", "Vb−Va media (°)"), ("desfase_Vb-Va_std", "Vb−Va desv. (°)"),
                 ("desfase_Vb-Va_R", "Vb−Va R"), ("desfase_Vc-Va_media", "Vc−Va media (°)"),
                 ("desfase_Vc-Va_std", "Vc−Va desv. (°)"), ("desfase_Vc-Va_R", "Vc−Va R"),
                 ("corr_Va_Vb", "corr. Va–Vb"), ("corr_Va_Vc", "corr. Va–Vc"), ("corr_Vb_Vc", "corr. Vb–Vc")):
        fila(n, lambda f, m=m: C.por_semilla(g, f, m))
    filas.append("---")
    for h10, n in ((False, "discriminativa h1"), (True, "discriminativa h10")):
        filas.append([n] + [pm(C.disc_por_semilla(g, f, h10)) for f in fams])
    escribir_tabla(
        "T_bus10", "BUS10 (Va, Vb, Vc): real, barajado, candidata, (a) y (b)",
        [(None, ["métrica", "real", "barajado", "candidata", "(a)", "(b)"], filas, "lrrrrr")],
        ["Todo [medido] (results/acople/grupos/BUS10/metricas_bus10.csv y results/acople/disc_bus10*.csv). Modelos: "
         "media ± desv. entre semillas 0-2 (ddof=1). Escala min–max = min/max real de cada canal.",
         "Barajado = fases b y c reales permutadas entre ventanas (conserva la marginal; rompe la relación entre fases). "
         "Desfases: fase del fundamental de 49.9 Hz por mínimos cuadrados en cada ventana de 48; R = 1 desfase fijo, 0 "
         "uniforme. Discriminativa |acc − 0.5| (0 indistinguible, 0.5 separación perfecta), sin recorte; h1 = regla "
         "del TimeGAN con 3 canales, h10 = la de 20 canales; real = piso real contra real.",
         "Candidata s1 y s2: 3991 ventanas (resto 19 953)."])


# ================================================================== TimeGAN parcial
def t_timegan_parcial():
    filas_csv = leer(C.ACOPLE / "tabla_timegan_parcial.csv")

    def v(tipo, clave, metrica, conj):
        return [float(r["valor"]) for r in filas_csv if r["tipo"] == tipo and r["clave"] == clave and
                r["metrica"] == metrica and r["conjunto"] == conj]

    def por_semilla_grupo(fases, metrica, conj):
        if conj in ("real", "tg"):
            return [np.mean([v("canal", c, metrica, conj)[0] for c in fases])]
        cols = [v("canal", c, metrica, conj) for c in fases]
        return [np.mean([cc[s] for cc in cols]) for s in range(len(cols[0]))]

    fA = []
    for g in C.GRUPOS:
        fases = C.FASES[g]
        for metrica, n in (("w1", "W1 medio"), ("curt", "curtosis media")):
            fA.append([g if metrica == "w1" else "", n] + [
                f3(por_semilla_grupo(fases, metrica, k)[0]) if k in ("real", "tg") else pm(por_semilla_grupo(fases, metrica, k))
                for k in ("real", "tg", "cand", "fft")])
            if g == "BUS10" and metrica == "w1":
                tgw = v("canal", "BUS10Va", "w1", "tg")[0]
                num("W1 del TimeGAN en BUS10Va (base de un valor por ventana, escala min–max)", "%.4f" % tgw, "fracción del rango",
                    "[medido]", "results/acople/tabla_timegan_parcial.csv")
        fA.append("---")
    fB = []
    for g in C.GRUPOS:
        fases = C.FASES[g]
        for i, j in ((0, 1), (0, 2), (1, 2)):
            par = "%s–%s" % (fases[i], fases[j])
            par_c = par.replace("_FLT", "")
            fila = [g if (i, j) == (0, 1) else "", "%s–%s" % (C.CORTO[i], C.CORTO[j])]
            for k in ("real", "tg", "cand", "fft"):
                x = [float(r["valor"]) for r in filas_csv if r["tipo"] == "corr" and r["metrica"] in (par, par_c)
                     and r["conjunto"] == k]
                fila.append(f3(x[0]) if k in ("real", "tg") else pm(x))
            fB.append(fila)
        fB.append("---")
    fC = []
    for r in filas_csv:
        if r["tipo"] == "ident" and r["conjunto"] == "real5":
            clave = r["clave"]
            med = lambda conj: [float(q["valor"].split("|")[0]) for q in filas_csv if q["tipo"] == "ident" and
                                q["clave"] == clave and q["conjunto"] == conj]
            fC.append([clave, fsci(med("real5")[0]), fsci(med("tg")[0]), pm(med("cand"), fsci)])
    fD = [["% fuera de [0,1]", "la sigmoide de salida del TimeGAN lo deja en (0,1) por arquitectura"],
          ["rugosidad, espectro, dist. log-espectral", "piden la ventana de 48 completa; el CSV tiene un valor por ventana"],
          ["desfases Vb−Va, Vc−Va", "se ajusta una senoide por ventana; no hay ventanas"],
          ["PCA de ventanas (3 o 20 canales)", "opera sobre ventanas (48 × canales)"],
          ["discriminativa y predictiva", "entrenan con secuencias de 48; no hay ventanas generadas guardadas"],
          ["zona sana / falla", "las filas no tienen índice temporal (orden barajado)"]]
    escribir_tabla(
        "T_timegan_parcial", "Comparación parcial con el TimeGAN (synthetic_pmu_data.csv, un valor por ventana)",
        [("A. Distribución de valores por grupo (escala min–max)", ["grupo", "métrica", "real", "TimeGAN", "candidata",
                                                                     "(b)"], fA[:-1], "llrrrr"),
         ("B. Correlación entre fases en la misma fila", ["grupo", "par", "real", "TimeGAN", "candidata", "(b)"],
          fB[:-1], "llrrrr"),
         ("C. Identidades físicas: error medio / rango del canal", ["identidad", "real redondeado", "TimeGAN",
                                                                   "candidata"], fC, "lrrr"),
         ("D. No comparable con este archivo", ["métrica", "motivo"], fD, "ll")],
        ["Todo [medido] (timegan_parcial.py). TimeGAN: un solo modelo (n = 1, corrida completa con "
         "--emb_iteration 60000 --sup_iteration 60000 --joint_iteration 15000, sin pesos guardados). FF: media ± desv. "
         "entre semillas 0-2.",
         "Misma base para FF: posición 0 de cada ventana + cola de la última y redondeo a 5 decimales, como "
         "data_out.export_to_csv. W1 real = real contra real (bloques de 401 filas pares vs impares). Curtosis de un "
         "seno puro: −1.5.",
         "Identidades: el redondeo a 5 decimales pone un piso (columna real redondeado). (b) no genera corrientes. El "
         "TimeGAN es condicional en Etiqueta (umbral de |BUS10Va|); FF no."])


# ================================================================== tiempos
def leer_json(ruta):
    return json.load(open(str(ruta)))


def t_tiempos():
    filas = []
    # linea base
    seg, tot = [], []
    for run in ("s0_e2000_lr1e-4_p5_rep", "s1_e2000_lr1e-4_p5_base", "s2_e2000_lr1e-4_p5_base"):
        d = leer_json(C.RUNS / run / "pmu_sintetico.json")
        seg += [x["segundos"] for x in d["por_canal"].values()]
        tot.append(d["tiempo_esta_invocacion_s"])
    filas.append(["línea base por canal (1e-4, decaimiento, 2000 ép.)", "49", "302 550 por canal",
                  "%.0f–%.0f" % (min(seg), max(seg)), "%.0f–%.0f (20 canales)" % (min(tot), max(tot)),
                  "6 procesos × 1 hilo"])
    seg0 = [x["segundos"] for x in leer_json(C.RUNS / "candidata_s0" / "pmu_sintetico.json")["por_canal"].values()]
    t0 = leer_json(C.RUNS / "candidata_s0" / "pmu_sintetico.json")["tiempo_esta_invocacion_s"]
    seg12, t12 = [], []
    for s in (1, 2):
        d = leer_json(C.RUNS / ("candidata_s%d" % s) / "pmu_sintetico.json")
        seg12 += [x["segundos"] for x in d["por_canal"].values()]
        t12.append(d["tiempo_esta_invocacion_s"])
    filas.append(["candidata por canal s0 (5e-5 constante, 8000 ép.)", "49", "302 550 por canal (6 051 000 en 20)",
                  "%.0f–%.0f" % (min(seg0), max(seg0)), "%.0f (20 canales)" % t0, "6 procesos × 1 hilo"])
    filas.append(["candidata por canal s1, s2 (a la vez)", "49", "302 550 por canal",
                  "%.0f–%.0f" % (min(seg12), max(seg12)), "%.0f y %.0f (20 canales)" % tuple(t12),
                  "2 corridas × 6 procesos"])
    num("Tiempo de la candidata por canal, s0 (20 canales, 8000 épocas)", "%.0f (%.1f h)" % (t0, t0 / 3600), "s",
        "[medido]", "results/runs/candidata_s0/pmu_sintetico.json")
    for m, d_, par, et in (("acop", "147", "420 444 por grupo", "(a) DFT 147"), ("fft", "150 (3 × 50)", "422 850 por grupo",
                                                                               "(b) DFT por fase")):
        for g in C.GRUPOS:
            t = [leer_json(C.RUNS / (C.PATRON[m] % (g, s)) / "pmu_sintetico.json")["tiempo_esta_invocacion_s"]
                 for s in C.SEMILLAS]
            filas.append(["%s, %s (8000 ép.)" % (et, g), d_, par, "-", "%.0f–%.0f" % (min(t), max(t)),
                          "3 corridas × 4 hilos"])
            if m == "fft" and g == "BUS10":
                num("Tiempo de entrenamiento de (b) en BUS10 (por semilla, 8000 épocas)",
                    "%.0f–%.0f (≈%.0f min)" % (min(t), max(t), np.mean(t) / 60), "s", "[medido]",
                    "results/runs/acoplefft_BUS10_s*/pmu_sintetico.json")
    filas.append(["TimeGAN (60000 / 60000 / 15000 it., lote 128)", "20 canales × 48", "no calculado",
                  "-", "no medido (~2 días según su autor [informe])", "no registrado"])
    escribir_tabla(
        "T_tiempos", "Tiempos de entrenamiento medidos y tamaño de los modelos",
        [(None, ["modelo", "d (entrada)", "parámetros", "s por canal", "s por corrida", "paralelismo"], filas,
          "lllrrl")],
        ["FF: tiempos [medido] de los .json de cada corrida (tiempo de pared; CPU WSL, 20 núcleos, PyTorch 1.3.1, sin "
         "GPU). Parámetros [medido] contando los de FourierFlowSafe/FourierFlowFase (hidden 200, 3 flujos); el de (b) "
         "coincide con el .pt guardado. d = 49 (DFT de 49 por canal), 147 (una DFT de 147 sobre las 3 fases), "
         "150 = 3 × (25 Re + 25 Im) en (b).",
         "Tiempos de (b) en BUS14 (~3300 s) más altos por pruebas de TensorFlow simultáneas el 13 de noviembre "
         "(informe_tarea_13nov.md); candidata s1 y s2 corrieron a la vez (mismo instante de inicio). TimeGAN: "
         "configuración de su autor; tiempo y parámetros no medidos aquí."])


# ================================================================== protocolo y configuracion
def t_protocolo():
    filas = [
        ["datos", "PMU_AlexyDonald2.csv (20 001 × 20, 20 kHz, 1 s)", "el mismo archivo (sha256 igual)"],
        ["canales modelados", "3 por modelo: grupos de tensión BUS10, BUS14, L2V, L4V (12 canales); corrientes no",
         "los 20 canales a la vez"],
        ["ventana", "49 muestras para entrenar, recortada a 48", "48 muestras"],
        ["paso entre ventanas", "5 (3991 ventanas de entrenamiento)", "1 (19 953 ventanas, barajadas)"],
        ["normalización", "min–max por canal sobre toda la serie + estandarización interna de cada componente DFT",
         "min–max por canal sobre toda la serie ((x − min)/(max − min + 1e-7))"],
        ["condicionamiento", "ninguno", "Etiqueta (umbral de |BUS10Va|) como entrada de todas las redes"],
        ["arquitectura", "flujo normalizante espectral (Fourier Flows): DFT por fase + 3 capas, ocultas 200",
         "TimeGAN con GRU: hidden 24, 4 capas (supervisor 3)"],
        ["pérdida", "máxima verosimilitud exacta (sin términos físicos)",
         "adversarial + supervisada + momentos + FFT + términos físicos"],
        ["iteraciones / épocas", "8000 épocas = 8000 pasos (lote completo)",
         "60 000 embebido + 60 000 supervisado + 15 000 conjunto"],
        ["tasa de aprendizaje", "Adam 5e-5 constante", "Adam por defecto de TF 1.x (1e-3; sin argumento)"],
        ["lote", "todas las ventanas en cada paso", "128"],
        ["salida", "sin restricción de rango", "sigmoide: siempre en (0, 1)"],
        ["semillas", "3 por modelo (0, 1, 2)", "1 corrida (sin semilla fija)"],
        ["hardware", "CPU (WSL, 20 núcleos), PyTorch 1.3.1, sin GPU", "no registrado"],
        ["artefactos", "pesos (.pt) y ventanas (N, 48, C) guardados", "solo synthetic_pmu_data.csv (sin pesos ni ventanas)"],
    ]
    escribir_tabla(
        "T_protocolo", "Protocolo de Fourier Flows (b) frente al TimeGAN del profesor",
        [(None, ["aspecto", "Fourier Flows (b)", "TimeGAN"], filas, "p{2.6cm}p{5.6cm}p{5.6cm}")],
        ["FF [medido] de results/runs/acoplefft_*/comando.txt y .json. TimeGAN [medido en el código] de la copia del "
         "semestre pasado (main_timegan.py, timegan.py, data_loading.py; puede no ser la versión actual); iteraciones "
         "confirmadas por su autor. En la fase conjunta cada iteración hace 2 pasos del generador y 1 del "
         "discriminador (este solo si su pérdida > 0.05)."], pequena=True)


def t_config_ff():
    d = leer_json(C.RUNS / "acoplefft_BUS10_s0" / "pmu_sintetico.json")
    pc = d["por_canal"]["BUS10Va"]
    cmd = (C.RUNS / "acoplefft_BUS10_s0" / "comando.txt").read_text().strip()
    filas = [
        ["modo", "--grupo-modo dft_fase (un flujo por grupo de 3 fases)"],
        ["grupos", "BUS10, BUS14, L2V, L4V (Va, Vb, Vc de cada uno)"],
        ["ventana de entrenamiento / salida", "%d / %d muestras" % (d["ventana_entrenamiento"], d["recorte"])],
        ["paso", "%d (%d ventanas de entrenamiento)" % (d["paso"], pc["n_ventanas_entrenamiento"])],
        ["normalización", d["normalizacion"]],
        ["dimensión espectral", "150 = 3 fases × 25 componentes × (Re, Im)"],
        ["capas de flujo / neuronas ocultas", "%d / %d" % (d["n_flows"], d["hidden"])],
        ["parámetros entrenables", "422 850"],
        ["optimizador", "Adam, lote completo (1 actualización por época)"],
        ["tasa de aprendizaje", "%g constante (gamma = %g)" % (pc["firma"]["lr"], pc["firma"]["gamma"])],
        ["épocas", "%d" % d["epocas"]],
        ["piso de la desv. espectral", "1e-6 (FourierFlowSafe)"],
        ["ventanas generadas", "%d por semilla" % d["n_muestras"]],
        ["semillas", "0, 1, 2 (semilla del grupo = 1000·s + 100 + índice del primer canal)"],
        ["hilos", "4 (OMP_NUM_THREADS = 4)"],
        ["guardado", "puntos 2000 y 4000; pesos y estadísticos (--guardar-pesos)"],
    ]
    escribir_tabla(
        "T_config_ff", "Configuración final de Fourier Flows (b)",
        [(None, ["hiperparámetro", "valor"], filas, "lp{8.5cm}")],
        ["[medido] de results/runs/acoplefft_BUS10_s0/pmu_sintetico.json y comando.txt (los 12 comandos solo difieren en "
         "--grupo, --semilla y --salida; informe_tarea_13nov.md). Comando: " +
         cmd.replace(str(C.ROOT) + "/", "").replace(str(Path.home()) + "/", "~/")])


# ================================================================== retos
def t_retos():
    filas = [
        ["1. Ruido y fuera de rango", "dónde caen los valores fuera; onda suavizada; real + ruido igual al temblor; "
         "senoide de 49.9 Hz ajustada por ventana (sin entrenar)",
         "línea base 18.09 % fuera; en el 99.2 % la onda suavizada también está fuera; real + ruido 0.63 %; la senoide "
         "ajustada sola deja 18.06 %: lo causa la amplitud/nivel de la onda, no el temblor"],
        ["2. Normalización", "cálculo + E2c (z-score, semilla 0, 2000 ép.)",
         "el modelo estandariza cada componente DFT: una normalización afín se anula (z-score y margen difieren de "
         "min–max en ~1e-6 del rango); E2c BUS10Va 10.51 % fuera vs 9.39 ± 3.1 % (sin efecto)"],
        ["3. Paso 5 vs 1", "E3: paso 1, 2000 ép., BUS10Va, BUS10Vc, L4Ia × 3 semillas",
         "sin efecto en BUS10Va/Vc (fuera 9.57 vs 9.39 %; 16.08 vs 15.05 %); L4Ia 41.4 ± 13.0 vs 48.1 ± 3.7 %"],
        ["4. Convergencia", "E1: 8000 ép. con decaimiento; E1b: tasa constante; validación en bloque sano",
         "con decaimiento casi no mejora (pérdida BUS10Va −111.1 → −121.8); 1e-4 constante da NaN en 9/9 (pasos "
         "4600–5700); 5e-5 constante, 8000 ép.: rugosidad s/r BUS10Va 32.5 → 21.5, BUS10Vc 58.9 → 31.2; L4Ia fuera "
         "48.1 → 3.6 %; validación −123.6 → −198.0; fuera de las tensiones sin cambio (9.2 y 15.7 %)"],
        ["5. Tres fases juntas", "acople (a) DFT 147 y (b) DFT por fase en 4 grupos × 3 semillas",
         "desv. Vb−Va BUS10: candidata 103.3 ± 0.9°, (a) 24.5 ± 0.3°, (b) 12.7 ± 2.1° (real 3.7°); ver T_tensiones"],
    ]
    escribir_tabla(
        "T_retos", "Retos del profesor (semana 11): prueba hecha y resultado medido",
        [(None, ["reto", "prueba", "resultado [medido]"], filas, "p{2.4cm}p{4.6cm}p{7.0cm}")],
        ["Fuentes: results/diagnosticos/informe_retos.md (retos 1-2), results/retos/analisis/reporte.txt y tablas "
         "(E1, E1b, E2c, E3), tabla_tensiones.md (reto 5). Canales de E1-E3: BUS10Va, BUS10Vc, L4Ia; semillas 0-2 "
         "(E2c solo semilla 0). Regla de efecto: |dif. de medias| > desv. entre semillas de la línea base (n = 3, "
         "descriptiva). E1b: el primer intento a 1e-4 dio NaN y la guardia reinició a 5e-5."])


# ================================================================== secuencias y falla
def t_secuencias():
    filas_csv = leer(C.DATOS_INF / "secuencias.csv")
    bloques = []
    for col, et in (("v0v1", "|V0| / |V1|"), ("v2v1", "|V2| / |V1|")):
        filas = []
        for g in C.GRUPOS:
            for k in ("real", "real_sana") + tuple(C.MODELOS):
                rr = [r for r in filas_csv if r["grupo"] == g and r["conjunto"] == k]
                med = [float(r[col + "_media"]) for r in rr]
                mdn = [float(r[col + "_mediana"]) for r in rr]
                dv = [float(r[col + "_desv"]) for r in rr]
                w = [float(r["w1_%s_vs_real" % col]) for r in rr if r["w1_%s_vs_real" % col]]
                nom = {"real": "real (todas)", "real_sana": "real (zona sana)"}.get(k) or C.ETIQ_CORTA[k]
                filas.append([g if k == "real" else "", nom, pm(med), pm(mdn), f3(np.mean(dv)),
                              pm(w) if w else "-"])
            filas.append("---")
        bloques.append((et, ["grupo", "conjunto", "media", "mediana", "desv. entre ventanas", "W1 vs real (todas)"],
                        filas[:-1], "llrrrr"))
    escribir_tabla(
        "T_secuencias", "Consistencia física: componentes simétricas por ventana de 48",
        bloques,
        ["[medido] Fasores de Va, Vb y Vc por ventana con el ajuste a + b cos + c sin a 49.9 Hz (unidades físicas); "
         "V0 = (Va + Vb + Vc)/3, V1 = (Va + a Vb + a² Vc)/3, V2 = (Va + a² Vb + a Vc)/3, a = 1∠120°. Modelos: media "
         "± desv. entre semillas 0-2 de la media (o mediana) por ventana; desv. entre ventanas promediada sobre semillas.",
         "Real (todas) incluye la falla y la sobretensión; zona sana = sin 1501-4582 ni 10500-13800 (L4V: 5700-10400). "
         "Con 48 muestras (0.12 ciclos) el ajuste es sensible al temblor: la dispersión del sintético incluye ese efecto. "
         "Datos: results/informe/datos/secuencias.csv."])


def t_falla():
    filas_csv = leer(C.DATOS_INF / "falla.csv")
    filas = []
    for g in C.GRUPOS:
        rr = lambda k, col: [float(r[col]) for r in filas_csv if r["grupo"] == g and r["conjunto"] == k]
        pico = rr("real", "pico_sano_fisico")[0]
        filas.append([g, "%.2f" % (pico / 1e3), f3(rr("real", "pct_amp_menor_31pct")[0])] +
                     [pm(rr(m, "pct_amp_menor_31pct")) for m in C.MODELOS] +
                     [f3(rr("real", "pct_amp_mayor_120pct")[0]), pm(rr("fft", "pct_amp_mayor_120pct"))])
    escribir_tabla(
        "T_falla", "Ventanas tipo falla: amplitud ajustada de Va menor al 31 % del pico sano",
        [(None, ["grupo", "pico sano (kV)", "real", "candidata", "(a)", "(b)", "real > 120 %", "(b) > 120 %"],
          filas, "lrrrrrrr")],
        ["[medido] % de ventanas de 48 con amplitud ajustada (senoide de 49.9 Hz) de la fase a del grupo < 0.31 × pico "
         "sano (mediana de la amplitud ajustada del real en la zona sana). Modelos: media ± desv. entre semillas 0-2. "
         "Las dos últimas columnas: % de ventanas con amplitud > 1.2 × pico sano (dispersión hacia arriba).",
         "El 31 % es el umbral instantáneo de Etiqueta aplicado a la amplitud; en BUS14 y L2V el real no tiene ventanas "
         "bajo el umbral. Datos: results/informe/datos/falla.csv."])


# ================================================================== 20 canales
def t_20canales():
    rr = leer(C.ROOT / "results" / "metricas_tf" / "temporales_s0.csv")
    filas = []
    for fuente, nom in (("real", "real vs real (piso)"), ("barajado", "barajado (control)"),
                        ("ff_base", "FF línea base s0"), ("ff_candidata", "FF candidata s0")):
        for rec in ("no", "si"):
            sel = [r for r in rr if r["fuente"] == fuente and r["recorte"] == rec]
            if not sel:
                continue
            g = lambda met, var: [r for r in sel if r["metrica"] == met and r["variante"] == var]
            d = g("disc", "-")
            fila = [nom, "sí" if rec == "si" else "no", "%.4f" % float(d[0]["score"]) if d else "-"]
            for var in ("todas", "sin_L4Ic", "sin_faseC"):
                p_ = g("pred", var)
                fila.append("%.4f" % float(p_[0]["score"]) if p_ else "-")
            fila.append(sel[0]["fuera_pct"])
            filas.append(fila)
    fuga = (C.DATOS_INF / "fuga.txt").read_text()
    m = dict((k.strip(), float(v)) for k, v in re.findall(r"^(.*?)\s+n_in=\s*\d+\s+MAE lineal \(prueba\)=([\d.]+)", fuga, re.M))
    pers = float(re.search(r"persistencia.*MAE=([\d.]+)", fuga).group(1))
    media = float(re.search(r"media de entren.*MAE=([\d.]+)", fuga).group(1))
    filas2 = [["persistencia (L4Vc(t) como predicción de t+1)", "-", "%.5f" % pers],
              ["media de entrenamiento", "-", "%.5f" % media]]
    for k, v in m.items():
        n_in = re.search(re.escape(k) + r"\s+n_in=\s*(\d+)", fuga).group(1)
        filas2.append(["regresión lineal, " + k.replace("idem", "ídem"), n_in, "%.5f" % v])
    escribir_tabla(
        "T_20canales", "Métricas temporales con los 20 canales (semana 11, semilla 0)",
        [("A. Discriminativa |acc − 0.5| y predictiva (MAE de L4Vc un paso adelante, escala del TimeGAN)",
          ["fuente", "recorte", "discriminativa", "pred. todas", "pred. sin L4Ic", "pred. sin fase c", "% fuera"],
          filas, "llrrrrr"),
         ("B. Filtración de la predictiva: regresión lineal real → real (fuga.py)", ["entradas", "n entradas",
                                                                                     "MAE (prueba)"], filas2, "lrr")],
        ["[medido] results/metricas_tf/temporales_s0.csv (correr_metricas_tf.py; partición por bloques de tiempo con hueco "
         "de 47; discriminativa GRU hidden = 10, 2000 it.; predictiva 5000 it.). Completo para semilla 0 (24 corridas); "
         "no hay semillas 1-2, ni modelos (a)/(b), ni TimeGAN (no hay ventanas suyas).",
         "Filtración: con el real, L4Vc(t+1) se predice con MAE 0.0035 porque L4Vc es reconstruible desde otros canales "
         "(L4Ic = L4Vc·1e-6, BUS10Vc ~ L4Vc). Una regresión lineal sin ninguna señal de fase c ni L4In sigue dando "
         "MAE 0.0025, por debajo de la persistencia (0.0045); solo al quitar también la fase b sube a 0.035. Los FF "
         "(0.27-0.29) quedan al nivel del barajado (0.28) y de predecir la media (0.285): la predictiva mide sobre todo "
         "si se conserva la relación entre canales.",
         "Tabla B: fuga.py ejecutado el 2026-11-21 (regresión lineal; no entrena ningún generador)."])


# ================================================================== numeros clave
def numeros_clave(ruido):
    g = "BUS10"
    real_desf = C.por_semilla(g, "real", "desfase_Vb-Va_std")[0]
    sana = [float(r["valor"]) for r in leer(C.ACOPLE / "BUS10" / "metricas.csv")
            if r["conjunto"] == "real" and r["metrica"] == "desfase_Vb-Va_std_sana_deg"][0]
    num("Desv. del desfase Vb−Va del real en BUS10 (todas las ventanas / zona sana)",
        "%.2f / %.2f" % (real_desf, sana), "°", "[medido]",
        "results/acople/grupos/BUS10/metricas_bus10.csv; results/acople/BUS10/metricas.csv (zona sana)")
    for m in C.MODELOS:
        v = C.por_semilla(g, m, "desfase_Vb-Va_std")
        num("Desv. del desfase Vb−Va en BUS10, %s" % C.ETIQ[m], pm(v), "°", "[medido]",
            "results/acople/grupos/BUS10/metricas_bus10.csv")
    for gg in C.GRUPOS[1:]:
        v = C.por_semilla(gg, "fft", "desfase_Vb-Va_std")
        num("Desv. del desfase Vb−Va, (b), %s (real %.2f°)" % (gg, C.por_semilla(gg, "real", "desfase_Vb-Va_std")[0]),
            pm(v), "°", "[medido]", "results/acople/grupos/%s/metricas_%s.csv" % (gg, gg.lower()))
    num("% fuera de [0,1] en BUS10 (media de 3 fases): candidata / (a) / (b)",
        " / ".join(pm(C.por_semilla(g, m, "fuera_pct_%s", True)) for m in C.MODELOS), "%", "[medido]",
        "results/acople/tabla_tensiones.md")
    num("Valores del TimeGAN fuera de [0,1] (sigmoide de salida; no comparable)", "0 de 400 000", "valores",
        "[medido]", "results/acople/tabla_timegan_parcial.md")
    v = C.por_semilla("BUS14", "cand", "fuera_pct_%s", True)
    num("% fuera de [0,1] en BUS14, candidata", pm(v), "%", "[medido]", "results/acople/tabla_tensiones.md")
    v = C.por_semilla("L2V", "acop", "rug_sr_%s", True)
    num("Rugosidad s/r en L2V, (a)", pm(v), "-", "[medido]", "results/acople/tabla_tensiones.md")
    num("Rugosidad s/r en BUS10: candidata / (a) / (b)",
        " / ".join(pm(C.por_semilla(g, m, "rug_sr_%s", True)) for m in C.MODELOS), "-", "[medido]",
        "results/acople/tabla_tensiones.md")
    num("Rugosidad absoluta del real (BUS10 / BUS14 / L2V / L4V)",
        " / ".join("%.2e" % ruido[(gg, "real")][0] for gg in C.GRUPOS), "fracción del rango", "[medido]",
        "results/informe/tablas/ruido_absoluto.md")
    num("Rugosidad absoluta de (b) (BUS10 / BUS14 / L2V / L4V)",
        " / ".join("%.2e" % ruido[(gg, "fft")][0] for gg in C.GRUPOS), "fracción del rango", "[medido]",
        "results/informe/tablas/ruido_absoluto.md")
    num("Discriminativa h10 en BUS10: candidata / (a) / (b)",
        " / ".join(pm(C.disc_por_semilla(g, m, True)) for m in C.MODELOS), "|acc − 0.5|", "[medido]",
        "results/acople/disc_bus10_h10.csv")
    num("Discriminativa h10 en BUS10, piso real vs real", pm(C.disc_por_semilla(g, "real", True)), "|acc − 0.5|",
        "[medido]", "results/acople/disc_bus10_h10.csv")
    num("Discriminativa h10 en L4V, (b)", pm(C.disc_por_semilla("L4V", "fft", True)), "|acc − 0.5|", "[medido]",
        "results/acople/grupos/L4V/disc_l4v_h10.csv")
    num("Radio PCA 3 canales BUS10 (s/r), (b)", pm(C.por_semilla(g, "fft", "pca_radio")), "-", "[medido]",
        "results/acople/tabla_tensiones.md")
    # mejoras relativas
    for nombre, fn in (("desv. Vb−Va", lambda m: C.por_semilla(g, m, "desfase_Vb-Va_std")),
                       ("% fuera", lambda m: C.por_semilla(g, m, "fuera_pct_%s", True)),
                       ("discriminativa h10", lambda m: C.disc_por_semilla(g, m, True))):
        a, b = np.mean(fn("cand")), np.mean(fn("fft"))
        num("Cambio relativo de (b) frente a la candidata en BUS10, %s" % nombre, "%+.0f %%" % (100 * (b - a) / a),
            "%", "[cálculo]", "medias de las 3 semillas (tablas/T_bus10.md)")
    tb = leer(C.DATOS_INF / "timegan_base.csv")
    for gg in ("BUS10", "BUS14"):
        r_tg = [float(r["radio_sobre_real"]) for r in tb if r["grupo"] == gg and r["conjunto"] == "tg"][0]
        r_b = [float(r["radio_sobre_real"]) for r in tb if r["grupo"] == gg and r["conjunto"] == "fft"]
        num("Radio PCA de valores puntuales %s (s/r): TimeGAN / (b)" % gg, "%.3f / %s" % (r_tg, pm(r_b)), "-",
            "[medido]", "results/informe/datos/timegan_base.csv")
    fa = leer(C.DATOS_INF / "falla.csv")
    num("% de ventanas tipo falla en BUS10 (amplitud de Va < 31 % del pico sano): real / candidata / (a) / (b)",
        " / ".join(pm([float(r["pct_amp_menor_31pct"]) for r in fa if r["grupo"] == "BUS10" and r["conjunto"] == k])
                   for k in ["real"] + C.MODELOS), "%", "[medido]", "results/informe/datos/falla.csv")
    sq = leer(C.DATOS_INF / "secuencias.csv")
    for k in ("real_sana", "real", "fft"):
        v = [float(r["v0v1_media"]) for r in sq if r["grupo"] == "BUS10" and r["conjunto"] == k]
        num("|V0|/|V1| medio por ventana en BUS10, %s" % {"real_sana": "real zona sana", "real": "real (todas)",
                                                           "fft": "(b)"}[k], pm(v), "-", "[medido]",
            "results/informe/datos/secuencias.csv")
    num("Ventanas: entrenamiento por canal o grupo (paso 5) / generadas por semilla / reales de 48 (paso 1)",
        "3991 / 19 953 / 19 954", "ventanas", "[medido]", "results/runs/*/pmu_sintetico.json")
    num("Corridas de entrenamiento completas (línea base 4, candidata 3, (a) 12, (b) 12, retos E1 3, E1b 3, E2c 1, E3 3)",
        "41", "corridas", "[medido]", "results/runs/, results/retos/")
    num("Error de la identidad L2Ia = L2Va·1e-6 en el real (máx. / rango)", "5.9e-08", "-", "[medido]",
        "figs/F_corrientes; tabla_timegan_parcial.md")
    num("Parámetros: por canal (d = 49) / (a) (d = 147) / (b) (d = 150)", "302 550 / 420 444 / 422 850", "parámetros",
        "[medido]", "tablas/T_tiempos.md")
    num("Validación BUS10Va (bloque sano), 5e-5 constante: época 2000 → 8000 (media de 3 semillas)",
        "−123.6 → −198.0", "−log-verosimilitud", "[medido]", "results/retos/E1b/*/pmu_sintetico.json")

    L = ["# Números clave para el informe y el póster", "",
         "Generado por `experimentos/informe/tablas.py` (no editar a mano). Media ± desv. entre semillas 0-2 (ddof=1) "
         "salvo indicación. [medido] = sale de datos o código; [cálculo] = cuenta sobre lo medido.", "",
         "| # | número | valor | unidad | marca | archivo |", "|---|---|---|---|---|---|"]
    for i, (d, v, u, mk, a) in enumerate(NUM, 1):
        L.append("| %d | %s | %s | %s | %s | `%s` |" % (i, d.replace("|", "\\|"), v, u.replace("|", "\\|"), mk, a))
    (C.INFORME / "numeros_clave.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("numeros_clave.md:", len(NUM), "números")


def main():
    ruido = t_ruido_absoluto()
    t_tensiones()
    t_bus10()
    t_timegan_parcial()
    t_tiempos()
    t_protocolo()
    t_config_ff()
    t_retos()
    t_secuencias()
    t_falla()
    t_20canales()
    numeros_clave(ruido)


if __name__ == "__main__":
    main()
