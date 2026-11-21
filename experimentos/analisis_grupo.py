#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
analisis_grupo.py -- Generaliza analisis_bus10.py a cualquier grupo de tres fases de tension (BUS10, BUS14, L2V, L4V).
Solo lectura y calculo (no entrena). Mismas metricas, tabla y figuras que analisis_bus10.py; con --grupo BUS10 da la
misma tabla (verificado contra results/acople/tabla_bus10.md).

Conjuntos: real (19 954 ventanas de 48, paso 1), barajado (fases b y c reales mezcladas entre ventanas, semilla 0),
candidata por canal (results/runs/candidata_s*, se toman los 3 canales), (a) = una DFT de 147 sobre las fases
concatenadas (results/runs/acople_<grupo>_s*), (b) = una DFT de 49 por fase (results/runs/acoplefft_<grupo>_s*; solo si
estan todas las semillas pedidas, o las que haya con --b-parcial) y, con --timegan, las ventanas del TimeGAN.
Escala minmax: min/max REAL de cada canal (toda la serie). El real queda en [0,1] por construccion.
Metricas: ver analisis_bus10.py (fuera de rango, similitud por fase, ruido, relacion entre fases, discriminativa).

TimeGAN (--timegan archivo.npy): ventanas (N, 48, 20) en el orden de CANALES (= orden del TimeGAN). --escala 01 (por
defecto): la salida `generated_data` de timegan() (sigmoide, escala (x-min)/(max-min+1e-7) con el min/max real de cada
canal); se pasa a unidades fisicas con x = s*(max-min+1e-7) + min. --escala fisica: ya en unidades fisicas. Se agrega
la columna "TimeGAN" (un solo modelo: n=1). La discriminativa del TimeGAN se lee del mismo CSV (fuente 'timegan',
calculada con metricas_tf/disc_grupo.py --timegan).
--semillas 0,1,2 (por defecto): semillas de los modelos FF que se usan.

Salidas (--salida, por defecto results/acople/grupos/<grupo>/): metricas_<g>.csv, fuera_rango_<g>.csv,
analisis_<g>.txt, tabla_<g>.md/.csv y figs_<g>/F1-F4 (g = grupo en minusculas). --solo-tabla rehace la tabla desde
metricas_<g>.csv. No sobrescribe metricas_<g>.csv salvo con --sobrescribir.
--resumen: tabla de los 4 grupos (results/acople/tabla_tensiones.md/.csv) desde los metricas_<g>.csv y los CSV de la
discriminativa ya calculados (media de las tres fases por semilla y luego media +- desv entre semillas).
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experimentos"))
import evaluar_acople as ea  # noqa: E402
import graficas_comparacion as gc  # noqa: E402
import metricas_semillas as ms  # noqa: E402

F = ms.F
GRUPOS_FASES = {"BUS10": ["BUS10Va", "BUS10Vb", "BUS10Vc"], "BUS14": ["BUS14Va", "BUS14Vb", "BUS14Vc"],
                "L2V": ["L2Va_FLT", "L2Vb_FLT", "L2Vc_FLT"], "L4V": ["L4Va_FLT", "L4Vb_FLT", "L4Vc_FLT"]}
ORDEN_GRUPOS = ["BUS10", "BUS14", "L2V", "L4V"]
CORTO = ["Va", "Vb", "Vc"]
RUNS = ROOT / "results" / "runs"
ACOPLE = ROOT / "results" / "acople"
COLOR = {"real": "#4a4a48", "barajado": "#eda100", "cand": "#2a78d6", "acop": "#eb6834", "fft": "#1baf7a",
         "tg": "#8a5cc2"}
COLOR_FASE = ["#2a78d6", "#eb6834", "#1baf7a"]
ETIQ = {"real": "real", "barajado": "barajado", "cand": "candidata", "acop": "(a) DFT 147", "fft": "(b) DFT por fase",
        "tg": "TimeGAN"}
FUENTE_DISC = {"cand": "ff_candidata", "acop": "ff_acop", "fft": "ff_fft", "tg": "timegan"}
# Se fijan en configurar(grupo)
G = "BUS10"
GM = "bus10"
FASES = list(GRUPOS_FASES["BUS10"])
FAMILIAS = []
_rep = []


def configurar(grupo, con_timegan=False):
    global G, GM, FASES, FAMILIAS
    G, GM = grupo, grupo.lower()
    FASES = list(GRUPOS_FASES[grupo])
    ea.FASES = FASES          # ea.extraer_bus10 toma los canales de ea.FASES
    FAMILIAS = [("cand", "candidata por canal", "candidata_s%d"),
                ("acop", "acoplado (a) DFT 147", "acople_" + grupo + "_s%d"),
                ("fft", "acoplado (b) DFT por fase", "acoplefft_" + grupo + "_s%d")]
    if con_timegan:
        FAMILIAS.append(("tg", "TimeGAN", None))


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    _rep.append(s)


# ------------------------------------------------------------------ calculo
BASE_SEN = np.column_stack([np.ones(48), np.cos(2 * np.pi * 49.9 * ms._T), np.sin(2 * np.pi * 49.9 * ms._T)])
PINV_SEN = np.linalg.pinv(BASE_SEN)   # igual que diag_retos.ajuste_seno (ese script se ejecuta al importarse)


def amplitud(w):
    """w: (N, 48) fisico -> amplitud ajustada (N,)"""
    c = w.dot(PINV_SEN.T)
    return np.hypot(c[:, 1], c[:, 2])


def exceso(s_n):
    return np.maximum(np.maximum(-s_n, s_n - 1.0), 0.0)


def fuera_detalle(w, s_n, amax_real):
    """Por fase: dict con %, percentiles del exceso, cresta y amplitud."""
    out = []
    for j in range(3):
        x, xn = w[:, :, j], s_n[:, :, j]
        fu = (xn < 0) | (xn > 1)
        e = exceso(xn)[fu]
        cresta = np.abs(x) > 0.9 * np.abs(x).max(axis=1, keepdims=True)
        amp = amplitud(x)
        sobre = amp > amax_real[j]
        d = {"fuera_pct": 100.0 * fu.mean(), "n_fuera": int(fu.sum()),
             "exceso_p50": np.percentile(e, 50) if e.size else np.nan,
             "exceso_p90": np.percentile(e, 90) if e.size else np.nan,
             "exceso_p99": np.percentile(e, 99) if e.size else np.nan,
             "cresta_pct_de_fuera": 100.0 * cresta[fu].mean() if fu.any() else np.nan,
             "cresta_pct_de_todas": 100.0 * cresta.mean(),
             "fuera_por_encima_pct_de_fuera": 100.0 * (xn[fu] > 1).mean() if fu.any() else np.nan,
             "ventanas_amp_sobre_max_real_pct": 100.0 * sobre.mean(),
             "fuera_en_ventanas_amp_sobre_max_pct": 100.0 * fu[sobre].sum() / max(fu.sum(), 1) if fu.any() else np.nan,
             "fuera_pct_en_ventanas_amp_normal": 100.0 * fu[~sobre].mean() if (~sobre).any() else np.nan}
        out.append(d)
    return out


def error_desfase(w, ref):
    f0 = ms.fase_deg(w[:, :, 0])
    return {n: ms.envolver(ms.fase_deg(w[:, :, j]) - f0, ref[n]) - ref[n] for n, j in (("Vb-Va", 1), ("Vc-Va", 2))}


def corr(a, b):
    if np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def cargar():
    datos20, _ = gc.cargar_real(str(ROOT / "data" / "PMU_AlexyDonald2.csv"))
    datos = datos20[:, [gc.CANALES.index(c) for c in FASES]]
    mn, mx = datos.min(axis=0), datos.max(axis=0)
    idx48 = np.arange(48)[None, :] + np.arange(len(datos) - 47)[:, None]
    wr_f = datos[idx48]
    return datos, mn, mx, wr_f


def cargar_timegan(ruta, escala, mn, mx):
    """Ventanas del TimeGAN (N, 48, 20) -> (N, 48, 3) del grupo en unidades fisicas."""
    z = np.load(str(ruta))
    if z.ndim != 3 or z.shape[1:] != (48, 20):
        sys.exit("--timegan: se esperaba (N, 48, 20), recibido %s" % (z.shape,))
    z = z[:, :, [gc.CANALES.index(c) for c in FASES]].astype(np.float64)
    if escala == "01":
        z = z * (mx - mn + 1e-7) + mn     # inversa exacta de MinMaxScaler de data_loading.py del TimeGAN
    return z


def conjuntos(wr_f, a, mn, mx):
    rs = np.random.RandomState(0)
    bar = wr_f.copy()
    bar[:, :, 1] = bar[rs.permutation(len(bar)), :, 1]
    bar[:, :, 2] = bar[rs.permutation(len(bar)), :, 2]
    conj = [("real", wr_f), ("barajado", bar)]
    for fam, _, patron in FAMILIAS:
        if fam == "tg":
            conj.append(("tg", cargar_timegan(a.timegan, a.escala, mn, mx)))
            continue
        rutas = [(s, RUNS / (patron % s) / "pmu_sintetico.npz") for s in a.semillas]
        hay = [(s, r) for s, r in rutas if r.exists()]
        if fam == "fft" and len(hay) < len(a.semillas) and not a.b_parcial:
            p("(b): %d de %d semillas disponibles; se omite (usar --b-parcial para incluirlas)" % (len(hay), len(a.semillas)))
            continue
        if len(hay) < len(a.semillas):
            p("%s: semillas disponibles %s de %s" % (fam, [s for s, _ in hay], list(a.semillas)))
        for s, r in hay:
            conj.append(("%s_s%d" % (fam, s), ea.extraer_bus10(r)))
    return conj


def calcular(a, out):
    datos, mn, mx, wr_f = cargar()
    norm_real = gc.normalizar(datos, mn, mx)
    wr_n = gc.normalizar(wr_f, mn, mx)
    rug_r = F["rug"](wr_n)
    wr_dt = F["quitar_recta"](wr_n)
    f0 = ms.fase_deg(wr_f[:, :, 0])
    ref = {}
    for nombre, j in (("Vb-Va", 1), ("Vc-Va", 2)):
        dr = ms.fase_deg(wr_f[:, :, j]) - f0
        ref[nombre] = float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(dr))))))
    amax_real = [amplitud(wr_f[:, :, j]).max() for j in range(3)]
    p("Grupo %s %s" % (G, FASES))
    p("Referencia: media circular real Vb-Va %.2f, Vc-Va %.2f grados; amplitud ajustada maxima real (fisico) %s"
      % (ref["Vb-Va"], ref["Vc-Va"], ["%.4g" % v for v in amax_real]))
    from scipy.stats import wasserstein_distance, skew, kurtosis

    conj = conjuntos(wr_f, a, mn, mx)
    filas, fr = [], []

    def add(k, m, v):
        filas.append([k, m, float(v)])

    for tam in (401, 1000):
        blo = (np.arange(len(wr_n)) // tam) % 2
        rA, rB = wr_n[blo == 0], wr_n[blo == 1]
        for j, c in enumerate(CORTO):
            add("real_vs_real_%d" % tam, "w1_" + c, wasserstein_distance(rA[:, :, j].ravel(), rB[:, :, j].ravel()))
    for k, w in conj:
        p("  %-10s ventanas %d | no finitos %d" % (k, len(w), int(np.sum(~np.isfinite(w)))))
        s_n = gc.normalizar(w, mn, mx)
        add(k, "n_ventanas", len(w))
        for nombre, (m, sd, R) in ea.desfase_stats(w, ref).items():
            add(k, "desfase_%s_media" % nombre, m)
            add(k, "desfase_%s_std" % nombre, sd)
            add(k, "desfase_%s_R" % nombre, R)
        r = ms.pca_radios(norm_real, s_n)
        add(k, "pca_radio", r[1] / r[0])
        cm = np.corrcoef(w.reshape(-1, 3).T)
        add(k, "corr_Va_Vb", cm[0, 1])
        add(k, "corr_Va_Vc", cm[0, 2])
        add(k, "corr_Vb_Vc", cm[1, 2])
        rug_s = F["rug"](s_n)
        dsr = F["dist_logesp"](wr_dt, F["quitar_recta"](s_n))
        det = fuera_detalle(w, s_n, amax_real)
        for j, c in enumerate(CORTO):
            add(k, "rug_sr_" + c, rug_s[j] / rug_r[j])
            add(k, "dlogesp_sin_recta_" + c, dsr[j])
            for mm, v in det[j].items():
                add(k, "%s_%s" % (mm, c), v)
            x = s_n[:, :, j].ravel()
            add(k, "media_" + c, x.mean())
            add(k, "desv_" + c, x.std())
            add(k, "asim_" + c, skew(x))
            add(k, "curt_" + c, kurtosis(x))   # en exceso (Fisher)
            add(k, "w1_" + c, wasserstein_distance(x, wr_n[:, :, j].ravel()) if k != "real" else np.nan)
        fu_v = ((s_n < 0) | (s_n > 1)).any(axis=(1, 2))
        frac_v = ((s_n < 0) | (s_n > 1)).mean(axis=(1, 2))
        err = error_desfase(w, ref)
        for nombre in ("Vb-Va", "Vc-Va"):
            e = np.abs(err[nombre])
            add(k, "corr_err_%s_vs_fuera" % nombre, corr(e, fu_v.astype(float)))
            add(k, "corr_err_%s_vs_fracfuera" % nombre, corr(e, frac_v))
            add(k, "err_%s_medio_ventanas_fuera" % nombre, e[fu_v].mean() if fu_v.any() else np.nan)
            add(k, "err_%s_medio_ventanas_dentro" % nombre, e[~fu_v].mean() if (~fu_v).any() else np.nan)
        add(k, "ventanas_con_fuera_pct", 100.0 * fu_v.mean())
        for j, c in enumerate(CORTO):
            fr.append([k, c] + ["%.6g" % det[j][m] for m in sorted(det[j])])
    with open(str(out / ("metricas_%s.csv" % GM)), "w", newline="") as f:
        w_ = csv.writer(f)
        w_.writerow(["conjunto", "metrica", "valor"])
        w_.writerows(filas)
    with open(str(out / ("fuera_rango_%s.csv" % GM)), "w", newline="") as f:
        w_ = csv.writer(f)
        w_.writerow(["conjunto", "fase"] + sorted(det[0]))
        w_.writerows(fr)
    return conj, (datos, mn, mx, wr_f, ref)


def leer_metricas(out, gm=None):
    val = {}
    with open(str(out / ("metricas_%s.csv" % (gm or GM)))) as f:
        for r in csv.DictReader(f):
            val[(r["conjunto"], r["metrica"])] = float(r["valor"])
    return val


def fam_vals(val, fam, m):
    v = [val[(k, mm)] for (k, mm) in val if mm == m and (k == fam or k.startswith(fam + "_s"))]
    return np.array([x for x in v if np.isfinite(x)])


def resumen_fam(val, fam, m):
    v = fam_vals(val, fam, m)
    if v.size == 0:
        return "-", np.nan, np.nan
    if v.size == 1:
        return fmt(v[0]) + " (n=1)", v[0], np.nan
    suf = "" if v.size == 3 else " (n=%d)" % v.size
    return "%s ± %s%s" % (fmt(v.mean()), fmt(v.std(ddof=1)), suf), v.mean(), v.std(ddof=1)


def fmt(v):
    if v is None or not np.isfinite(v):
        return "-"
    a = abs(v)
    if a == 0:
        return "0"
    if a >= 100:
        return "%.1f" % v
    if a >= 1:
        return "%.2f" % v
    if a >= 0.01:
        return "%.3f" % v
    return "%.2e" % v


# ------------------------------------------------------------------ tabla
GRUPOS = [
    ("Fuera de rango", [("fuera_pct_%s", "% fuera de [0,1] — %s"), ("exceso_p99_%s", "p99 del exceso (fracción del rango) — %s")]),
    ("Ruido", [("rug_sr_%s", "rugosidad s/r — %s"), ("dlogesp_sin_recta_%s", "dist. log-espectral sin recta (déc.) — %s")]),
    ("Similitud", [("w1_%s", "Wasserstein-1 (escala minmax) — %s"), ("asim_%s", "asimetría — %s"),
                   ("curt_%s", "curtosis en exceso — %s"), ("media_%s", "media — %s"), ("desv_%s", "desviación — %s")]),
]
RELACION = [("desfase_Vb-Va_media", "Vb−Va media (°)"), ("desfase_Vb-Va_std", "Vb−Va desv. (°)"),
            ("desfase_Vb-Va_R", "Vb−Va R"), ("desfase_Vc-Va_media", "Vc−Va media (°)"),
            ("desfase_Vc-Va_std", "Vc−Va desv. (°)"), ("desfase_Vc-Va_R", "Vc−Va R"),
            ("corr_Va_Vb", "corr. Va–Vb (desfase cero)"), ("corr_Va_Vc", "corr. Va–Vc"), ("corr_Vb_Vc", "corr. Vb–Vc")]


def leer_disc(ruta):
    d, its = {}, set()
    if ruta and Path(ruta).exists():
        with open(ruta) as f:
            for r in csv.DictReader(f):
                d.setdefault((r["fuente"], r["recorte"]), []).append((int(r["semilla"]), float(r["score"]),
                                                                        int(r["n_ent"])))
                its.add(r["iteraciones"])
    return d, ",".join(sorted(its))


def rutas_disc(grupo, out):
    """CSV de la discriminativa por defecto: los de out (disc_<g>.csv, disc_<g>_h10.csv) si existen; si no, para BUS10
    los de results/acople/ (semana 13)."""
    gm = grupo.lower()
    propios = (str(Path(out) / ("disc_%s.csv" % gm)), str(Path(out) / ("disc_%s_h10.csv" % gm)))
    if grupo == "BUS10" and not Path(propios[0]).exists():
        return str(ACOPLE / "disc_bus10.csv"), str(ACOPLE / "disc_bus10_h10.csv")
    return propios


NOTA_DISC_BUS10 = (
    "- Discriminativa: partición por bloques de tiempo de experimentos/metricas_tf (semana 11), semilla 0, "
    "score = |acc − 0.5| (0 = indistinguible, 0.5 = separación perfecta). Real = piso (real vs real con moneda por "
    "ventana). Regla del TimeGAN: hidden = int(dim/2) = 1 con 3 canales (con 2000 iteraciones el barajado da 0.116 "
    "frente a un piso de 0.015: discrimina, pero poco; la impresión de que no detectaba el barajado venía de una prueba "
    "de humo de 50 iteraciones). hidden=10 es lo que da la regla con 20 canales; sus iteraciones se eligieron con real "
    "y barajado (criterio fijado antes: barajado ≥ 0.10 y ≥ 3 × piso; con 2000 it.: 0.397 vs 0.0068; con 5000: "
    "0.450 vs 0.0072; con 10000: 0.463 vs 0.0019; se usó la menor que cumple, 2000; calibrado solo con la semilla 0). "
    "Media ± desv. entre semillas 0-2 (ddof=1); la semilla del discriminador es la del modelo.")


def nota_disc(disc_csv, disc_h10):
    if G == "BUS10":
        return NOTA_DISC_BUS10
    def s0(ruta, fuente):
        d, _ = leer_disc(ruta)
        v = [x[1] for x in d.get((fuente, "no"), []) if x[0] == 0]
        return fmt(v[0]) if v else "-"
    return ("- Discriminativa: misma partición por bloques de tiempo y mismo procedimiento que en BUS10 "
            "(metricas_tf/disc_grupo.py), score = |acc − 0.5| (0 = indistinguible, 0.5 = separación perfecta). "
            "Real = piso (real vs real con moneda por ventana). Regla del TimeGAN: hidden = int(dim/2) = 1 con 3 "
            "canales; semilla 0: barajado %s frente a un piso de %s. hidden=10 con 2000 iteraciones: semilla 0, "
            "barajado %s frente a un piso de %s. Las 2000 iteraciones de hidden=10 se calibraron solo con BUS10 "
            "(semilla 0) y no se recalibraron para este grupo. Media ± desv. entre semillas 0-2 (ddof=1); la semilla "
            "del discriminador es la del modelo." % (s0(disc_csv, "barajado"), s0(disc_csv, "real"),
                                                       s0(disc_h10, "barajado"), s0(disc_h10, "real")))


def tabla(out, disc_csv, disc_h10="", h10_valida=None):
    val = leer_metricas(out)
    fams = [(fam, nom) for fam, nom, _ in FAMILIAS if fam_vals(val, fam, "n_ventanas").size]
    cols = ["real", "barajado"] + [nom for _, nom in fams]
    filas = []   # (grupo, metrica, [celdas])

    def fila(grupo, nombre, m, real_key="real"):
        celdas = [fmt(val.get((real_key, m), np.nan)), fmt(val.get(("barajado", m), np.nan))]
        celdas += [resumen_fam(val, fam, m)[0] for fam, _ in fams]
        filas.append((grupo, nombre, celdas))

    for grupo, mets in GRUPOS:
        for patron, nombre in mets:
            for c in CORTO:
                m = patron % c
                fila(grupo, nombre.replace("%s", c), m, "real_vs_real_401" if m.startswith("w1_") else "real")
        if grupo == "Similitud":
            fila(grupo, "radio PCA 3 canales (sint./real)", "pca_radio")
    for m, nombre in RELACION:
        fila("Relación entre fases", nombre, m)
    for ruta, etiqueta in ((disc_csv, "regla TimeGAN, hidden=1"), (disc_h10, "hidden=10")):
        d, its = leer_disc(ruta)
        if not d:
            continue
        aviso = ""
        if etiqueta == "hidden=10" and h10_valida is False:
            aviso = " — NO INTERPRETAR (el barajado no supera claramente el piso)"
        def celda(clave, sufijo=""):
            if clave not in d:
                return "-"
            v = np.array([x[1] for x in sorted(d[clave])])
            marca = " †" if any(x[2] < 14625 for x in d[clave] if clave[0].startswith("ff_")) else ""
            if v.size == 1:
                return "%s (s%d)%s%s" % (fmt(v[0]), sorted(d[clave])[0][0], sufijo, marca)
            return "%s ± %s (n=%d)%s%s" % (fmt(v.mean()), fmt(v.std(ddof=1)), v.size, sufijo, marca)

        for rec, txt in (("no", "sin recorte"), ("si", "con recorte a [0,1]")):
            celdas = [celda(("real", "no"), " piso"), celda(("barajado", "no"))]
            celdas += [celda((FUENTE_DISC[f], rec)) for f, _ in fams]
            filas.append(("Temporal", "discriminativa \\|acc−0.5\\|, 3 canales, %s, %s it., %s%s" % (
                etiqueta, its, txt, aviso), celdas))
    with open(str(out / ("tabla_%s.csv" % GM)), "w", newline="") as f:
        w_ = csv.writer(f)
        w_.writerow(["grupo", "metrica"] + cols)
        for g, n, cs in filas:
            w_.writerow([g, n] + cs)
    nv = {k: int(v) for (k, m), v in val.items() if m == "n_ventanas"}
    con_tg = any(f == "tg" for f, _ in fams)
    L = ["# %s (Va, Vb, Vc): real, barajado, candidata por canal y acoplados%s" % (G, " y TimeGAN" if con_tg else ""), "",
         "Todo [medido]. Modelos: media ± desv. entre semillas 0, 1, 2 (ddof=1); real y barajado: un valor. "
         "Escala minmax = min/max real de cada canal.", ""]
    if G != "BUS10":
        L[-1:-1] = ["Fases: %s." % ", ".join(FASES)]
    g_ant = None
    for g, n, cs in filas:
        if g != g_ant:
            L += ["", "## " + g, "", "| métrica | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
            g_ant = g
        L.append("| %s | %s |" % (n, " | ".join(cs)))
    L += ["", "Notas:",
          "- Ventanas por conjunto: %s. cand_s1 y cand_s2 tienen 3991 ventanas; los sintéticos restantes, 19953; real y barajado, 19954 (todas las de "
          "48 con paso 1, como evaluar_acople.py)." % (
              ", ".join("%s %d" % (k, v) for k, v in sorted(nv.items()))),
          "- El real está en [0,1] por construcción (la escala usa su propio min/max): su % fuera es 0 y no tiene exceso.",
          "- W1 en la columna real = real contra real: ventanas que empiezan en bloques de 401 muestras (~1 ciclo) pares vs "
          "impares. Con bloques de 1000: %s (más alto porque la falla y la sobretensión quedan repartidas de forma desigual "
          "entre las dos mitades). " % ", ".join("%s %s" % (c, fmt(val[("real_vs_real_1000", "w1_" + c)])) for c in CORTO) +
          "El barajado conserva la marginal de cada fase (permuta ventanas): sus momentos y W1 son los del real por construcción.",
          "- Rugosidad s/r y distancia log-espectral: el real es la referencia (1 y 0). Curtosis en exceso de un seno puro: −1.5.",
          "- Desfases: fase del fundamental (49.9 Hz) por mínimos cuadrados en cada ventana de 48, envuelta alrededor de la "
          "media circular real; R = 1 fase fija, 0 uniforme.",
          nota_disc(disc_csv, disc_h10),
          "- † candidata s1 y s2 tienen 3991 ventanas y no tienen pesos para remuestrear: en la discriminativa sus ventanas se "
          "reparten en entrenamiento/prueba disjuntos con la misma proporción que el real (≈2996/995) y cada lado real se "
          "submuestrea al mismo tamaño (clases balanceadas); s0 y los demás modelos usan 14625/4858."]
    if con_tg:
        L.append("- TimeGAN: un solo modelo (n=1), ventanas leídas de --timegan (%s, escala %s); su salida pasa por una "
                 "sigmoide, así que no puede salir de [0,1]: su %% fuera de rango no es comparable con el de FF."
                 % (TIMEGAN_INFO.get("ruta", "?"), TIMEGAN_INFO.get("escala", "?")))
    (out / ("tabla_%s.md" % GM)).write_text("\n".join(L) + "\n")
    print("Tabla:", out / ("tabla_%s.md" % GM))


TIMEGAN_INFO = {}


# ------------------------------------------------------------------ figuras
def figuras(conj, ctx, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    gc.estilo()
    datos, mn, mx, wr_f, ref = ctx
    figs = out / ("figs_%s" % GM)
    figs.mkdir(exist_ok=True)
    d = dict(conj)
    clave0 = lambda f: "tg" if f == "tg" else f + "_s%d" % min(SEMILLAS)
    suf0 = lambda f: "" if f in ("real", "tg") else " s%d" % min(SEMILLAS)
    sel = [("real", "real")] + [(clave0(f), f) for f, _, _ in FAMILIAS if clave0(f) in d]
    t_ms = np.arange(48) * 0.05
    rs = np.random.RandomState(13)
    fig, ax = plt.subplots(len(sel), 4, figsize=(12, 2.3 * len(sel)), sharex=True, sharey=True)
    for i, (k, fam) in enumerate(sel):
        w = gc.normalizar(d[k], mn, mx)
        for jj, n in enumerate(rs.choice(len(w), 4, replace=False)):
            a = ax[i, jj]
            a.axhspan(-1, 0, color="#d8d7d2", alpha=0.5, lw=0)
            a.axhspan(1, 2, color="#d8d7d2", alpha=0.5, lw=0)
            for j in range(3):
                a.plot(t_ms, w[n, :, j], color=COLOR_FASE[j], lw=1.6, label=FASES[j])
            a.set_ylim(-0.25, 1.25)
            if jj == 0:
                a.set_ylabel(ETIQ[fam] + suf0(fam) + "\nescala minmax")
            if i == len(sel) - 1:
                a.set_xlabel("tiempo en la ventana (ms)")
            a.set_title("ventana %d" % n, fontsize=9)
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=3, frameon=False)
    fig.suptitle("F1 (%s). Cuatro ventanas al azar por conjunto (gris: fuera de [0,1])" % G, y=0.995)
    fig.savefig(str(figs / "F1_ventanas.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    bins = {n: np.linspace(ref[n] - 180, ref[n] + 180, 145) for n in ref}
    for a, n in zip(ax, ("Vb-Va", "Vc-Va")):
        for k, fam in sel:
            e = error_desfase(d[k], ref)[n] + ref[n]
            a.hist(e, bins=bins[n], density=True, histtype="step", lw=2 if fam == "real" else 1.6,
                   color=COLOR[fam], label=ETIQ[fam] + suf0(fam))
        a.axvline(ref[n], color="#8a8985", lw=0.8, ls=":")
        a.set_yscale("log")
        a.set_xlabel("grados (±180° alrededor de la media real)")
        a.set_title("F2 (%s). Desfase %s (media real %.1f°)" % (G, n.replace("-", "−"), ref[n]))
    ax[0].set_ylabel("densidad (escala log)")
    ax[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(str(figs / "F2_desfases.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    norm_real = gc.normalizar(datos, mn, mx)
    rs = np.random.RandomState(0)
    real_w = gc.muestrear_ventanas(norm_real, 3000, rs)
    mu, comps, _ = gc.pca_ajustar(real_w.reshape(len(real_w), -1))
    pr = gc.proyectar(real_w.reshape(len(real_w), -1), mu, comps)
    mods = sel[1:]
    fig, ax = plt.subplots(1, len(mods), figsize=(4.6 * len(mods), 4.4), sharex=True, sharey=True)
    ax = np.atleast_1d(ax)
    for a, (k, fam) in zip(ax, mods):
        s = gc.submuestra(gc.normalizar(d[k], mn, mx), 3000, rs)
        ps = gc.proyectar(s.reshape(len(s), -1), mu, comps)
        a.scatter(ps[:, 0], ps[:, 1], s=4, color=COLOR[fam], alpha=0.35, lw=0, label=ETIQ[fam] + suf0(fam))
        a.scatter(pr[:, 0], pr[:, 1], s=4, color=COLOR["real"], alpha=0.5, lw=0, label="real")
        a.set_title(ETIQ[fam] + suf0(fam) + " vs real")
        a.set_xlabel("CP1 (ajustada al real)")
        a.legend(frameon=False, fontsize=9, markerscale=3, loc="upper right")
    ax[0].set_ylabel("CP2")
    fig.suptitle("F3 (%s). PCA de las ventanas de 3 canales (48 × 3), 3000 ventanas por conjunto" % G, y=1.02)
    fig.tight_layout()
    fig.savefig(str(figs / "F3_pca.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    val = leer_metricas(out)
    fams = [f for f, _, _ in FAMILIAS if fam_vals(val, f, "n_ventanas").size]
    paneles = [("rugosidad s/r (real = 1)", ["rug_sr_" + c for c in CORTO], CORTO, False),
               ("% fuera de [0,1] (real = 0)", ["fuera_pct_" + c for c in CORTO], CORTO, False),
               ("desv. del desfase (°)", ["desfase_Vb-Va_std", "desfase_Vc-Va_std"], ["Vb−Va", "Vc−Va"], True)]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    for a, (tit, mets, xl, con_ref) in zip(ax, paneles):
        series = (["real", "barajado"] if con_ref else []) + fams
        wb = 0.8 / len(series)
        for i, f in enumerate(series):
            if f in ("real", "barajado"):
                y, e = [val[(f, m)] for m in mets], None
            else:
                y = [resumen_fam(val, f, m)[1] for m in mets]
                e = [resumen_fam(val, f, m)[2] for m in mets]
            xs = np.arange(len(mets)) + (i - (len(series) - 1) / 2.0) * wb
            a.bar(xs, y, wb * 0.92, yerr=e, color=COLOR[f], capsize=3, label=ETIQ[f], error_kw={"lw": 1})
            for ii, (xx, yy) in enumerate(zip(xs, y)):
                tope = yy + (e[ii] if e is not None and np.isfinite(e[ii]) else 0)
                a.annotate(fmt(yy), (xx, tope), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                           fontsize=7, color="#3d3d3a")
        a.margins(y=0.12)
        a.set_xticks(np.arange(len(mets)))
        a.set_xticklabels(xl)
        a.set_title(tit)
        a.legend(frameon=False, fontsize=8, loc="best" if con_ref else "upper left")
    fig.suptitle("F4 (%s). Media ± desv. entre semillas (ddof=1); real, barajado y TimeGAN: un valor" % G, y=1.02)
    fig.tight_layout()
    fig.savefig(str(figs / "F4_barras.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Figuras en", figs)


def informe(out):
    val = leer_metricas(out)
    ks = sorted(set(k for k, _ in val if not k.startswith("real_vs_real")), key=lambda k: (k != "real", k != "barajado", k))
    mets = ["fuera_pct_%s", "exceso_p50_%s", "exceso_p90_%s", "exceso_p99_%s", "fuera_por_encima_pct_de_fuera_%s",
            "cresta_pct_de_fuera_%s", "cresta_pct_de_todas_%s", "ventanas_amp_sobre_max_real_pct_%s",
            "fuera_en_ventanas_amp_sobre_max_pct_%s", "fuera_pct_en_ventanas_amp_normal_%s"]
    p("\n== Fuera de rango por fase [medido] ==")
    p("%-44s" % "metrica" + "".join("%11s" % k for k in ks))
    for patron in mets:
        for c in CORTO:
            m = patron % c
            p("%-44s" % m + "".join("%11s" % fmt(val.get((k, m), np.nan)) for k in ks))
    p("\nAcople vs fuera de rango (por ventana; fuera = alguna muestra fuera en cualquier fase):")
    for m in ("ventanas_con_fuera_pct", "corr_err_Vb-Va_vs_fuera", "corr_err_Vb-Va_vs_fracfuera",
              "err_Vb-Va_medio_ventanas_fuera", "err_Vb-Va_medio_ventanas_dentro", "corr_err_Vc-Va_vs_fuera",
              "err_Vc-Va_medio_ventanas_fuera", "err_Vc-Va_medio_ventanas_dentro"):
        p("%-44s" % m + "".join("%11s" % fmt(val.get((k, m), np.nan)) for k in ks))
    p("\n== Similitud estadistica por fase (escala minmax) [medido] ==")
    for patron in ("media_%s", "desv_%s", "asim_%s", "curt_%s", "w1_%s"):
        for c in CORTO:
            m = patron % c
            p("%-44s" % m + "".join("%11s" % fmt(val.get((k, m), np.nan)) for k in ks)
              + ("   real_vs_real 401: %s, 1000: %s" % (fmt(val[("real_vs_real_401", m)]), fmt(val[("real_vs_real_1000", m)]))
                 if patron == "w1_%s" else ""))
    (out / ("analisis_%s.txt" % GM)).write_text("\n".join(_rep) + "\n")


# ------------------------------------------------------------------ resumen de los 4 grupos
RESUMEN = [
    ("Fuera de rango", [("fuera_pct_%s", "% fuera de [0,1]", True), ("exceso_p99_%s", "p99 del exceso", True)]),
    ("Ruido", [("rug_sr_%s", "rugosidad s/r", True), ("dlogesp_sin_recta_%s", "dist. log-espectral sin recta (déc.)", True)]),
    ("Similitud", [("w1_%s", "Wasserstein-1 (minmax)", True), ("curt_%s", "curtosis en exceso", True),
                   ("pca_radio", "radio PCA 3 canales (sint./real)", False)]),
    ("Relación entre fases", [("desfase_Vb-Va_std", "Vb−Va desv. (°)", False), ("desfase_Vc-Va_std", "Vc−Va desv. (°)", False),
                              ("desfase_Vb-Va_R", "Vb−Va R", False), ("desfase_Vc-Va_R", "Vc−Va R", False),
                              ("corr_Va_Vb", "corr. Va–Vb", False), ("corr_Va_Vc", "corr. Va–Vc", False),
                              ("corr_Vb_Vc", "corr. Vb–Vc", False)]),
]


def resumen(base, salida):
    """Tabla de los 4 grupos: filas = grupo, columnas = conjuntos; una seccion por metrica."""
    cols = [("real", "real"), ("barajado", "barajado"), ("cand", "candidata por canal"), ("acop", "acoplado (a) DFT 147"),
            ("fft", "acoplado (b) DFT por fase"), ("tg", "TimeGAN")]
    vals = {}
    for g in ORDEN_GRUPOS:
        ruta = base / g / ("metricas_%s.csv" % g.lower())
        if ruta.exists():
            vals[g] = leer_metricas(base / g, g.lower())
    if not vals:
        sys.exit("no hay metricas_<g>.csv en " + str(base))
    hay_tg = any(("tg", "n_ventanas") in v for v in vals.values())
    cols = [c for c in cols if c[0] != "tg" or hay_tg]

    def por_semilla(val, fam, patron, por_fase, real_key=None):
        """-> lista de valores (uno por semilla/conjunto) promediando las fases si corresponde."""
        if fam in ("real", "barajado"):
            ks = [real_key or fam]
        else:
            ks = sorted(set(k for (k, m) in val if k == fam or k.startswith(fam + "_s")))
        out = []
        for k in ks:
            if por_fase:
                v = [val.get((k, patron % c), np.nan) for c in CORTO]
                out.append(np.mean(v) if all(np.isfinite(v)) else np.nan)
            else:
                out.append(val.get((k, patron), np.nan))
        return [x for x in out if np.isfinite(x)]

    def celda(v, fam):
        if not v:
            return "-"
        if fam in ("real", "barajado") or len(v) == 1:
            return fmt(v[0]) + ("" if fam in ("real", "barajado", "tg") else " (n=1)")
        v = np.array(v)
        return "%s ± %s%s" % (fmt(v.mean()), fmt(v.std(ddof=1)), "" if v.size == 3 else " (n=%d)" % v.size)

    filas_csv = []
    L = ["# Grupos de tensión: real, barajado, candidata, (a) y (b)%s" % (" y TimeGAN" if hay_tg else ""), "",
         "Todo [medido], calculado por analisis_grupo.py. Métricas por fase: primero se promedian las tres fases dentro "
         "de cada semilla y luego media ± desv. entre semillas 0-2 (ddof=1); real y barajado: un valor. Detalle por fase "
         "en results/acople/grupos/<grupo>/tabla_<grupo>.md.", ""]
    for sec, mets in RESUMEN:
        for patron, nombre, por_fase in mets:
            L += ["", "## %s — %s%s" % (sec, nombre, " (media de las 3 fases)" if por_fase else ""), "",
                  "| grupo | " + " | ".join(n for _, n in cols) + " |", "|---|" + "---|" * len(cols)]
            for g in ORDEN_GRUPOS:
                if g not in vals:
                    continue
                rk = "real_vs_real_401" if patron.startswith("w1_") else None
                cs = [celda(por_semilla(vals[g], f, patron, por_fase, rk if f == "real" else None), f) for f, _ in cols]
                L.append("| %s | %s |" % (g, " | ".join(cs)))
                filas_csv.append([sec, nombre, g] + cs)
    # discriminativa
    for etiqueta, idx in (("hidden=1 (regla TimeGAN)", 0), ("hidden=10", 1)):
        for rec, txt in (("no", "sin recorte"), ("si", "con recorte a [0,1]")):
            L += ["", "## Temporal — discriminativa \\|acc−0.5\\|, 3 canales, %s, %s" % (etiqueta, txt), "",
                  "| grupo | " + " | ".join(n for _, n in cols) + " |", "|---|" + "---|" * len(cols)]
            for g in ORDEN_GRUPOS:
                if g not in vals:
                    continue
                d, _ = leer_disc(rutas_disc(g, base / g)[idx])
                cs = []
                for f, _ in cols:
                    fuente = {"real": "real", "barajado": "barajado"}.get(f, FUENTE_DISC.get(f))
                    r = "no" if f in ("real", "barajado") else rec
                    v = [x[1] for x in sorted(d.get((fuente, r), []))]
                    # en la discriminativa real y barajado tambien tienen una fila por semilla
                    cs.append(celda(v, "modelo") if v else "-")
                L.append("| %s | %s |" % (g, " | ".join(cs)))
                filas_csv.append(["Temporal", "discriminativa %s %s" % (etiqueta, txt), g] + cs)
    L += ["", "Notas:",
          "- Real: real contra sí mismo (rugosidad 1, distancia 0, % fuera 0); W1 del real = real contra real (bloques de 401 "
          "pares vs impares). Discriminativa del real = piso (real vs real).",
          "- (b) es la evaluación principal (decisión del profesor). Candidata: un flujo por canal (5e-5 constante, 8000 ép.).",
          "- La candidata s1 y s2 tiene 3991 ventanas; el resto de los sintéticos, 19953."]
    (salida.with_suffix(".md")).write_text("\n".join(L) + "\n")
    with open(str(salida.with_suffix(".csv")), "w", newline="") as f:
        w_ = csv.writer(f)
        w_.writerow(["seccion", "metrica", "grupo"] + [n for _, n in cols])
        w_.writerows(filas_csv)
    print("Resumen:", salida.with_suffix(".md"))


SEMILLAS = (0, 1, 2)


def main():
    global SEMILLAS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grupo", choices=ORDEN_GRUPOS)
    ap.add_argument("--salida", default="")
    ap.add_argument("--b-parcial", dest="b_parcial", action="store_true")
    ap.add_argument("--solo-tabla", dest="solo_tabla", action="store_true")
    ap.add_argument("--sobrescribir", action="store_true")
    ap.add_argument("--disc", default=None, help="CSV de la discriminativa hidden=1 (por defecto segun el grupo)")
    ap.add_argument("--disc-h10", dest="disc_h10", default=None, help="CSV de la discriminativa con hidden=10")
    ap.add_argument("--h10-no-valida", dest="h10_no_valida", action="store_true",
                    help="marca la fila hidden=10 como no interpretable")
    ap.add_argument("--timegan", default="", help="ventanas del TimeGAN .npy (N, 48, 20) en el orden de CANALES")
    ap.add_argument("--escala", default="01", choices=["01", "fisica"],
                    help="01 = escala [0,1] del TimeGAN con el min/max original (por defecto); fisica = unidades fisicas")
    ap.add_argument("--semillas", default="0,1,2")
    ap.add_argument("--resumen", action="store_true", help="tabla de los 4 grupos (results/acople/tabla_tensiones)")
    ap.add_argument("--base", default=str(ACOPLE / "grupos"), help="carpeta con <grupo>/metricas_<g>.csv (--resumen)")
    a = ap.parse_args()
    if a.resumen:
        resumen(Path(a.base), Path(a.salida) if a.salida else ACOPLE / "tabla_tensiones")
        return
    if not a.grupo:
        sys.exit("falta --grupo (o --resumen)")
    a.semillas = tuple(int(s) for s in a.semillas.split(","))
    SEMILLAS = a.semillas
    configurar(a.grupo, bool(a.timegan))
    if a.timegan:
        TIMEGAN_INFO.update(ruta=a.timegan, escala=a.escala)
    out = Path(a.salida) if a.salida else ACOPLE / "grupos" / a.grupo
    out.mkdir(parents=True, exist_ok=True)
    d1, d10 = rutas_disc(a.grupo, out)
    disc = a.disc if a.disc is not None else d1
    disc_h10 = a.disc_h10 if a.disc_h10 is not None else d10
    if not a.solo_tabla:
        if (out / ("metricas_%s.csv" % GM)).exists() and not a.sobrescribir:
            sys.exit("ya existe %s (usar --sobrescribir o --solo-tabla)" % (out / ("metricas_%s.csv" % GM)))
        conj, ctx = calcular(a, out)
        informe(out)
        figuras(conj, ctx, out)
    tabla(out, disc, disc_h10, False if a.h10_no_valida else None)


if __name__ == "__main__":
    main()
