#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
calculos.py -- Calculos nuevos para el informe final (solo lectura de resultados existentes; no entrena nada).

Escribe en results/informe/datos/ (aborta si ya existe un CSV salvo --sobrescribir):
  ruido_absoluto.csv  rugosidad ABSOLUTA (media de |2.a diferencia|, escala minmax) y potencia absoluta de la
                      banda alta (k = 13..24, 5.4-10 kHz) de la ventana SIN su recta, real y modelos, por grupo, fase y
                      semilla. Sale de results/acople/ruido/{rugosidad_posicion,cociente_espectral}.csv (ruido_acople.py).
                      Potencia: suma de la media de |rfft|^2 (sin normalizar) en esos bins; tambien el RMS equivalente
                      de la banda (Parseval, fraccion del rango minmax).
  secuencias.csv      |V0|/|V1| y |V2|/|V1| por ventana de 48 con la senoide de 49.9 Hz (fisico), media, desv.
                      y W1 contra el real; real con todas las ventanas y en zona sana.
  falla.csv           fraccion de ventanas con amplitud ajustada de Va < 31 % del pico sano (mediana de la
                      amplitud ajustada de Va en la zona sana del real).
  timegan_base.csv    radio PCA (filas = instantes, 3 canales) y fraccion de varianza, base de timegan_parcial.py.
  amplitud_va_bus10.npz, desfases_bus10.npz: arreglos para las figuras.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun as C  # noqa: E402


def escribir(ruta, cab, filas):
    with open(str(ruta), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cab)
        w.writerows(filas)
    print("escrito", ruta, len(filas), "filas")


# ------------------------------------------------------------------ ruido absoluto
def ruido_absoluto():
    import pandas as pd
    rp = pd.read_csv(str(C.ACOPLE / "ruido" / "rugosidad_posicion.csv"))
    ce = pd.read_csv(str(C.ACOPLE / "ruido" / "cociente_espectral.csv"))
    rp = rp[rp.tipo == "d2"]
    ce = ce[(ce.variante == "sin_recta") & (ce.k >= 13) & (ce.k <= 24)]
    filas = []
    for (g, m, s, fase), d in rp.groupby(["grupo", "modelo", "semilla", "fase"]):
        e = ce[(ce.grupo == g) & (ce.modelo == m) & (ce.semilla == s) & (ce.fase == fase)].sort_values("k")
        assert len(e) == 12 and len(d) == 46, (g, m, s, fase)
        peso = np.where(e.k.values == 24, 1.0, 2.0)
        p_r, p_s = e.p_real.sum(), e.p_sint.sum()
        rms_r = np.sqrt((peso * e.p_real.values).sum()) / 48.0
        rms_s = np.sqrt((peso * e.p_sint.values).sum()) / 48.0
        rug_r, rug_s = d.real.mean(), d.sint.mean()
        filas.append([g, m, s, fase, "%.6g" % rug_r, "%.6g" % rug_s, "%.6g" % (rug_s / rug_r),
                      "%.6g" % p_r, "%.6g" % p_s, "%.6g" % (p_s / p_r), "%.6g" % rms_r, "%.6g" % rms_s])
    escribir(C.DATOS_INF / "ruido_absoluto.csv",
             ["grupo", "modelo", "semilla", "fase", "rug_abs_real", "rug_abs_sint", "rug_sr", "p_alta_real",
              "p_alta_sint", "p_alta_sr", "rms_alta_real", "rms_alta_sint"], filas)


# ------------------------------------------------------------------ componentes simetricas y ventanas tipo falla
def secuencias_y_falla():
    from scipy.stats import wasserstein_distance as w1
    fs, ff = [], []
    amp_guardar = {}
    for g in C.GRUPOS:
        wr = C.ventanas_reales(C.FASES[g])
        sana = C.mascara_sana(len(wr), g)
        r0, r2 = C.secuencias(wr)
        amp_r = np.abs(C.fasor(wr[:, :, 0]))
        pico = float(np.median(amp_r[sana]))
        umbral = 0.31 * pico
        fs.append([g, "real", -1, len(wr), "%.6g" % r0.mean(), "%.6g" % r0.std(), "%.6g" % np.median(r0),
                   "%.6g" % r2.mean(), "%.6g" % r2.std(), "%.6g" % np.median(r2), "", ""])
        fs.append([g, "real_sana", -1, int(sana.sum()), "%.6g" % r0[sana].mean(), "%.6g" % r0[sana].std(),
                   "%.6g" % np.median(r0[sana]), "%.6g" % r2[sana].mean(), "%.6g" % r2[sana].std(),
                   "%.6g" % np.median(r2[sana]), "%.6g" % w1(r0[sana], r0), "%.6g" % w1(r2[sana], r2)])
        ff.append([g, "real", -1, len(wr), "%.6g" % pico, "%.6g" % (100 * (amp_r < umbral).mean()),
                   "%.6g" % np.median(amp_r / pico), "%.6g" % (100 * (amp_r > 1.2 * pico).mean())])
        if g == "BUS10":
            amp_guardar["real"] = amp_r / pico
        for m in C.MODELOS:
            for s in C.SEMILLAS:
                ws = C.ventanas_modelo(m, g, s)
                s0, s2 = C.secuencias(ws)
                fs.append([g, m, s, len(ws), "%.6g" % s0.mean(), "%.6g" % s0.std(), "%.6g" % np.median(s0),
                           "%.6g" % s2.mean(), "%.6g" % s2.std(), "%.6g" % np.median(s2),
                           "%.6g" % w1(s0, r0), "%.6g" % w1(s2, r2)])
                amp = np.abs(C.fasor(ws[:, :, 0]))
                ff.append([g, m, s, len(ws), "%.6g" % pico, "%.6g" % (100 * (amp < umbral).mean()),
                           "%.6g" % np.median(amp / pico), "%.6g" % (100 * (amp > 1.2 * pico).mean())])
                if g == "BUS10":
                    amp_guardar["%s_s%d" % (m, s)] = amp / pico
                print(g, m, s, "ok")
    escribir(C.DATOS_INF / "secuencias.csv",
             ["grupo", "conjunto", "semilla", "n_ventanas", "v0v1_media", "v0v1_desv", "v0v1_mediana", "v2v1_media",
              "v2v1_desv", "v2v1_mediana", "w1_v0v1_vs_real", "w1_v2v1_vs_real"], fs)
    escribir(C.DATOS_INF / "falla.csv",
             ["grupo", "conjunto", "semilla", "n_ventanas", "pico_sano_fisico", "pct_amp_menor_31pct",
              "mediana_amp_sobre_pico", "pct_amp_mayor_120pct"], ff)
    np.savez_compressed(str(C.DATOS_INF / "amplitud_va_bus10.npz"), **amp_guardar)


# ------------------------------------------------------------------ desfases BUS10 (figura d)
def desfases_bus10():
    sys.path.insert(0, str(C.ROOT / "experimentos"))
    import metricas_semillas as ms
    wr = C.ventanas_reales(C.FASES["BUS10"])
    f0 = ms.fase_deg(wr[:, :, 0])
    out, ref = {}, {}
    for n, j in (("VbVa", 1), ("VcVa", 2)):
        dr = ms.fase_deg(wr[:, :, j]) - f0
        ref[n] = float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(dr))))))
        out["real_" + n] = ms.envolver(dr, ref[n])
    for m in C.MODELOS:
        for s in C.SEMILLAS:
            w = C.ventanas_modelo(m, "BUS10", s)
            g0 = ms.fase_deg(w[:, :, 0])
            for n, j in (("VbVa", 1), ("VcVa", 2)):
                out["%s_s%d_%s" % (m, s, n)] = ms.envolver(ms.fase_deg(w[:, :, j]) - g0, ref[n])
    out["ref"] = np.array([ref["VbVa"], ref["VcVa"]])
    np.savez_compressed(str(C.DATOS_INF / "desfases_bus10.npz"), **out)
    print("desfases_bus10.npz", {k: round(float(v.std()), 3) for k, v in out.items() if k != "ref"})


# ------------------------------------------------------------------ base del TimeGAN (figura g y numeros)
def timegan_base():
    real = C.real20()[:20000]
    tg = C.timegan_filas()
    filas = []
    for g in ("BUS10", "BUS14", "L2V", "L4V"):
        j = C.idx(C.FASES[g])
        mn, mx = C.minmax(C.FASES[g])
        rn = (real[:, j] - mn) / (mx - mn)
        mu = rn.mean(axis=0)
        _, S, Vt = np.linalg.svd(rn - mu, full_matrices=False)
        var = (S ** 2) / (S ** 2).sum()
        comps = Vt[:2]
        rad = lambda x: float(np.mean(np.hypot(*((x - mu).dot(comps.T)).T)))
        r_real = rad(rn)
        filas.append([g, "real", -1, "%.6g" % r_real, "1", "%.6g" % var[:2].sum()])
        filas.append([g, "tg", -1, "%.6g" % rad((tg[:, j] - mn) / (mx - mn)),
                      "%.6g" % (rad((tg[:, j] - mn) / (mx - mn)) / r_real), ""])
        for m in ("cand", "fft"):
            for s in C.SEMILLAS:
                fil = np.round(C.desventanear(C.ventanas_modelo(m, g, s)), 5)
                r = rad((fil - mn) / (mx - mn))
                filas.append([g, m, s, "%.6g" % r, "%.6g" % (r / r_real), ""])
    escribir(C.DATOS_INF / "timegan_base.csv",
             ["grupo", "conjunto", "semilla", "radio", "radio_sobre_real", "var_explicada_2cp_real"], filas)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--solo", default="", help="ruido,secuencias,desfases,timegan (por defecto todo)")
    ap.add_argument("--sobrescribir", action="store_true")
    a = ap.parse_args()
    C.DATOS_INF.mkdir(parents=True, exist_ok=True)
    pasos = [p for p in a.solo.split(",") if p] or ["ruido", "secuencias", "desfases", "timegan"]
    marca = {"ruido": "ruido_absoluto.csv", "secuencias": "secuencias.csv", "desfases": "desfases_bus10.npz",
             "timegan": "timegan_base.csv"}
    for p in pasos:
        if (C.DATOS_INF / marca[p]).exists() and not a.sobrescribir:
            print("ya existe %s: se omite (usar --sobrescribir)" % marca[p])
            continue
        {"ruido": ruido_absoluto, "secuencias": secuencias_y_falla, "desfases": desfases_bus10,
         "timegan": timegan_base}[p]()


if __name__ == "__main__":
    main()
