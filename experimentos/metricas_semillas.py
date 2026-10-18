#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
metricas_semillas.py -- Metricas de la semana 11 por semilla (0, 1, 2) y media +- desviacion (ddof=1, n = 3).
Solo lectura y calculo (no entrena). La semilla 0 es la corrida rep (orig es identica y no se cuenta).

Reutiliza, sin reescribirlas:
  - de graficas_comparacion.py: cargar_real, normalizar, muestrear_ventanas, submuestra, pca_ajustar, proyectar
  - de analisis_rep.py: ventanas_todas, rug, dist_logesp, quitar_recta, fuera01
    (analisis_rep.py ejecuta todo al importarse y escribe en rep/analisis/, asi que NO se importa: se
     extraen del archivo, por AST, solo las definiciones de esas funciones)

Salidas en results/agregados/:
  metricas_semillas_canales.csv   una fila por (semilla, canal)
  metricas_semillas_resumen.csv   escalares por semilla + media y desv entre semillas
Metricas:
  a) PCA conjunta (48x20 aplanado, 3000 ventanas, misma secuencia aleatoria que analisis_rep.py D):
     radio medio real, FF, control de canales barajados, y razones sobre el real
  b) distancia log-espectral cruda y sin la recta por ventana; rugosidad absoluta real y sintetica
  c) fuera de [0,1] antes (despues = 0 por construccion) y efecto del recorte en rugosidad s/r y d_logesp
  d) desviacion estandar del desfase Vb-Va y Vc-Va de BUS10 en ventanas fisicas de 48 muestras: fase del
     fundamental (49.9 Hz) por minimos cuadrados, envuelto alrededor de la media circular real. Real: todas las
     ventanas y zona sana (inicios fuera de 1500-4600 y 10500-13800). NO se usa el bin 1 de la FFT (fuga de la rampa)
"""
import ast
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experimentos"))
import graficas_comparacion as gc  # noqa: E402

RUNS = ROOT / "results" / "runs"
CORRIDAS = [("s0", "s0_e2000_lr1e-4_p5_rep"),
            ("s1", "s1_e2000_lr1e-4_p5_base"),
            ("s2", "s2_e2000_lr1e-4_p5_base")]
OUT = ROOT / "results" / "agregados"
CANALES = gc.CANALES
INDEP13 = ["BUS10Va", "BUS10Vb", "BUS10Vc", "BUS14Va", "BUS14Vb", "BUS14Vc",
           "L2Va_FLT", "L2Vb_FLT", "L2Vc_FLT", "L4Va_FLT", "L4Vb_FLT", "L4Vc_FLT", "L4Ia_FLT"]
GRUPOS = [("indep13", INDEP13),
          ("indep12", [c for c in INDEP13 if c != "L4Ia_FLT"]),
          ("todos20", CANALES)]


def funciones_de_analisis_rep():
    """Extrae por AST las funciones puras de analisis_rep.py sin ejecutar el resto del archivo."""
    ruta = ROOT / "experimentos" / "analisis_rep.py"
    arbol = ast.parse(ruta.read_text())
    quiero = ("ventanas_todas", "rug", "dist_logesp", "quitar_recta", "fuera01")
    nodos = [n for n in arbol.body if isinstance(n, ast.FunctionDef) and n.name in quiero]
    if sorted(n.name for n in nodos) != sorted(quiero):
        raise RuntimeError("analisis_rep.py cambio: faltan funciones")
    ns = {"np": np, "V": 48, "EPS": 1e-12}
    exec(compile(ast.Module(body=nodos), str(ruta), "exec"), ns)
    return ns


F = funciones_de_analisis_rep()


_T = np.arange(48) * 5e-5
_A = np.stack([np.cos(2 * np.pi * 49.9 * _T), np.sin(2 * np.pi * 49.9 * _T)], axis=1)
_PINV = np.linalg.pinv(_A)          # (2, 48)


def fase_deg(w):
    """Fase del fundamental (49.9 Hz) por minimos cuadrados sobre ventanas FISICAS (N, 48).
    No se usa el bin 1 de la FFT: con 48 muestras (0.12 ciclo) esta dominado por la fuga de la rampa."""
    c = w.dot(_PINV.T)
    return np.degrees(np.arctan2(-c[:, 1], c[:, 0]))


def envolver(dif, ref):
    return (dif - ref + 180.0) % 360.0 - 180.0 + ref


def desfases(wr, ws, j, sana):
    """Desfase del canal j respecto al 0 (BUS10Va), grados, con ventanas fisicas.
    Devuelve (std real todas, std real zona sana, std sintetico, media real)."""
    dr = fase_deg(wr[:, :, j]) - fase_deg(wr[:, :, 0])
    ref = np.degrees(np.angle(np.mean(np.exp(1j * np.radians(dr)))))
    dr = envolver(dr, ref)
    ds = envolver(fase_deg(ws[:, :, j]) - fase_deg(ws[:, :, 0]), ref)
    return float(dr.std()), float(dr[sana].std()), float(ds.std()), float(dr.mean())


def pca_radios(norm_real, sint_n):
    """Misma secuencia aleatoria que analisis_rep.py (seccion D): semilla 0, 3000 ventanas."""
    rs = np.random.RandomState(0)
    real_w = gc.muestrear_ventanas(norm_real, 3000, rs)
    ff_w = gc.submuestra(sint_n, 3000, rs)
    for _ in range(4):                    # fig_ventanas: 4 canales x 2 series
        for w in (real_w, ff_w):
            rs.choice(len(w), size=6, replace=False)
    ctrl = real_w.copy()
    for c in range(ctrl.shape[2]):
        ctrl[:, :, c] = ctrl[rs.permutation(len(ctrl)), :, c]
    mu, comps, _ = gc.pca_ajustar(real_w.reshape(len(real_w), -1))
    r = []
    for w in (real_w, ff_w, ctrl):
        pr = gc.proyectar(w.reshape(len(w), -1), mu, comps)
        r.append(float(np.mean(np.hypot(pr[:, 0], pr[:, 1]))))
    return r


def estad(v):
    v = np.asarray(v, dtype=float)
    return [v.mean(), v.std(ddof=1), v.min(), v.max()]


def main():
    datos, _ = gc.cargar_real(str(ROOT / "data" / "PMU_AlexyDonald2.csv"))
    mn, mx = datos.min(axis=0), datos.max(axis=0)
    norm_real = gc.normalizar(datos, mn, mx)
    wr_all = F["ventanas_todas"](norm_real)
    rug_r = F["rug"](wr_all)
    wr_dt = F["quitar_recta"](wr_all)

    idx48 = np.arange(48)[None, :] + np.arange(datos.shape[0] - 47)[:, None]
    wr_fis = datos[:, :3][idx48].transpose(0, 1, 2)   # (N, 48, 3) fisico: BUS10Va, Vb, Vc
    sana = np.ones(len(wr_fis), dtype=bool)           # inicios de ventana fuera de la falla y la sobretension
    sana[1500:4600] = False
    sana[10500:13800] = False

    filas_c, esc = [], {}      # esc[nombre] = [valor por semilla]
    idx = {c: i for i, c in enumerate(CANALES)}
    for k, d in CORRIDAS:
        z = np.load(str(RUNS / d / "pmu_sintetico.npz"))
        if [str(c) for c in z["canales"]] != CANALES:
            sys.exit("Canales en orden distinto en " + d)
        s = gc.normalizar(z["sintetico"], mn, mx)
        sc = np.clip(s, 0.0, 1.0)
        rug_s, rug_c = F["rug"](s), F["rug"](sc)
        d_cruda = F["dist_logesp"](wr_all, s)
        d_sinrecta = F["dist_logesp"](wr_dt, F["quitar_recta"](s))
        d_clip = F["dist_logesp"](wr_all, sc)
        fuera = F["fuera01"](s)
        for c in CANALES:
            j = idx[c]
            filas_c.append([k, c, rug_r[j], rug_s[j], rug_s[j] / rug_r[j], rug_c[j] / rug_r[j],
                            d_cruda[j], d_sinrecta[j], d_clip[j], fuera[j]])

        radios = pca_radios(norm_real, s)
        esc.setdefault("pca_radio_real", []).append(radios[0])
        esc.setdefault("pca_radio_FF", []).append(radios[1])
        esc.setdefault("pca_radio_control", []).append(radios[2])
        esc.setdefault("pca_FF_sobre_real", []).append(radios[1] / radios[0])
        esc.setdefault("pca_control_sobre_real", []).append(radios[2] / radios[0])

        ws_b = z["sintetico"][:, :, :3]                # BUS10Va, Vb, Vc, unidades fisicas
        for nombre, j in (("Vb-Va", 1), ("Vc-Va", 2)):
            sr_, srs_, ss_, mr_ = desfases(wr_fis, ws_b, j, sana)
            esc.setdefault("desfase_%s_std_real_deg" % nombre, []).append(sr_)
            esc.setdefault("desfase_%s_std_real_zona_sana_deg" % nombre, []).append(srs_)
            esc.setdefault("desfase_%s_std_sint_deg" % nombre, []).append(ss_)
            esc.setdefault("desfase_%s_media_real_deg" % nombre, []).append(mr_)

    cab_c = ["semilla", "canal", "rug_real", "rug_sint", "rug_sr", "rug_sr_recortado",
             "dlogesp_cruda", "dlogesp_sin_recta", "dlogesp_recortado", "fuera_pct"]
    cols = {n: i for i, n in enumerate(cab_c)}
    for g, miembros in GRUPOS:
        for n in cab_c[2:]:
            for k, _ in CORRIDAS:
                v = [f[cols[n]] for f in filas_c if f[0] == k and f[1] in miembros]
                esc.setdefault("%s_%s" % (g, n), []).append(float(np.mean(v)))
    esc["fuera_pct_despues_de_recortar"] = [0.0, 0.0, 0.0]

    OUT.mkdir(parents=True, exist_ok=True)
    with open(str(OUT / "metricas_semillas_canales.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cab_c)
        w.writerows(filas_c)
    with open(str(OUT / "metricas_semillas_resumen.csv"), "w", newline="") as f:
        f.write("# n = 3 semillas (s0 = rep). desv con ddof=1. Metricas en unidades normalizadas (min-max por canal). "
                "Grupos: indep13, indep12 (sin L4Ia), todos20 (promedio simple sobre canales).\n")
        w = csv.writer(f)
        w.writerow(["metrica", "s0", "s1", "s2", "media", "desv", "min", "max"])
        for n, v in esc.items():
            w.writerow([n] + v + estad(v))

    print("%-42s %10s %10s %10s | %10s %9s" % ("metrica", "s0", "s1", "s2", "media", "desv"))
    for n, v in esc.items():
        m = estad(v)
        print("%-42s %10.4g %10.4g %10.4g | %10.4g %9.3g" % (n, v[0], v[1], v[2], m[0], m[1]))
    print("\nGuardado en", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
