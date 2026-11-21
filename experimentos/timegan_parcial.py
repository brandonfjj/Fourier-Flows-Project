#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
timegan_parcial.py -- Comparacion PARCIAL con el TimeGAN usando synthetic_pmu_data.csv (salida vieja de data_out.py).
Solo lectura y calculo (no entrena nada).

Como se construyo el CSV (data_out.export_to_csv, llamado desde main_timegan.py con generated_data):
  generated_data[i] es la ventana sintetica (48, 20) generada con las etiquetas de la ventana real i DESPUES de barajar
  (real_data_loading baraja las 19 953 ventanas con np.random.permutation sin semilla). Cada fila r < 19 953 del CSV es
  la muestra de la POSICION 0 de generated_data[r]; las filas 19 953..19 999 son las posiciones 1..47 de la ultima
  ventana (la fila 19 952 es su posicion 0). Luego desnormaliza x*(max-min)+min con el min/max real, pone la columna Time
  original (no corresponde a la ventana de la fila) y redondea a 5 decimales.
  => Un valor por ventana (posicion 0) + la cola de la ultima ventana; filas consecutivas = ventanas distintas.

Misma base para FF: de cada conjunto de ventanas FF (N, 48, C) se toma lo mismo (posicion 0 de cada ventana + posiciones
1..47 de la ultima) y se redondea a 5 decimales, como data_out.py. Real: filas 0..19 999 de la serie (es lo que da el
mismo procedimiento sobre las ventanas reales en su orden). Escala minmax con el min/max real de cada canal.
Metricas: media, desv., asimetria, curtosis en exceso y W1 contra el real, por canal (20); correlacion entre fases de
cada grupo en la misma fila; error de las identidades I = V*1e-6 (L2a/b/c, L4b/c) y In = Ia + Ib + Ic (L2, L4).
Modelos FF: candidata por canal (results/runs/candidata_s0-2; 20 canales) y (b) DFT por fase (results/runs/acoplefft_<grupo>_s*,
solo canales de tension y solo los grupos que existan).
Salida: results/acople/tabla_timegan_parcial.md/.csv (aborta si existe, salvo --sobrescribir).
"""
import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experimentos"))
import graficas_comparacion as gc  # noqa: E402

# CSV del TimeGAN: variable de entorno TIMEGAN_CSV o, si no existe, data/synthetic_pmu_data.csv (relativo a la raiz del
# repo; data/ y *.csv estan en .gitignore). Ver experimentos/LEEME_timegan.md.
CSV_TG = Path(os.environ.get("TIMEGAN_CSV", str(ROOT / "data" / "synthetic_pmu_data.csv")))
RUNS = ROOT / "results" / "runs"
CANALES = gc.CANALES
GRUPOS_V = {"BUS10": ["BUS10Va", "BUS10Vb", "BUS10Vc"], "BUS14": ["BUS14Va", "BUS14Vb", "BUS14Vc"],
            "L2V": ["L2Va_FLT", "L2Vb_FLT", "L2Vc_FLT"], "L4V": ["L4Va_FLT", "L4Vb_FLT", "L4Vc_FLT"]}
GRUPOS_FASE = [("BUS10 V", GRUPOS_V["BUS10"]), ("BUS14 V", GRUPOS_V["BUS14"]),
               ("L2 I", ["L2Ia_FLT", "L2Ib_FLT", "L2Ic_FLT"]), ("L2 V", GRUPOS_V["L2V"]),
               ("L4 I", ["L4Ia_FLT", "L4Ib_FLT", "L4Ic_FLT"]), ("L4 V", GRUPOS_V["L4V"])]
IDENT_V = [("L2Ia_FLT", "L2Va_FLT"), ("L2Ib_FLT", "L2Vb_FLT"), ("L2Ic_FLT", "L2Vc_FLT"),
           ("L4Ib_FLT", "L4Vb_FLT"), ("L4Ic_FLT", "L4Vc_FLT")]
IDENT_N = [("L2In_FLT", ["L2Ia_FLT", "L2Ib_FLT", "L2Ic_FLT"]), ("L4In_FLT", ["L4Ia_FLT", "L4Ib_FLT", "L4Ic_FLT"])]


def desventanear(w):
    """Igual que data_out.export_to_csv: posicion 0 de cada ventana + posiciones 1..47 de la ultima."""
    return np.concatenate([w[:, 0, :], w[-1, 1:, :]], axis=0)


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


def celda(v, n_esperado=3):
    v = [x for x in v if np.isfinite(x)]
    if not v:
        return "-"
    if len(v) == 1:
        return fmt(v[0]) + " (n=1)"
    v = np.array(v)
    return "%s ± %s%s" % (fmt(v.mean()), fmt(v.std(ddof=1)), "" if v.size == n_esperado else " (n=%d)" % v.size)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv-timegan", default=str(CSV_TG))
    ap.add_argument("--salida", default=str(ROOT / "results" / "acople" / "tabla_timegan_parcial"))
    ap.add_argument("--sobrescribir", action="store_true")
    a = ap.parse_args()
    sal = Path(a.salida)
    if not Path(a.csv_timegan).exists():
        sys.exit("no existe %s: definir TIMEGAN_CSV=/ruta/synthetic_pmu_data.csv o usar --csv-timegan "
                 "(ver experimentos/LEEME_timegan.md)" % a.csv_timegan)
    if sal.with_suffix(".md").exists() and not a.sobrescribir:
        sys.exit("ya existe %s (usar --sobrescribir)" % sal.with_suffix(".md"))
    from scipy.stats import wasserstein_distance, skew, kurtosis
    import pandas as pd

    datos, _ = gc.cargar_real(str(ROOT / "data" / "PMU_AlexyDonald2.csv"))      # (20001, 20) fisico
    mn, mx = datos.min(axis=0), datos.max(axis=0)
    rng_ = mx - mn
    real = datos[:20000]
    df = pd.read_csv(a.csv_timegan)
    df.columns = df.columns.str.strip()
    assert list(df.columns[1:21]) == CANALES, "columnas del CSV del TimeGAN"
    tg = df[CANALES].values.astype(np.float64)
    L = []

    def p(s=""):
        print(s)
        L.append(s)

    # ---------------- verificaciones del CSV
    tg_n = (tg - mn) / rng_
    lag1 = lambda x: np.corrcoef(x[:-1], x[1:])[0, 1]
    j0 = CANALES.index("BUS10Va")
    chk = {"filas": len(tg), "no_finitos": int((~np.isfinite(tg)).sum()),
           "fuera01": int(((tg_n < 0) | (tg_n > 1)).sum()), "min01": tg_n.min(), "max01": tg_n.max(),
           "lag1_tg_filas_0_19951": lag1(tg[:19952, j0]), "lag1_tg_ultima_ventana": lag1(tg[19952:, j0]),
           "lag1_real": lag1(real[:, j0])}

    # ---------------- conjuntos (filas, 20) con NaN donde el modelo no tiene el canal
    conj = {"real": [real], "tg": [tg], "cand": [], "fft": []}
    nfilas = {"real": [len(real)], "tg": [len(tg)], "cand": [], "fft": []}
    for s in (0, 1, 2):
        r = RUNS / ("candidata_s%d" % s) / "pmu_sintetico.npz"
        if r.exists():
            z = np.load(str(r))
            nom = [str(c) for c in z["canales"]]
            x = np.round(desventanear(z["sintetico"][:, :, [nom.index(c) for c in CANALES]]), 5)
            conj["cand"].append(x)
            nfilas["cand"].append(len(x))
        x = np.full((0, 20), np.nan)
        partes = {}
        for g, fases in GRUPOS_V.items():
            r = RUNS / ("acoplefft_%s_s%d" % (g, s)) / "pmu_sintetico.npz"
            if r.exists():
                z = np.load(str(r))
                nom = [str(c) for c in z["canales"]]
                partes[g] = np.round(desventanear(z["sintetico"][:, :, [nom.index(c) for c in fases]]), 5)
        if partes:
            n = min(len(v) for v in partes.values())
            x = np.full((n, 20), np.nan)
            for g, v in partes.items():
                for jj, c in enumerate(GRUPOS_V[g]):
                    x[:, CANALES.index(c)] = v[:n, jj]
            conj["fft"].append(x)
            nfilas["fft"].append(n)
    grupos_b = sorted(set(g for s in (0, 1, 2) for g in GRUPOS_V
                          if (RUNS / ("acoplefft_%s_s%d" % (g, s)) / "pmu_sintetico.npz").exists()))
    cols = [("real", "real"), ("tg", "TimeGAN (CSV)"), ("cand", "FF candidata por canal"), ("fft", "FF (b) DFT por fase")]

    # ---------------- metricas por canal
    rn = (real - mn) / rng_
    blo = (np.arange(len(rn)) // 401) % 2
    filas_csv = []
    tabla_canal = {}
    for j, c in enumerate(CANALES):
        for m in ("media", "desv", "asim", "curt", "w1"):
            tabla_canal[(c, m)] = {}
        for k, _ in cols:
            vals = {m: [] for m in ("media", "desv", "asim", "curt", "w1", "fuera")}
            for x in conj[k]:
                v = (x[:, j] - mn[j]) / rng_[j]
                if not np.isfinite(v).all():
                    continue
                vals["media"].append(v.mean())
                vals["desv"].append(v.std())
                vals["asim"].append(skew(v))
                vals["curt"].append(kurtosis(v))
                vals["fuera"].append(100.0 * ((v < 0) | (v > 1)).mean())
                if k == "real":
                    vals["w1"].append(wasserstein_distance(v[blo == 0], v[blo == 1]))
                else:
                    vals["w1"].append(wasserstein_distance(v, rn[:, j]))
            for m in ("media", "desv", "asim", "curt", "w1"):
                tabla_canal[(c, m)][k] = vals[m]
                for i_, v in enumerate(vals[m]):
                    filas_csv.append(["canal", c, m, k, i_, "%.6g" % v])
            tabla_canal[(c, "fuera")] = tabla_canal.get((c, "fuera"), {})
            tabla_canal[(c, "fuera")][k] = vals["fuera"]

    # ---------------- correlaciones entre fases (misma fila)
    corr = {}
    for g, fases in GRUPOS_FASE:
        jj = [CANALES.index(c) for c in fases]
        for (i1, i2) in ((0, 1), (0, 2), (1, 2)):
            clave = (g, "%s–%s" % (fases[i1].replace("_FLT", ""), fases[i2].replace("_FLT", "")))
            corr[clave] = {}
            for k, _ in cols:
                v = []
                for x in conj[k]:
                    a1, a2 = x[:, jj[i1]], x[:, jj[i2]]
                    if np.isfinite(a1).all() and np.isfinite(a2).all():
                        v.append(np.corrcoef(a1, a2)[0, 1])
                corr[clave][k] = v
                for i_, vv in enumerate(v):
                    filas_csv.append(["corr", g, clave[1], k, i_, "%.6g" % vv])

    # ---------------- identidades
    def err_ident(x, real_base=False):
        out = {}
        for ci, cv in IDENT_V:
            e = np.abs(x[:, CANALES.index(ci)] - 1e-6 * x[:, CANALES.index(cv)]) / rng_[CANALES.index(ci)]
            out["%s = %s·1e-6" % (ci.replace("_FLT", ""), cv.replace("_FLT", ""))] = e
        for cn, cs in IDENT_N:
            e = np.abs(x[:, CANALES.index(cn)] - x[:, [CANALES.index(c) for c in cs]].sum(axis=1)) / rng_[CANALES.index(cn)]
            out["%s = %s" % (cn.replace("_FLT", ""), " + ".join(c.replace("_FLT", "") for c in cs))] = e
        return out
    ident = {}
    bases = [("real", "real (sin redondear)", [real]), ("real5", "real redondeado a 5 decimales", [np.round(real, 5)]),
             ("tg", "TimeGAN (CSV)", [tg]), ("cand", "FF candidata por canal", conj["cand"])]
    for k, _, xs in bases:
        for x in xs:
            for nombre, e in err_ident(x).items():
                ident.setdefault(nombre, {}).setdefault(k, []).append((e.mean(), np.percentile(e, 99), e.max()))
                filas_csv.append(["ident", nombre, "media|p99|max", k, len(ident[nombre][k]) - 1,
                                  "%.6g|%.6g|%.6g" % (e.mean(), np.percentile(e, 99), e.max())])
    paso_red = {c: 1e-5 / rng_[j] for j, c in enumerate(CANALES)}

    # ---------------- texto
    p("# Comparación parcial con el TimeGAN (synthetic_pmu_data.csv)")
    p("")
    p("Generado por `experimentos/timegan_parcial.py`. Todo [medido] salvo lo marcado. TimeGAN: un solo modelo (n=1, "
      "sin semillas). FF: media ± desv. entre semillas 0-2 (ddof=1). Escala minmax = min/max real de cada canal.")
    p("")
    p("## Qué es cada fila de synthetic_pmu_data.csv (según data_out.py y main_timegan.py)")
    p("")
    p("- `real_data_loading` corta la serie (20 001 filas) en 19 953 ventanas de 48 (inicios 0..19 952), las normaliza "
      "con `MinMaxScaler` ((x − min)/(max − min + 1e-7), min/max de toda la serie por canal) y las **baraja** con "
      "`np.random.permutation` sin semilla fija (la permutación no se guardó).")
    p("- `timegan()` genera una ventana por ventana real: `generated_data[i]` usa ruido nuevo y la secuencia de "
      "`Etiqueta` de la ventana real barajada i (condicional). La salida pasa por `recovery(...)` con "
      "`activation_fn=tf.nn.sigmoid` (timegan.py, línea 238): siempre en (0, 1).")
    p("- `export_to_csv` toma la **posición 0** de cada ventana generada, en el orden barajado (19 953 filas), y le "
      "agrega las posiciones 1..47 de la última ventana (47 filas): 20 000 filas. Desnormaliza con x·(max − min) + min "
      "(sin el 1e-7 del `MinMaxScaler`: diferencia ≤ 1e-7 en unidades físicas, menor que el redondeo), copia la columna "
      "`Time` original (no corresponde a la ventana de la fila) y redondea a 5 decimales.")
    p("- Por eso cada fila r < 19 952 es **un valor por ventana** de una ventana sintética distinta, sin relación temporal "
      "con la fila siguiente; las 20 columnas de una misma fila sí son el mismo instante de la misma ventana. Las filas "
      "19 952..19 999 forman **una sola** ventana completa de 48.")
    p("- Comprobación [medido]: %d filas, %d no finitos; autocorrelación de BUS10Va entre filas consecutivas: %.3f en "
      "las filas 0..19 951 del TimeGAN, %.4f dentro de la última ventana (filas 19 952..19 999) y %.4f en el real."
      % (chk["filas"], chk["no_finitos"], chk["lag1_tg_filas_0_19951"], chk["lag1_tg_ultima_ventana"], chk["lag1_real"]))
    p("- Mismo archivo de datos: el `data/PMU_AlexyDonald2.csv` de la copia del TimeGAN tiene el mismo sha256 que el de "
      "este repo [medido]. La copia del código es la del semestre pasado (puede no ser la versión actual) y el CSV es "
      "de junio de 2026 [informe].")
    p("")
    p("**Misma base para FF:** de cada conjunto de ventanas FF se toma lo mismo que hace `export_to_csv` (posición 0 de "
      "cada ventana + posiciones 1..47 de la última) y se redondea a 5 decimales. Filas por conjunto: real %s; TimeGAN %s; "
      "candidata %s; (b) %s. Real = filas 0..19 999 de la serie (lo que da el mismo procedimiento sobre las ventanas "
      "reales en su orden). (b) existe para: %s." % (nfilas["real"], nfilas["tg"], nfilas["cand"], nfilas["fft"],
                                                     ", ".join(grupos_b) if grupos_b else "ningún grupo"))
    p("")
    p("## Fuera de rango: NO comparable")
    p("")
    p("La salida del TimeGAN pasa por una sigmoide (timegan.py:238, `activation_fn=tf.nn.sigmoid` en `recovery`), así "
      "que no puede salir de [0,1]: en el CSV hay %d de %d valores fuera de [0,1] (mínimo %.4f, máximo %.4f en escala "
      "minmax) [medido]. FF no tiene esa restricción. Un 0 %% del TimeGAN no indica que modele mejor el rango: es una "
      "propiedad de la arquitectura. Por eso el %% fuera de rango no se compara entre ambos. Como referencia, el %% "
      "fuera de FF en esta misma base (un valor por ventana) va en la tabla por canal (fila «%% fuera»)."
      % (chk["fuera01"], tg.size, chk["min01"], chk["max01"]))
    p("")
    p("## Métricas por canal (escala minmax)")
    p("")
    p("W1 = Wasserstein-1 contra el real (todas las filas). En la columna real, W1 = real contra real (filas en bloques "
      "de 401 pares vs impares). Curtosis en exceso (seno puro: −1.5).")
    p("")
    nom_m = [("media", "media"), ("desv", "desv."), ("asim", "asimetría"), ("curt", "curtosis"), ("w1", "W1"),
             ("fuera", "% fuera de [0,1]")]
    p("| canal | métrica | " + " | ".join(n for _, n in cols) + " |")
    p("|---|---|" + "---|" * len(cols))
    for c in CANALES:
        for m, nm in nom_m:
            cs = []
            for k, _ in cols:
                v = tabla_canal[(c, m)][k]
                if m == "fuera" and k == "tg":
                    cs.append("no comparable")
                elif k in ("real", "tg"):
                    cs.append(fmt(v[0]) if v else "-")
                else:
                    cs.append(celda(v))
            p("| %s | %s | %s |" % (c.replace("_FLT", ""), nm, " | ".join(cs)))
    p("")
    p("Resumen por canal: cuántos canales tienen W1 menor (más parecido al real) en TimeGAN que en FF:")
    for k, nk in (("cand", "candidata"), ("fft", "(b)")):
        n_tot, n_tg = 0, 0
        for c in CANALES:
            vf = [x for x in tabla_canal[(c, "w1")][k] if np.isfinite(x)]
            if not vf:
                continue
            n_tot += 1
            n_tg += tabla_canal[(c, "w1")]["tg"][0] < np.mean(vf)
        p("- TimeGAN vs %s: W1 del TimeGAN menor que la media de FF en %d de %d canales." % (nk, n_tg, n_tot))
    p("")
    p("## Correlación entre fases (Pearson, misma fila = mismo instante de la misma ventana)")
    p("")
    p("| grupo | par | " + " | ".join(n for _, n in cols) + " |")
    p("|---|---|" + "---|" * len(cols))
    for (g, par), d in corr.items():
        cs = [fmt(d[k][0]) if (k in ("real", "tg") and d[k]) else celda(d[k]) for k, _ in cols]
        p("| %s | %s | %s |" % (g, par, " | ".join(cs)))
    p("")
    p("La candidata genera cada canal con un flujo independiente: la fila i de un canal y la fila i de otro vienen de "
      "ventanas sin relación, así que su correlación es ≈ 0 por construcción. (b) genera las tres fases de un grupo "
      "juntas. El TimeGAN genera los 20 canales juntos.")
    p("")
    p("## Identidades físicas (error / rango real del canal de la izquierda)")
    p("")
    p("Por fila: |I − V·1e-6| y |In − (Ia + Ib + Ic)|, divididos por el rango real (max − min) de I o In. "
      "Celdas: media / p99 / máximo. El redondeo a 5 decimales de data_out.py pone un piso: paso 1e-5 / rango = "
      + ", ".join("%s %.1e" % (c.replace("_FLT", ""), paso_red[c]) for c in
                  ["L2Ia_FLT", "L2Ib_FLT", "L2Ic_FLT", "L2In_FLT", "L4Ib_FLT", "L4Ic_FLT", "L4In_FLT"]) +
      " (la columna «real redondeado» mide ese piso). (b) no genera corrientes: no aplica.")
    p("")
    cols_i = [(k, n) for k, n, _ in bases]
    p("| identidad | " + " | ".join(n for _, n in cols_i) + " |")
    p("|---|" + "---|" * len(cols_i))
    for nombre, d in ident.items():
        cs = []
        for k, _ in cols_i:
            v = d.get(k, [])
            if not v:
                cs.append("-")
            elif len(v) == 1:
                cs.append("%s / %s / %s" % tuple(fmt(x) for x in v[0]))
            else:
                arr = np.array(v)
                cs.append("%s / %s / %s (media de %d semillas)" % (fmt(arr[:, 0].mean()), fmt(arr[:, 1].mean()),
                                                                   fmt(arr[:, 2].mean()), len(v)))
        p("| %s | %s |" % (nombre, " | ".join(cs)))
    p("")
    p("Contexto: el TimeGAN del profesor suma términos físicos a la pérdida del generador (`calculate_physics_loss`, "
      "`calculate_ohm_loss`, `calculate_branch_power_loss`, `calculate_voltage_limit_loss`; timegan.py, líneas 540-549) "
      "[medido en el código]. `calculate_ohm_loss` compara, por ventana, el RMS de la caída de tensión BUS − línea con "
      "RMS(I)·Z; no impone directamente I = V·1e-6 ni In = Ia + Ib + Ic (las otras tres funciones no las revisé en "
      "detalle). FF no tiene ninguna restricción física.")
    p("")
    p("## No comparable con este archivo")
    p("")
    p("| métrica | motivo |")
    p("|---|---|")
    p("| % fuera de [0,1] | La sigmoide de salida del TimeGAN (timegan.py:238) lo deja en (0,1) por arquitectura; FF no "
      "tiene esa restricción. Ver la sección «Fuera de rango». |")
    p("| Rugosidad (2.ª diferencia) | Necesita muestras consecutivas de la misma ventana. Filas consecutivas del CSV son "
      "posiciones 0 de ventanas distintas (orden barajado); solo hay una ventana completa (filas 19 952..19 999): n = 1. |")
    p("| Espectro / distancia log-espectral | Igual que la rugosidad: requiere la ventana de 48 completa. Una sola "
      "ventana no da una potencia media por componente. |")
    p("| Desfase entre fases (Vb−Va, Vc−Va) | Se estima ajustando la senoide de 49.9 Hz a cada ventana de 48; con un "
      "valor por ventana no hay nada que ajustar. |")
    p("| PCA de ventanas (radio 3 o 20 canales) | Opera sobre ventanas (48 × canales); el CSV no las tiene. |")
    p("| Discriminativa (GRU, \\|acc − 0.5\\|) | La GRU clasifica ventanas (N, 48, canales) con la partición por bloques "
      "de tiempo; con un valor por ventana no hay secuencias. |")
    p("| Predictiva (L4Vc con los otros 19, MAE) | También entrena una GRU sobre ventanas de 48. |")
    p("| Zona sana / falla | Las filas no tienen índice temporal (la permutación no se guardó; la columna Time es la "
      "original, no la de la ventana). |")
    p("")
    p("Para estas métricas hace falta `generated_data` (N, 48, 20) antes de `export_to_csv`: ver "
      "`experimentos/LEEME_timegan.md`.")
    sal.parent.mkdir(parents=True, exist_ok=True)
    sal.with_suffix(".md").write_text("\n".join(L) + "\n")
    with open(str(sal.with_suffix(".csv")), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tipo", "clave", "metrica", "conjunto", "indice", "valor"])
        w.writerows(filas_csv)
    print("\nTabla:", sal.with_suffix(".md"))


if __name__ == "__main__":
    main()
