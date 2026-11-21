#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
prueba_timegan.py -- Prueba del procedimiento --timegan (paso 5): guarda las ventanas de (b) BUS10 s0 en el formato
esperado para el TimeGAN y comprueba que la columna "TimeGAN" sale identica a la de (b).

Archivo de prueba (N, 48, 20) en el orden de CANALES: BUS10Va/b/c = (b) BUS10 s0 (results/runs/acoplefft_BUS10_s0);
los otros 17 canales = candidata s0 (solo para completar la forma; la prueba de BUS10 no los usa).
  --escala 01:     (x - min) / (max - min + 1e-7) con el min/max real de cada canal (= escala de generated_data del TimeGAN)
  --escala fisica: unidades fisicas
Comprobaciones (en --dir, una carpeta temporal):
  1. analisis_grupo.py --grupo BUS10 --semillas 0 --timegan <archivo> (escala 01 y fisica): en tabla_bus10.csv la columna
     "TimeGAN" debe ser igual, celda por celda, a "acoplado (b) DFT por fase"; en metricas_bus10.csv, tg vs fft_s0
     (diferencia maxima absoluta y relativa).
  2. (si se pasa --disc) metricas_tf/disc_grupo.py --grupo BUS10 --semilla 0 --fuentes real,barajado,ff_fft --timegan:
     score de timegan == score de ff_fft (sin y con recorte), y ff_fft == results/acople/disc_bus10.csv (semilla 0).
     Tambien analisis_grupo con ese CSV: la fila de la discriminativa debe coincidir entre (b) y TimeGAN.
"""
import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experimentos"))
import graficas_comparacion as gc  # noqa: E402

PY = sys.executable
B = ["BUS10Va", "BUS10Vb", "BUS10Vc"]


def construir(d):
    datos20, _ = gc.cargar_real(str(ROOT / "data" / "PMU_AlexyDonald2.csv"))
    mn, mx = datos20.min(axis=0), datos20.max(axis=0)
    zb = np.load(str(ROOT / "results" / "runs" / "acoplefft_BUS10_s0" / "pmu_sintetico.npz"))
    zc = np.load(str(ROOT / "results" / "runs" / "candidata_s0" / "pmu_sintetico.npz"))
    nb, nc = [str(c) for c in zb["canales"]], [str(c) for c in zc["canales"]]
    assert len(zb["sintetico"]) == len(zc["sintetico"]), "N distinto entre (b) s0 y candidata s0"
    fis = np.empty((len(zb["sintetico"]), 48, 20))
    for i, c in enumerate(gc.CANALES):
        fis[:, :, i] = zb["sintetico"][:, :, nb.index(c)] if c in B else zc["sintetico"][:, :, nc.index(c)]
    u01 = (fis - mn) / (mx - mn + 1e-7)
    np.save(str(d / "tg_prueba_fisica.npy"), fis)
    np.save(str(d / "tg_prueba_01.npy"), u01)
    print("guardados %s y %s, forma %s" % (d / "tg_prueba_fisica.npy", d / "tg_prueba_01.npy", fis.shape))


def correr(args):
    print("$ " + " ".join(str(a) for a in args))
    r = subprocess.run([str(a) for a in args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       universal_newlines=True, env=dict(os.environ, TF_CPP_MIN_LOG_LEVEL="3"))
    if r.returncode != 0:
        print(r.stdout[-3000:])
        sys.exit("fallo (codigo %d)" % r.returncode)
    return r.stdout


def comparar_tabla(ruta):
    filas = list(csv.DictReader(open(str(ruta))))
    dif = [(f["grupo"], f["metrica"], f["acoplado (b) DFT por fase"], f["TimeGAN"]) for f in filas
           if f["acoplado (b) DFT por fase"] != f["TimeGAN"]]
    print("  tabla %s: %d filas, %d celdas distintas entre (b) y TimeGAN" % (ruta.name, len(filas), len(dif)))
    for x in dif[:10]:
        print("    DISTINTA:", x)
    return len(filas), len(dif)


def comparar_metricas(ruta):
    val = {}
    for r in csv.DictReader(open(str(ruta))):
        val[(r["conjunto"], r["metrica"])] = float(r["valor"])
    ms = sorted(m for (k, m) in val if k == "tg")
    da, dr, n_ig = 0.0, 0.0, 0
    for m in ms:
        a, b = val[("tg", m)], val[("fft_s0", m)]
        if (np.isnan(a) and np.isnan(b)) or a == b:
            n_ig += 1
            continue
        da = max(da, abs(a - b))
        dr = max(dr, abs(a - b) / max(abs(b), 1e-300))
    print("  metricas: %d; identicas bit a bit %d; dif. max. absoluta %.3g, relativa %.3g" % (len(ms), n_ig, da, dr))
    return len(ms), n_ig, da, dr


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True, help="carpeta temporal para el archivo de prueba y las salidas")
    ap.add_argument("--disc", action="store_true", help="probar tambien la discriminativa (~4 min)")
    a = ap.parse_args()
    d = Path(a.dir)
    d.mkdir(parents=True, exist_ok=True)
    if not (d / "tg_prueba_01.npy").exists():
        construir(d)
    res = {}
    disc_csv = d / "disc_prueba.csv"
    if a.disc:
        correr([PY, ROOT / "experimentos" / "metricas_tf" / "disc_grupo.py", "--grupo", "BUS10", "--semilla", "0",
                "--fuentes", "real,barajado,ff_fft", "--timegan", d / "tg_prueba_01.npy", "--escala", "01",
                "--salida", disc_csv])
        filas = {(r["fuente"], r["recorte"]): r["score"] for r in csv.DictReader(open(str(disc_csv)))}
        ref = {(r["fuente"], r["recorte"]): r["score"] for r in csv.DictReader(open(str(ROOT / "results" / "acople" / "disc_bus10.csv")))
               if r["semilla"] == "0"}
        for rec in ("no", "si"):
            print("  discriminativa recorte=%s: ff_fft %s | timegan %s | disc_bus10.csv ff_fft s0 %s" % (
                rec, filas[("ff_fft", rec)], filas[("timegan", rec)], ref.get(("ff_fft", rec))))
        for f in ("real", "barajado"):
            print("  discriminativa %s: %s (disc_bus10.csv s0: %s)" % (f, filas[(f, "no")], ref.get((f, "no"))))
        res["disc"] = all(filas[("ff_fft", r)] == filas[("timegan", r)] for r in ("no", "si"))
        res["disc_vs_bus10"] = all(filas[(f, r)] == ref[(f, r)] for f, r in filas if f != "timegan")
    for esc in ("01", "fisica"):
        out = d / ("analisis_%s" % esc)
        args = [PY, ROOT / "experimentos" / "analisis_grupo.py", "--grupo", "BUS10", "--semillas", "0", "--timegan",
                d / ("tg_prueba_%s.npy" % esc), "--escala", esc, "--salida", out, "--disc-h10", ""]
        args += ["--disc", disc_csv if a.disc else ""]
        if (out / "metricas_bus10.csv").exists():
            args.append("--sobrescribir")
        correr(args)
        print("escala %s:" % esc)
        n, nd = comparar_tabla(out / "tabla_bus10.csv")
        nm, n_ig, da, dr = comparar_metricas(out / "metricas_bus10.csv")
        res["tabla_" + esc] = (nd == 0)
        res["metricas_" + esc] = (n_ig, nm, da, dr)
    print("\nRESULTADO:", res)


if __name__ == "__main__":
    main()
