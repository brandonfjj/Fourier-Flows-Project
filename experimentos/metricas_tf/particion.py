# -*- coding: utf-8 -*-
"""
particion.py -- Datos reales en ventanas de 48, normalizacion identica a la del TimeGAN y particion por bloques.

Ventanas: inicio s en range(0, 20001 - 48) = 0..19952 (19 953), igual que data_loading.py del TimeGAN.
Normalizacion: min-max por columna sobre TODA la serie, con +1e-7 en el denominador (igual que MinMaxScaler).
Indices de muestra: base 0, extremos inclusivos (las filas del CSV son 0..20000).

Particion por bloques de tiempo (BLOQUES_PRUEBA). Hueco de 47 muestras entre el ultimo dato de entrenamiento
y el primero de prueba, y al reves (mismo criterio que --valid-bloque de pmu_pipeline.py). Cada ventana vive
entera dentro de una region; no hay muestras compartidas entre una ventana de entrenamiento y una de prueba.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

CANALES = [
    "BUS10Va", "BUS10Vb", "BUS10Vc",
    "BUS14Va", "BUS14Vb", "BUS14Vc",
    "L2Ia_FLT", "L2Ib_FLT", "L2Ic_FLT", "L2In_FLT",
    "L2Va_FLT", "L2Vb_FLT", "L2Vc_FLT",
    "L4Ia_FLT", "L4Ib_FLT", "L4Ic_FLT", "L4In_FLT",
    "L4Va_FLT", "L4Vb_FLT", "L4Vc_FLT",
]
N_MUESTRAS = 20001
VENT = 48
HUECO = 47
# (inicio, fin) inclusivos, base 0. Falla 2001-4082 y sobretension ~10500-13800: un bloque de prueba dentro de cada una.
BLOQUES_PRUEBA = [(3000, 3999), (12000, 12999), (17001, 20000)]


def cargar_real():
    """Serie real (20001, 20) en unidades fisicas, en el orden de CANALES."""
    df = pd.read_csv(str(ROOT / "data" / "PMU_AlexyDonald2.csv"))
    df.columns = df.columns.str.strip()
    assert list(df.columns[1:21]) == CANALES, "el orden de columnas no coincide con CANALES"
    return df[CANALES].values.astype(np.float64)


def minmax_timegan(x):
    mn = x.min(0)
    mx = x.max(0)
    return (x - mn) / (mx - mn + 1e-7), mn, mx


def normalizar(fis, mn, mx):
    """Unidades fisicas -> escala del TimeGAN (sin recortar)."""
    return (fis - mn) / (mx - mn + 1e-7)


def regiones():
    """(regiones_entrenamiento, regiones_prueba) como listas de (inicio, fin) inclusivos de MUESTRAS."""
    prueba = sorted(BLOQUES_PRUEBA)
    entren = []
    ini = 0
    for a, b in prueba:
        fin = a - HUECO - 1
        if fin >= ini:
            entren.append((ini, fin))
        ini = b + HUECO + 1
    if ini <= N_MUESTRAS - 1:
        entren.append((ini, N_MUESTRAS - 1))
    return entren, prueba


def _inicios(regs):
    s = []
    for a, b in regs:
        # ultima ventana: empieza en b-47, pero el TimeGAN solo llega a N-48 (range(len - seq_len))
        s.extend(range(a, min(b - VENT + 1, N_MUESTRAS - VENT - 1) + 1))
    return np.array(s, dtype=int)


def inicios_ventanas():
    """(inicios_entrenamiento, inicios_prueba) de ventanas."""
    en, pr = regiones()
    se, sp = _inicios(en), _inicios(pr)
    # comprobaciones: sin muestras compartidas, ventanas dentro de la serie
    mue = lambda s: set((s[:, None] + np.arange(VENT)[None, :]).ravel().tolist())
    assert not (mue(se) & mue(sp)), "ventanas de entrenamiento y prueba comparten muestras"
    assert se.max() <= N_MUESTRAS - VENT - 1 and sp.max() <= N_MUESTRAS - VENT - 1
    return se, sp


def ventanas(x, inicios):
    idx = inicios[:, None] + np.arange(VENT)[None, :]
    return x[idx]  # (n, 48, 20)


def resumen():
    en, pr = regiones()
    se, sp = inicios_ventanas()
    out = ["regiones de entrenamiento (muestras): %s" % en, "regiones de prueba (muestras): %s" % pr,
           "ventanas de entrenamiento: %d  de prueba: %d  (total de la serie: %d)" % (len(se), len(sp), N_MUESTRAS - VENT)]
    for nombre, regs in (("entrenamiento", en), ("prueba", pr)):
        ini = _inicios(regs)
        out.append("  %s: n ventanas por region %s" % (nombre, [len(_inicios([r])) for r in regs]) +
                   ", inicios min/max %d/%d" % (ini.min(), ini.max()))
    return "\n".join(out)


if __name__ == "__main__":
    print(resumen())
