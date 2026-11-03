#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
prueba_acople.py -- Pruebas SIN ENTRENAR del modo acoplado (--grupo) de pmu_pipeline.py (semana 12).
  a) ida y vuelta con datos reales: min-max, ventanas concatenadas (147), DFT, estandarizacion del espectro, su inversa,
     DFT inversa, corte en 3 trozos, recorte a 48, desnormalizacion. Debe dar el original.
  b) formas de todos los arreglos intermedios.
  c) espectro de las ventanas concatenadas (d = 147) frente al de un solo canal (d = 49): fft_std por componente,
     componentes con desviacion casi cero (y si se activa el piso eps de FourierFlowSafe), fraccion de energia en la mitad
     alta de las frecuencias y tamano de los saltos en las uniones.
Reutiliza las funciones de pmu_pipeline.py (ventanas_grupo, trozos_grupo, preparar_normalizacion, cargar_csv) y DFT del repo.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experimentos"))
import pmu_pipeline as pp  # noqa: E402
from fourier.transforms import DFT  # noqa: E402
import torch  # noqa: E402

EPS_FF = 1e-6   # piso de FourierFlowSafe.fit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grupo", default="BUS10Va,BUS10Vb,BUS10Vc")
    ap.add_argument("--paso", type=int, default=5)
    a = ap.parse_args()
    grupo = a.grupo.split(",")
    g, V, R = len(grupo), pp.VENTANA, pp.RECORTE
    d = V * g
    datos = pp.cargar_csv(str(ROOT / "data" / "PMU_AlexyDonald2.csv"), grupo)   # (T, g) fisico
    cfg = {"norm": "minmax"}
    cols, invs = [], []
    for j in range(g):
        xj, inv, _ = pp.preparar_normalizacion(datos[:, j], cfg)
        cols.append(xj)
        invs.append(inv)
    xn = np.stack(cols, axis=1)
    rango = datos.max(axis=0) - datos.min(axis=0)
    print("== b) Formas ==")
    print("datos fisicos            ", datos.shape)
    print("normalizados (T, g)      ", xn.shape, " min %.3f max %.3f" % (xn.min(), xn.max()))
    X = pp.ventanas_grupo(xn, a.paso).astype(np.float32)
    print("ventanas concatenadas    ", X.shape, " (n, 49*g = %d)" % d)

    dft = DFT(N_fft=d)
    Xt = torch.from_numpy(X)
    esp = dft(Xt)[0]
    print("espectro DFT (n, 2, k)   ", tuple(esp.shape), " k = N//2+1 =", dft.crop_size)
    mu, sd = esp.mean(dim=0), torch.clamp(esp.std(dim=0), min=EPS_FF)
    est = ((esp - mu) / sd).view(-1, d + 1)
    print("estandarizado (n, d+1)   ", tuple(est.shape))
    rec = (est * sd.view(-1, d + 1) + mu.view(-1, d + 1))
    ifft = dft.inverse(rec).numpy()
    print("DFT inversa (n, d)       ", ifft.shape)
    tr = pp.trozos_grupo(ifft, g)
    print("trozos recortados (n,48,g)", tr.shape)
    fis = np.stack([invs[j](tr[:, :, j].astype(np.float64)) for j in range(g)], axis=-1)
    print("desnormalizado (n,48,g)  ", fis.shape)

    print("\n== a) Ida y vuelta (datos reales) ==")
    inicios = np.arange(0, len(xn) - V + 1, a.paso)
    orig = np.stack([datos[i:i + R] for i in inicios])               # (n, 48, g) fisico
    err = np.abs(fis - orig)
    print("n ventanas:", len(orig), "| forma original", orig.shape, "| salida", fis.shape)
    for j, c in enumerate(grupo):
        print("  %-8s error max abs %.3e (unidades fisicas) | / rango del canal %.3e" % (
            c, err[:, :, j].max(), err[:, :, j].max() / rango[j]))
    print("  error maximo relativo al rango (peor canal): %.3e" % max(err[:, :, j].max() / rango[j] for j in range(g)))
    # solo DFT (sin estandarizar), y control float32: ruido de redondeo esperado
    ifft0 = dft.inverse(esp).numpy()
    print("  solo DFT->DFT inversa, max |dif| en [0,1]: %.3e (float32: eps = 1.2e-7)" % np.abs(ifft0 - X).max())
    print("  PASA" if max(err[:, :, j].max() / rango[j] for j in range(g)) < 1e-5 else "  FALLA", "(umbral 1e-5 del rango)")

    print("\n== c) Espectro: d = %d frente a un solo canal (d = %d) ==" % (d, V))
    def resumen(Xw, etiqueta):
        dd = Xw.shape[1]
        e = DFT(N_fft=dd)(torch.from_numpy(Xw))[0]                    # (n, 2, k)
        s = e.std(dim=0).numpy()                                      # (2, k)
        k = e.shape[2]
        frec = np.arange(-(dd // 2), 1)                               # frecuencias (bins) de las k componentes: -(d//2)..0
        p = (e.numpy() ** 2)
        pm = p.mean(axis=0).sum(axis=0)                               # (k,) potencia media por frecuencia (Re^2+Im^2)
        mitad = np.abs(frec) > (dd // 2) / 2.0
        sin_dc = np.abs(frec) > 0
        # sin DC y sin la media: potencia de la parte fluctuante
        pf = e.numpy().var(axis=0).sum(axis=0)
        print("%s | d = %d, k = %d, componentes (Re+Im) = %d" % (etiqueta, dd, k, 2 * k))
        print("   fft_std: min %.3e | p5 %.3e | mediana %.3e | max %.3e" % (
            s.min(), np.percentile(s, 5), np.median(s), s.max()))
        for umbral, nom in ((EPS_FF, "< eps=1e-6 (activa el piso de FourierFlowSafe)"), (1e-4, "< 1e-4"),
                            (1e-3 * s.max(), "< 1e-3 del maximo")):
            print("   componentes con std %-46s: %d de %d" % (nom, int((s < umbral).sum()), s.size))
        print("   energia (momento 2 con media) por encima de la mitad de las frecuencias: %.4f %%" % (
            100 * pm[mitad].sum() / pm.sum()))
        print("   energia fluctuante (varianza, sin media) por encima de la mitad:        %.4f %%" % (
            100 * pf[mitad].sum() / pf.sum()))
        return s, pf, frec

    resumen(X[:, :V], "Un canal (%s)" % grupo[0])
    s147, pf147, frec147 = resumen(X, "Concatenado (%s)" % "+".join(grupo))

    print("\n   Saltos en las uniones (normalizado [0,1]):")
    dif_int = np.abs(np.diff(X.reshape(len(X), g, V), axis=2)).mean()
    sal = [np.abs(X[:, (j + 1) * V] - X[:, (j + 1) * V - 1]) for j in range(g - 1)]
    for j, s_ in enumerate(sal):
        print("   union %d->%d: salto medio %.4f, p95 %.4f | |diferencia entre muestras vecinas| media dentro de un canal %.4f"
              % (j, j + 1, s_.mean(), np.percentile(s_, 95), dif_int))
    print("   cociente salto medio / diferencia interna media: %s" % ", ".join("%.1f" % (s_.mean() / dif_int) for s_ in sal))


if __name__ == "__main__":
    main()
