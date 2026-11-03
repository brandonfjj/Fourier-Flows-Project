#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
pmu_pipeline.py -- Pipeline Fourier Flows para los 20 canales PMU (un flujo por canal).

Para cada canal:
  1. Ventanas de 49 muestras (paso --paso), min-max sobre TODO el canal (se guardan min y max).
  2. Entrenamiento de FourierFlowSafe (lr 1e-4, guardia contra NaN con reintento a lr/2).
  3. Muestreo, recorte 49 -> 48 y desnormalizacion con el min/max guardado.
Salida: arreglo (N, 48, 20) en un .npz, mas un .json con semilla y configuracion.

Procesos paralelos: un canal por proceso, 1 hilo por proceso (el modelo es pequeno).
Cada canal terminado se guarda aparte (checkpoint, con su propia metadata); con --reanudar se
omiten los que ya existen con la MISMA configuracion. Un canal que falla no tumba a los demas.
La semilla de cada canal es semilla_base*1000 + indice GLOBAL del canal (CANALES.index).

SUPUESTOS NO VERIFICADOS (no vi ff48_prueba.py ni ff_safe.py; revisar en entrenar_canal):
  - from ff_safe import FourierFlowSafe  (ff_safe.py importable desde la raiz del repo)
  - FourierFlowSafe(hidden, fft_size, n_flows, normalize=True)
  - .fit(X, epochs=, batch_size=, learning_rate=, display_step=)
  - .sample(n) devuelve (n, 49), tensor o ndarray
  - X en float32 (igualar con ff48_prueba.py)
El CSV y los .npz/.json generados derivan de datos confidenciales: no van a git (results/).

OPCIONES DE LOS RETOS (2026-10-18). Con sus valores por defecto el resultado es identico bit a bit al anterior:
  --norm minmax|margen|zscore  (minmax)  margen lleva [min, max] a [m, 1-m] con --margen m (0.1)
  --gamma G       (0.999)  decaimiento de la tasa por paso; 1.0 = tasa constante
  --guardar-en a,b,...     ademas del final, guarda modelo y ventanas en esas epocas (pmu_sintetico_e<a>.npz).
                           El decaimiento es por paso y no depende de --epocas: el punto a de una corrida
                           larga es identico al final de una corrida de a epocas (verificado en la prueba de humo).
  --valid-bloque           reserva el ultimo 15 % de la serie (con un hueco de 47 muestras) y registra la perdida
                           de entrenamiento y de ese bloque en cada punto guardado. El min-max sigue siendo de
                           todo el canal (para que "fuera de rango" sea el mismo).
  --display N     (0 = epocas/5)  cada cuantos pasos se escribe la perdida en fit_*.log
  --prueba-normalizacion   prueba de ida y vuelta de las tres normalizaciones con los datos reales y sale

SALIDA Y PESOS (2026-10-25):
  --n_muestras N  (19953)  ventanas sinteticas por canal. 19953 = 20001 - 48 = las ventanas de 48 con paso 1 que usa el
                           TimeGAN. Con 0 salen tantas como ventanas de entrenamiento (3991 con paso 5: las semillas 1 y 2
                           de la candidata salieron asi por no pasar --n_muestras). Al inicio se imprime n_muestras y la
                           forma esperada de la salida.
  --guardar-pesos          (apagado) guarda por canal canal_<i>_<nombre>.pt con el state_dict FINAL, los puntos de
                           --guardar-en y todo lo que hace falta para volver a muestrear sin reentrenar: fft_mean y
                           fft_std (atributos de fit(), NO estan en el state_dict), d, k, hidden, n_flows, el estado del
                           generador aleatorio tras crear el modelo, min/max y parametros de normalizacion. No cambia
                           la salida ni la firma; con --reanudar los canales omitidos no se vuelven a guardar.
"""
import argparse
import contextlib
import copy
import csv
import json
import multiprocessing as mp
import os
import platform
import re
import sys
import time
import traceback

import numpy as np

CANALES = [
    "BUS10Va", "BUS10Vb", "BUS10Vc",
    "BUS14Va", "BUS14Vb", "BUS14Vc",
    "L2Ia_FLT", "L2Ib_FLT", "L2Ic_FLT", "L2In_FLT",
    "L2Va_FLT", "L2Vb_FLT", "L2Vc_FLT",
    "L4Ia_FLT", "L4Ib_FLT", "L4Ic_FLT", "L4In_FLT",
    "L4Va_FLT", "L4Vb_FLT", "L4Vc_FLT",
]
VENTANA = 49   # longitud impar requerida por el modelo
RECORTE = 48   # longitud final comparable con el TimeGAN
CLAVES_FIRMA = ("semilla", "epocas", "lr", "paso", "hidden", "n_flows", "n_muestras")
# Opciones nuevas: entran en la firma solo si no tienen su valor por defecto (las corridas viejas siguen valiendo)
DEFECTOS_EXTRA = {"norm": "minmax", "margen": 0.1, "gamma": 0.999, "guardar_en": [], "valid_bloque": False,
                  "grupo": "", "grupo_modo": "concat"}
FRACCION_VALID = 0.15
HUECO_VALID = VENTANA - 2  # 47 muestras entre el ultimo dato de entrenamiento y el primero de validacion


def cargar_csv(ruta, canales):
    """Lee solo las columnas pedidas; limpia espacios en los encabezados."""
    with open(ruta, "r", newline="", encoding="utf-8") as f:
        primera = f.readline()
        delim = ";" if primera.count(";") > primera.count(",") else ","
        f.seek(0)
        lector = csv.reader(f, delimiter=delim)
        enc = [c.strip() for c in next(lector)]
        faltan = [c for c in canales if c not in enc]
        if faltan:
            raise ValueError("Columnas ausentes en el CSV: %s" % faltan)
        idx = [enc.index(c) for c in canales]
        filas = [[float(fila[i]) for i in idx] for fila in lector if fila]
    datos = np.asarray(filas, dtype=np.float64)
    if not np.isfinite(datos).all():
        raise ValueError("El CSV contiene valores no finitos.")
    return datos  # (filas, canales)


def hacer_ventanas(serie, paso):
    inicios = np.arange(0, len(serie) - VENTANA + 1, paso)
    return np.stack([serie[i:i + VENTANA] for i in inicios])  # (n, 49)


N_MUESTRAS_TIMEGAN = 19953   # 20001 - 48: ventanas de 48 con paso 1 del TimeGAN (range(len - seq_len))


def ruta_checkpoint(dir_tmp, indice, nombre):
    return os.path.join(dir_tmp, "canal_%02d_%s.npz" % (indice, nombre))


def ruta_pesos(dir_tmp, indice, nombre):
    return os.path.join(dir_tmp, "canal_%02d_%s.pt" % (indice, nombre))


def n_ventanas_entrenamiento(n_filas, paso, valid_bloque):
    """Numero de ventanas de entrenamiento de un canal (mismo calculo que entrenar_canal)."""
    n = n_filas
    if valid_bloque:
        n = n_filas - int(round(FRACCION_VALID * n_filas)) - HUECO_VALID
    return len(range(0, n - VENTANA + 1, paso))


def firma_de(cfg):
    f = {k: cfg[k] for k in CLAVES_FIRMA}
    f.update({k: cfg[k] for k, v in DEFECTOS_EXTRA.items() if cfg.get(k, v) != v})
    return f


def preparar_normalizacion(serie, cfg):
    """Devuelve (serie normalizada, funcion inversa, parametros). minmax conserva las expresiones originales."""
    mn, mx = float(serie.min()), float(serie.max())
    if mx - mn <= 0:
        raise ValueError("Canal constante: min-max indefinido.")
    norm = cfg.get("norm", "minmax")
    if norm == "minmax":
        return (serie - mn) / (mx - mn), lambda s: s * (mx - mn) + mn, {}
    if norm == "margen":
        m = cfg["margen"]
        return (m + (1 - 2 * m) * (serie - mn) / (mx - mn),
                lambda s: (s - m) / (1 - 2 * m) * (mx - mn) + mn, {"margen": m})
    if norm == "zscore":
        mu, sd = float(serie.mean()), float(serie.std())
        return (serie - mu) / sd, lambda s: s * sd + mu, {"media": mu, "desv": sd}
    raise ValueError("Normalizacion desconocida: %s" % norm)


def prueba_ida_vuelta(datos, canales, margen):
    """Normaliza y desnormaliza los datos reales con cada opcion; error maximo relativo al rango del canal."""
    ok = True
    print("%-8s %-10s %14s %14s %14s" % ("norm", "peor canal", "max|err|/rango", "min normaliz.", "max normaliz."))
    for norm in ("minmax", "margen", "zscore"):
        peor, nom, lo, hi = -1.0, "", np.inf, -np.inf
        for j, c in enumerate(canales):
            x = datos[:, j]
            xn, inv, _ = preparar_normalizacion(x, {"norm": norm, "margen": margen})
            e = float(np.max(np.abs(inv(xn) - x)) / (x.max() - x.min()))
            lo, hi = min(lo, xn.min()), max(hi, xn.max())
            if e > peor:
                peor, nom = e, c
        ok = ok and peor < 1e-9
        print("%-8s %-10s %14.3e %14.4f %14.4f" % (norm, nom, peor, lo, hi))
    print("Ida y vuelta (error < 1e-9 del rango):", "OK" if ok else "FALLA")
    return ok


def perdida_de(modelo, X):
    """Perdida media (la misma de fit()) sobre un conjunto de ventanas, sin gradiente."""
    import torch
    with torch.no_grad():
        _, log_pz, log_jacob = modelo(torch.from_numpy(X).float())
        return float((-log_pz - log_jacob).mean())


def leer_meta(ruta):
    z = np.load(ruta)
    return json.loads(str(z["meta"]))


def checkpoint_vigente(ruta, firma):
    """True si el checkpoint existe y se hizo con la misma configuracion."""
    if not os.path.exists(ruta):
        return False
    try:
        return leer_meta(ruta)["firma"] == firma
    except Exception:
        return False


def perdidas_de_log(ruta):
    """Valores 'loss: x' del log de fit() de un canal, en orden (el ultimo intento al final)."""
    vals = []
    with open(ruta) as f:
        for linea in f:
            m = re.search(r"loss:\s*(\S+)", linea)
            if m:
                try:
                    vals.append(float(m.group(1)))
                except ValueError:
                    pass
    return vals


def entrenar_canal(args):
    """Corre en un proceso hijo. Nunca lanza: devuelve un dict con ok True/False."""
    indice, nombre, serie, cfg = args
    try:
        import torch
        torch.set_num_threads(1)
        sys.path.insert(0, cfg["raiz_repo"])
        from ff_safe import FourierFlowSafe  # SUPUESTO: ver cabecera

        t0 = time.time()
        mn, mx = float(serie.min()), float(serie.max())
        if mx - mn <= 0:
            raise ValueError("Canal %s constante: min-max indefinido." % nombre)
        xn, desnormalizar, params_norm = preparar_normalizacion(serie, cfg)
        Xva = None
        if cfg.get("valid_bloque"):
            corte = len(serie) - int(round(FRACCION_VALID * len(serie)))  # primera muestra de validacion
            Xva = hacer_ventanas(xn[corte:], 1).astype(np.float32)
            xn = xn[:corte - HUECO_VALID]
        X = hacer_ventanas(xn, cfg["paso"]).astype(np.float32)
        n_out = cfg["n_muestras"] or len(X)
        epocas = cfg["epocas"]
        puntos = sorted(set(cfg.get("guardar_en", [])) | ({epocas} if Xva is not None else set()))

        semilla = cfg["semilla"] * 1000 + indice
        lr = cfg["lr"]
        sint = None
        intentos = 0
        ruta_log = os.path.join(cfg["dir_tmp"], "fit_%02d_%s.log" % (indice, nombre))
        open(ruta_log, "w").close()
        for intentos in range(1, cfg["max_reintentos"] + 2):
            np.random.seed(semilla)
            torch.manual_seed(semilla)
            modelo = FourierFlowSafe(hidden=cfg["hidden"], fft_size=VENTANA,
                                     n_flows=cfg["n_flows"], normalize=True)
            rng_tras_init = torch.get_rng_state()   # fit() no usa numeros aleatorios: el muestreo parte de aqui
            estados, registro = {}, []

            def al_paso(k):
                if k in puntos:
                    registro.append({"epoca": k, "perdida_entren": perdida_de(modelo, X),
                                     "perdida_valid": perdida_de(modelo, Xva) if Xva is not None else None})
                    if k != epocas:
                        estados[k] = copy.deepcopy(modelo.state_dict())

            # La salida de fit() va a un log por canal (en el log general salian sin nombre)
            with open(ruta_log, "a", buffering=1) as flog:
                flog.write("# canal=%s intento=%d lr=%g semilla=%d\n" % (nombre, intentos, lr, semilla))
                with contextlib.redirect_stdout(flog):
                    perdidas_fit = modelo.fit(X, epochs=epocas, batch_size=len(X),
                                              learning_rate=lr, display_step=cfg.get("display") or max(epocas // 5, 1),
                                              gamma=cfg.get("gamma", 0.999), al_paso=al_paso if puntos else None)
            s = modelo.sample(n_out)
            s = s.detach().cpu().numpy() if hasattr(s, "detach") else np.asarray(s)
            if np.isfinite(s).all():
                sint = s
                break
            lr = lr / 2.0  # guardia contra NaN: reintento mas conservador
        if sint is None:
            return {"indice": indice, "nombre": nombre, "ok": False, "lr_usado": lr,
                    "intentos": intentos, "error": "NaN tras todos los reintentos"}

        if cfg.get("guardar_pesos"):   # ANTES de load_state_dict de los puntos intermedios (cambia los pesos)
            torch.save({"state_dict": modelo.state_dict(),
                        "state_dict_puntos": dict(estados),
                        "fft_mean": modelo.fft_mean, "fft_std": modelo.fft_std, "d": modelo.d, "k": modelo.k,
                        "hidden": cfg["hidden"], "n_flows": cfg["n_flows"], "fft_size": VENTANA, "normalize": True,
                        "rng_tras_init": rng_tras_init, "semilla_canal": semilla, "lr_usado": lr,
                        "epocas": epocas, "min": mn, "max": mx, "norm": cfg.get("norm", "minmax"),
                        "params_norm": params_norm},
                       ruta_pesos(cfg["dir_tmp"], indice, nombre))

        sint = sint[:, :RECORTE].astype(np.float64)
        desnorm = desnormalizar(sint)
        extra = {}
        for k in sorted(estados):        # puntos intermedios: mismo estado aleatorio que una corrida de k epocas
            modelo.load_state_dict(estados[k])
            torch.set_rng_state(rng_tras_init)
            s = modelo.sample(n_out)
            s = s.detach().cpu().numpy() if hasattr(s, "detach") else np.asarray(s)
            extra["sintetico_e%d" % k] = desnormalizar(s[:, :RECORTE].astype(np.float64))
        if puntos or cfg.get("display"):
            extra["perdidas"] = np.asarray(perdidas_fit, dtype=np.float64)
        perdidas = perdidas_de_log(ruta_log)
        meta = {"firma": firma_de(cfg), "indice": indice, "nombre": nombre,
                "min": mn, "max": mx, "lr_usado": lr, "intentos": intentos,
                "perdida_inicial": perdidas[0] if perdidas else None,
                "perdida_final": perdidas[-1] if perdidas else None,
                "log_fit": os.path.basename(ruta_log),
                "semilla_canal": semilla, "n_ventanas_entrenamiento": int(len(X)),
                "n_ventanas_sinteticas": int(len(sint)),
                "segundos": round(time.time() - t0, 1)}
        if params_norm or puntos:
            meta.update({"params_norm": params_norm, "registro_puntos": registro,
                         "no_finitos_por_punto": {k: int(np.sum(~np.isfinite(v))) for k, v in extra.items()
                                                  if k.startswith("sintetico_e")},
                         "n_ventanas_validacion": int(len(Xva)) if Xva is not None else 0})
        np.savez(ruta_checkpoint(cfg["dir_tmp"], indice, nombre),
                 sintetico=desnorm, min=mn, max=mx, meta=json.dumps(meta), **extra)
        meta["ok"] = True
        return meta
    except Exception:
        return {"indice": indice, "nombre": nombre, "ok": False, "lr_usado": cfg["lr"],
                "intentos": 0, "error": traceback.format_exc(limit=3)}


def semilla_grupo(semilla_base, grupo):
    """Regla documentada: semilla_base*1000 + 100 + indice global del primer canal del grupo."""
    return semilla_base * 1000 + 100 + CANALES.index(grupo[0])


def ruta_checkpoint_grupo(dir_tmp, grupo):
    return os.path.join(dir_tmp, "grupo_%s.npz" % "_".join(grupo))


def ruta_pesos_grupo(dir_tmp, grupo):
    return os.path.join(dir_tmp, "grupo_%s.pt" % "_".join(grupo))


def ventanas_grupo(xn, paso):
    """xn: (T, g) normalizado -> (n, 49*g). Mismo inicio en los g canales; cada fila = canal 0 | canal 1 | ..."""
    inicios = np.arange(0, len(xn) - VENTANA + 1, paso)
    return np.stack([xn[i:i + VENTANA].T.reshape(-1) for i in inicios])


def trozos_grupo(s, g):
    """(n, 49*g) -> (n, 48, g): corta en g trozos de 49 y recorta cada uno a 48 (la misma muestra que el modo por canal)."""
    return np.stack([s[:, j * VENTANA:j * VENTANA + RECORTE] for j in range(g)], axis=-1)


def entrenar_grupo(args):
    """Version acoplada de entrenar_canal: un flujo para todo el grupo. Nunca lanza."""
    nombres, series, cfg = args    # series: (T, g)
    try:
        import torch
        torch.set_num_threads(cfg.get("hilos", 1))
        sys.path.insert(0, cfg["raiz_repo"])
        from ff_safe import FourierFlowSafe
        from ff_fase import FourierFlowFase

        t0 = time.time()
        g = len(nombres)
        d = VENTANA * g
        modo = cfg.get("grupo_modo", "concat")
        mns = [float(series[:, j].min()) for j in range(g)]
        mxs = [float(series[:, j].max()) for j in range(g)]
        cols, invs, params_norm = [], [], {}
        for j, nom in enumerate(nombres):
            xj, inv, pj = preparar_normalizacion(series[:, j], cfg)
            cols.append(xj)
            invs.append(inv)
            if pj:
                params_norm[nom] = pj
        xn = np.stack(cols, axis=1)
        Xva = None
        if cfg.get("valid_bloque"):
            corte = len(xn) - int(round(FRACCION_VALID * len(xn)))
            Xva = ventanas_grupo(xn[corte:], 1).astype(np.float32)
            xn = xn[:corte - HUECO_VALID]
        X = ventanas_grupo(xn, cfg["paso"]).astype(np.float32)
        n_out = cfg["n_muestras"] or len(X)
        epocas = cfg["epocas"]
        puntos = sorted(set(cfg.get("guardar_en", [])) | ({epocas} if Xva is not None else set()))

        semilla = semilla_grupo(cfg["semilla"], nombres)
        lr = cfg["lr"]
        sint = None
        intentos = 0
        ruta_log = os.path.join(cfg["dir_tmp"], "fit_grupo.log")
        open(ruta_log, "w").close()
        for intentos in range(1, cfg["max_reintentos"] + 2):
            np.random.seed(semilla)
            torch.manual_seed(semilla)
            if modo == "dft_fase":   # una DFT de 49 por fase, vector [Re_a,Re_b,Re_c | Im_a,Im_b,Im_c]
                modelo = FourierFlowFase(hidden=cfg["hidden"], g=g, n_flows=cfg["n_flows"], n=VENTANA, normalize=True)
            else:                    # concat: una DFT de 49*g sobre las fases concatenadas
                modelo = FourierFlowSafe(hidden=cfg["hidden"], fft_size=d, n_flows=cfg["n_flows"], normalize=True)
            rng_tras_init = torch.get_rng_state()
            estados, registro = {}, []

            def al_paso(k):
                if k in puntos:
                    registro.append({"epoca": k, "perdida_entren": perdida_de(modelo, X),
                                     "perdida_valid": perdida_de(modelo, Xva) if Xva is not None else None})
                    if k != epocas:
                        estados[k] = copy.deepcopy(modelo.state_dict())

            with open(ruta_log, "a", buffering=1) as flog:
                flog.write("# grupo=%s%s d=%d intento=%d lr=%g semilla=%d\n" % (
                    ",".join(nombres), "" if modo == "concat" else " modo=" + modo, d, intentos, lr, semilla))
                with contextlib.redirect_stdout(flog):
                    perdidas_fit = modelo.fit(X, epochs=epocas, batch_size=len(X),
                                              learning_rate=lr, display_step=cfg.get("display") or max(epocas // 5, 1),
                                              gamma=cfg.get("gamma", 0.999), al_paso=al_paso if puntos else None)
            s = modelo.sample(n_out)
            s = s.detach().cpu().numpy() if hasattr(s, "detach") else np.asarray(s)
            if np.isfinite(s).all():
                sint = s
                break
            lr = lr / 2.0
        if sint is None:
            return {"nombre": "+".join(nombres), "ok": False, "lr_usado": lr, "intentos": intentos,
                    "error": "NaN tras todos los reintentos"}

        if cfg.get("guardar_pesos"):
            torch.save({"state_dict": modelo.state_dict(), "state_dict_puntos": dict(estados),
                        "fft_mean": modelo.fft_mean, "fft_std": modelo.fft_std, "d": modelo.d, "k": modelo.k,
                        "hidden": cfg["hidden"], "n_flows": cfg["n_flows"], "fft_size": d, "normalize": True,
                        "grupo_modo": modo,
                        "rng_tras_init": rng_tras_init, "semilla_grupo": semilla, "lr_usado": lr,
                        "epocas": epocas, "grupo": list(nombres), "min": mns, "max": mxs,
                        "norm": cfg.get("norm", "minmax"), "params_norm": params_norm},
                       ruta_pesos_grupo(cfg["dir_tmp"], nombres))

        def a_fisico(s_):
            t = trozos_grupo(s_.astype(np.float64), g)
            return np.stack([invs[j](t[:, :, j]) for j in range(g)], axis=-1)

        desnorm = a_fisico(sint)
        extra = {}
        for k in sorted(estados):
            modelo.load_state_dict(estados[k])
            torch.set_rng_state(rng_tras_init)
            s = modelo.sample(n_out)
            s = s.detach().cpu().numpy() if hasattr(s, "detach") else np.asarray(s)
            extra["sintetico_e%d" % k] = a_fisico(s)
        if puntos or cfg.get("display"):
            extra["perdidas"] = np.asarray(perdidas_fit, dtype=np.float64)
        perdidas = perdidas_de_log(ruta_log)
        meta = {"firma": firma_de(cfg), "modo": "acoplado", "grupo_modo": modo, "grupo": list(nombres), "d": d,
                "nombre": "+".join(nombres), "min": mns, "max": mxs, "lr_usado": lr, "intentos": intentos,
                "perdida_inicial": perdidas[0] if perdidas else None,
                "perdida_final": perdidas[-1] if perdidas else None,
                "log_fit": os.path.basename(ruta_log), "semilla_grupo": semilla,
                "n_ventanas_entrenamiento": int(len(X)), "n_ventanas_sinteticas": int(len(sint)),
                "forma_sin_recortar": list(sint.shape), "segundos": round(time.time() - t0, 1),
                "hilos": cfg.get("hilos", 1)}
        if params_norm or puntos:
            meta.update({"params_norm": params_norm, "registro_puntos": registro,
                         "no_finitos_por_punto": {k: int(np.sum(~np.isfinite(v))) for k, v in extra.items()
                                                  if k.startswith("sintetico_e")},
                         "n_ventanas_validacion": int(len(Xva)) if Xva is not None else 0})
        np.savez(ruta_checkpoint_grupo(cfg["dir_tmp"], nombres),
                 sintetico=desnorm, min=np.array(mns), max=np.array(mxs), meta=json.dumps(meta), **extra)
        meta["ok"] = True
        return meta
    except Exception:
        return {"nombre": "+".join(nombres), "ok": False, "lr_usado": cfg["lr"], "intentos": 0,
                "error": traceback.format_exc(limit=3)}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default="data/PMU_AlexyDonald2.csv")
    p.add_argument("--salida",
                   help="Ruta .npz, p. ej. results/runs/<id>/pmu_sintetico.npz (obligatoria, sin valor por defecto)")
    p.add_argument("--semilla", type=int, default=0)
    p.add_argument("--epocas", type=int, default=2000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--paso", type=int, default=5)
    p.add_argument("--hidden", type=int, default=200)
    p.add_argument("--n_flows", type=int, default=3)
    p.add_argument("--n_muestras", type=int, default=N_MUESTRAS_TIMEGAN,
                   help="Ventanas sinteticas por canal (por defecto 19953 = ventanas del TimeGAN; "
                        "0 = igual que las reales de entrenamiento)")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--max_reintentos", type=int, default=2)
    p.add_argument("--canales", default="", help="Subconjunto separado por comas (para pruebas)")
    p.add_argument("--reanudar", action="store_true")
    p.add_argument("--norm", choices=("minmax", "margen", "zscore"), default="minmax")
    p.add_argument("--margen", type=float, default=0.1, help="Solo con --norm margen: [min, max] -> [m, 1-m]")
    p.add_argument("--gamma", type=float, default=0.999, help="Decaimiento de la tasa por paso (1.0 = constante)")
    p.add_argument("--guardar-en", dest="guardar_en", default="",
                   help="Epocas intermedias separadas por comas (p. ej. 2000,4000); la final siempre se guarda")
    p.add_argument("--valid-bloque", dest="valid_bloque", action="store_true",
                   help="Reserva el ultimo 15 %% (hueco de 47) y registra su perdida en cada punto")
    p.add_argument("--display", type=int, default=0, help="Paso del registro de perdida (0 = epocas/5)")
    p.add_argument("--guardar-pesos", dest="guardar_pesos", action="store_true",
                   help="Guarda por canal un .pt con pesos y estadisticos para volver a muestrear sin reentrenar")
    p.add_argument("--grupo", default="",
                   help="Modo acoplado: canales del grupo separados por comas (numero impar), un solo flujo de d = 49*g")
    p.add_argument("--grupo-modo", dest="grupo_modo", choices=("concat", "dft_fase"), default="concat",
                   help="Solo con --grupo: concat = una DFT de 49*g; dft_fase = una DFT de 49 por fase")
    p.add_argument("--hilos", type=int, default=1, help="Hilos de torch/OpenMP por proceso (1 = como antes)")
    p.add_argument("--prueba-normalizacion", dest="prueba_normalizacion", action="store_true",
                   help="Solo prueba ida y vuelta de las normalizaciones con los datos reales")
    a = p.parse_args()
    # Log general por linea (redirigido a archivo quedaba en bloque); no cambia los resultados
    sys.stdout = open(sys.stdout.fileno(), "w", buffering=1, closefd=False)

    grupo = [c.strip() for c in a.grupo.split(",") if c.strip()]
    if grupo and a.canales:
        sys.exit("--grupo y --canales son excluyentes")
    if grupo and (len(grupo) % 2 == 0 or len(set(grupo)) != len(grupo)):
        sys.exit("--grupo: numero impar de canales distintos (d = 49*g debe ser impar)")
    if a.grupo_modo != "concat" and not grupo:
        sys.exit("--grupo-modo solo aplica con --grupo")
    canales = grupo or [c.strip() for c in a.canales.split(",") if c.strip()] or CANALES
    desconocidos = [c for c in canales if c not in CANALES]
    if desconocidos:
        sys.exit("Canales desconocidos: %s" % desconocidos)
    guardar_en = sorted(int(x) for x in a.guardar_en.split(",") if x.strip())
    if any(k <= 0 or k > a.epocas for k in guardar_en):
        sys.exit("--guardar-en: cada punto debe estar entre 1 y --epocas (%d)" % a.epocas)
    guardar_en = [k for k in guardar_en if k != a.epocas]   # el final ya se guarda siempre
    if a.norm == "margen" and not 0 <= a.margen < 0.5:
        sys.exit("--margen debe estar en [0, 0.5)")
    if a.prueba_normalizacion:
        datos = cargar_csv(a.csv, canales)
        sys.exit(0 if prueba_ida_vuelta(datos, canales, a.margen) else 1)
    if not a.salida:
        p.error("falta --salida")

    salida = a.salida
    os.makedirs(os.path.dirname(salida) or ".", exist_ok=True)
    dir_tmp = os.path.splitext(salida)[0] + "_canales"
    os.makedirs(dir_tmp, exist_ok=True)

    # Antes de crear procesos: un hilo por proceso (spawn hereda el entorno)
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = str(a.hilos)

    datos = cargar_csv(a.csv, canales)
    print("CSV: %d filas, %d canales" % datos.shape)
    n_ent = n_ventanas_entrenamiento(datos.shape[0], a.paso, a.valid_bloque)
    n_out = a.n_muestras or n_ent
    print("n_muestras = %d%s | ventanas de entrenamiento por canal = %d | forma esperada de la salida: (%d, %d, %d)" % (
        a.n_muestras, " (0 = igual que las de entrenamiento)" if a.n_muestras == 0 else "", n_ent, n_out, RECORTE,
        len(canales)))
    if n_out != N_MUESTRAS_TIMEGAN:
        print("AVISO: la salida tendra %d ventanas por canal, no las %d del TimeGAN." % (n_out, N_MUESTRAS_TIMEGAN))

    cfg = {"paso": a.paso, "lr": a.lr, "epocas": a.epocas, "hidden": a.hidden,
           "n_flows": a.n_flows, "semilla": a.semilla, "n_muestras": a.n_muestras,
           "max_reintentos": a.max_reintentos, "dir_tmp": dir_tmp,
           "raiz_repo": os.getcwd(), "norm": a.norm, "margen": a.margen, "gamma": a.gamma,
           "guardar_en": guardar_en, "valid_bloque": a.valid_bloque, "display": a.display,
           "guardar_pesos": a.guardar_pesos, "grupo": ",".join(grupo), "hilos": a.hilos,
           "grupo_modo": a.grupo_modo}
    firma = firma_de(cfg)

    tareas = []
    for nombre in ([] if grupo else canales):
        i = CANALES.index(nombre)  # indice GLOBAL: semilla y checkpoint reproducibles
        if a.reanudar and checkpoint_vigente(ruta_checkpoint(dir_tmp, i, nombre), firma):
            print("Omitido (checkpoint vigente):", nombre)
            continue
        tareas.append((i, nombre, datos[:, canales.index(nombre)].copy(), cfg))

    t0 = time.time()
    if grupo:
        print("Modo acoplado (%s): grupo %s, d = %d, semilla del grupo = %d, %d hilo(s)" % (
            a.grupo_modo, grupo, VENTANA * len(grupo), semilla_grupo(a.semilla, grupo), a.hilos))
        if a.reanudar and checkpoint_vigente(ruta_checkpoint_grupo(dir_tmp, grupo), firma):
            print("Omitido (checkpoint vigente):", grupo)
        else:
            series = np.stack([datos[:, canales.index(c)] for c in grupo], axis=1)
            with mp.get_context("spawn").Pool(processes=1) as pool:
                r = pool.apply(entrenar_grupo, ((grupo, series, cfg),))
            if r["ok"]:
                pf = r.get("perdida_final")
                print("[%5.0f s] %-10s ok | lr=%g intentos=%d (%.0f s) | perdida final %s" % (
                    time.time() - t0, r["nombre"], r["lr_usado"], r["intentos"], r["segundos"],
                    "%.3f" % pf if pf is not None else "n/d"))
            else:
                print("[%5.0f s] %-10s FALLO | %s" % (time.time() - t0, r["nombre"], r.get("error", "")))
    elif tareas:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=min(a.workers, len(tareas))) as pool:
            for r in pool.imap_unordered(entrenar_canal, tareas):
                if r["ok"]:
                    pf = r.get("perdida_final")
                    print("[%5.0f s] %-10s ok | lr=%g intentos=%d (%.0f s) | perdida final %s" % (
                        time.time() - t0, r["nombre"], r["lr_usado"], r["intentos"], r["segundos"],
                        "%.3f" % pf if pf is not None else "n/d"))
                else:
                    print("[%5.0f s] %-10s FALLO | %s" % (
                        time.time() - t0, r["nombre"], r.get("error", "")))

    # Ensamblado (N, 48, C), solo con checkpoints de esta configuracion
    partes, mins, maxs, por_canal = [], [], [], {}
    puntos = {k: [] for k in guardar_en}
    if grupo:
        ruta = ruta_checkpoint_grupo(dir_tmp, grupo)
        if not os.path.exists(ruta):
            sys.exit("Falta el grupo (fallo o no se corrio). Reintentar con --reanudar.")
        meta = leer_meta(ruta)
        if meta["firma"] != firma:
            sys.exit("El checkpoint del grupo es de otra configuracion (%s). Borrar %s o cambiar --salida." % (
                meta["firma"], dir_tmp))
        z = np.load(ruta)
        for j, nombre in enumerate(grupo):
            partes.append(z["sintetico"][:, :, j])
            mins.append(float(z["min"][j]))
            maxs.append(float(z["max"][j]))
            por_canal[nombre] = dict(meta, min=mins[-1], max=maxs[-1], compartido_con_el_grupo=True)
        for k in guardar_en:
            puntos[k] = [z["sintetico_e%d" % k][:, :, j] for j in range(len(grupo))]
    else:
        for nombre in canales:
            i = CANALES.index(nombre)
            ruta = ruta_checkpoint(dir_tmp, i, nombre)
            if not os.path.exists(ruta):
                sys.exit("Falta el canal %s (fallo o no se corrio). Reintentar con --reanudar." % nombre)
            meta = leer_meta(ruta)
            if meta["firma"] != firma:
                sys.exit("El checkpoint de %s es de otra configuracion (%s). "
                         "Borrar %s o cambiar --salida." % (nombre, meta["firma"], dir_tmp))
            z = np.load(ruta)
            partes.append(z["sintetico"])
            mins.append(float(z["min"]))
            maxs.append(float(z["max"]))
            por_canal[nombre] = meta
            for k in guardar_en:
                puntos[k].append(z["sintetico_e%d" % k])
    arreglo = np.stack(partes, axis=-1)

    config = {"semilla_base": a.semilla, "semilla_canal": "semilla_base*1000 + indice_global_canal",
              "epocas": a.epocas, "lr_inicial": a.lr, "paso": a.paso, "hidden": a.hidden,
              "n_flows": a.n_flows, "n_muestras": a.n_muestras,
              "ventana_entrenamiento": VENTANA, "recorte": RECORTE,
              "normalizacion": "min-max sobre todo el canal", "flujo_por_canal": not grupo,
              "canales": canales, "forma": list(arreglo.shape), "por_canal": por_canal,
              "python": platform.python_version(), "nproc": os.cpu_count(),
              "tiempo_esta_invocacion_s": round(time.time() - t0, 1)}
    if grupo:
        config.update({"modo": "acoplado", "grupo_modo": a.grupo_modo, "grupo": grupo, "d": VENTANA * len(grupo),
                       "semilla_grupo": semilla_grupo(a.semilla, grupo),
                       "semilla_canal": "no aplica (un flujo para el grupo)",
                       "semilla_grupo_regla": "semilla_base*1000 + 100 + indice_global_primer_canal_del_grupo",
                       "hilos": a.hilos})
    extras = {k: cfg[k] for k, v in DEFECTOS_EXTRA.items() if cfg[k] != v}
    if extras:   # solo si se uso alguna opcion nueva: la salida por defecto queda como antes
        config["opciones_retos"] = extras
        config["normalizacion"] = {"minmax": "min-max sobre todo el canal",
                                   "margen": "min-max sobre todo el canal a [m, 1-m]",
                                   "zscore": "(x - media)/desv sobre todo el canal"}[a.norm]
    salidas = [(salida, arreglo, None)] + [
        (os.path.splitext(salida)[0] + "_e%d.npz" % k, np.stack(v, axis=-1), k) for k, v in sorted(puntos.items())]
    for ruta_s, arr, k in salidas:
        cfg_s = dict(config, forma=list(arr.shape))
        if k is not None:
            cfg_s["epoca_punto"] = k
        np.savez(ruta_s, sintetico=arr, canales=np.array(canales), minimos=np.array(mins),
                 maximos=np.array(maxs), semilla=a.semilla, config=json.dumps(cfg_s))
        with open(os.path.splitext(ruta_s)[0] + ".json", "w") as f:
            json.dump(cfg_s, f, indent=2)
        print("Guardado %s con forma %s" % (ruta_s, arr.shape))


if __name__ == "__main__":
    main()