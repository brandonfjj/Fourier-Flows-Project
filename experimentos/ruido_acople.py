#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ruido_acople.py -- Caracteriza el ruido (temblor) de los sinteticos de los grupos de tension, sin entrenar.
Modelos: candidata por canal (results/runs/candidata_s*), (a) DFT 147 (acople_<grupo>_s*), (b) DFT por fase
(acoplefft_<grupo>_s*) y, con --timegan, las ventanas del TimeGAN (N, 48, 20). Grupos: BUS10, BUS14, L2V, L4V.
Todo en escala minmax (min/max real de cada canal). Real: las 19 954 ventanas de 48 con paso 1.

a) Espectro por componente de la ventana de 48 (rfft, bins k = 0..24, f = k * 20000/48 Hz = k * 416.7 Hz):
   potencia media por bin (media sobre ventanas), cociente sintetico/real por bin y fase. Tres variantes:
   'cruda' (la ventana tal cual), 'sin_recta' (se resta la recta de minimos cuadrados de cada ventana, como la
   distancia log-espectral "sin recta" del proyecto) y 'sin_senoide' (se resta el ajuste a + b cos + c sin a 49.9 Hz:
   queda lo que no es la onda fundamental). Resumen por bandas (sin el bin 0 en las variantes sin recta/senoide):
   baja k = 1-2 (417-833 Hz), media k = 3-12 (1.25-5 kHz), alta k = 13-24 (5.4-10 kHz): media geometrica del
   cociente y fraccion del exceso absoluto de potencia (suma de max(Ps - Pr, 0)) que cae en cada banda.
b) Rugosidad por posicion: media de |segunda diferencia| x[k-1] - 2 x[k] + x[k+1] en cada posicion central
   k = 1..46 (la misma rugosidad del proyecto, sin promediar sobre la ventana), cociente s/r por posicion.
   Tambien |primera diferencia| x[k+1] - x[k] en k = 0..46 (en el CSV; la domina la pendiente de la onda, no el ruido).
   Borde/centro = media de s/r en k = 1, 2, 45, 46 dividida por la media en k = 6..41.
c) Consistencia: correlacion de Pearson entre los perfiles (log10 del cociente sin recta en k = 1..24; s/r por
   posicion dividido por su media) de todos los pares grupo x semilla del mismo modelo, y entre semillas del mismo grupo.
Salidas: --salida (results/acople/ruido/): cociente_espectral.csv, rugosidad_posicion.csv, resumen_ruido.csv,
resumen_ruido.txt; --figs (results/acople/figs_ruido/): F_ruido_espectro.png (cociente sin recta por modelo y grupo),
F_ruido_posicion.png (s/r por posicion), F_ruido_espectro_variantes.png. Aborta si ya hay resultados salvo --sobrescribir.
"""
import argparse
import csv
import itertools
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experimentos"))
import graficas_comparacion as gc  # noqa: E402
import metricas_semillas as ms  # noqa: E402

F = ms.F
GRUPOS_FASES = {"BUS10": ["BUS10Va", "BUS10Vb", "BUS10Vc"], "BUS14": ["BUS14Va", "BUS14Vb", "BUS14Vc"],
                "L2V": ["L2Va_FLT", "L2Vb_FLT", "L2Vc_FLT"], "L4V": ["L4Va_FLT", "L4Vb_FLT", "L4Vc_FLT"]}
RUNS = ROOT / "results" / "runs"
MODELOS = [("cand", "candidata por canal", "candidata_s%d"), ("acop", "(a) DFT 147", "acople_%s_s%d"),
           ("fft", "(b) DFT por fase", "acoplefft_%s_s%d")]
COLOR = {"cand": "#2a78d6", "acop": "#eb6834", "fft": "#1baf7a", "tg": "#8a5cc2"}
ESTILO = {"cand": "-", "acop": "--", "fft": "-", "tg": ":"}
ETIQ = {"cand": "candidata", "acop": "(a) DFT 147", "fft": "(b) DFT por fase", "tg": "TimeGAN"}
FREQ = np.arange(25) * 20000.0 / 48.0
BANDAS = [("baja", 1, 2), ("media", 3, 12), ("alta", 13, 24)]
EPS = 1e-12
_T = np.arange(48) * 5e-5
B_SEN = np.column_stack([np.ones(48), np.cos(2 * np.pi * 49.9 * _T), np.sin(2 * np.pi * 49.9 * _T)])
P_SEN = B_SEN.dot(np.linalg.pinv(B_SEN))      # proyector sobre {1, cos, sin} a 49.9 Hz
BORDE = [0, 1, 44, 45]                        # indices de d2 (posiciones centrales k = 1, 2, 45, 46)
CENTRO = list(range(5, 41))                   # posiciones k = 6..41
_rep = []


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    _rep.append(s)


def variantes(w):
    return {"cruda": w, "sin_recta": F["quitar_recta"](w), "sin_senoide": w - np.einsum("ij,njc->nic", P_SEN, w)}


def potencia(w):
    return (np.abs(np.fft.rfft(w, axis=1)) ** 2).mean(axis=0)          # (25, 3)


def perfiles(w):
    """-> dict variante -> potencia (25, 3); 'd2' (46, 3); 'd1' (47, 3)"""
    out = {v: potencia(x) for v, x in variantes(w).items()}
    out["d2"] = np.abs(w[:, 2:, :] - 2.0 * w[:, 1:-1, :] + w[:, :-2, :]).mean(axis=0)
    out["d1"] = np.abs(w[:, 1:, :] - w[:, :-1, :]).mean(axis=0)
    return out


def extraer(ruta, fases):
    z = np.load(str(ruta))
    nombres = [str(c) for c in z["canales"]]
    return z["sintetico"][:, :, [nombres.index(c) for c in fases]]


def cargar_timegan(ruta, escala, fases, mn, mx):
    z = np.load(str(ruta))
    if z.ndim != 3 or z.shape[1:] != (48, 20):
        sys.exit("--timegan: se esperaba (N, 48, 20), recibido %s" % (z.shape,))
    z = z[:, :, [gc.CANALES.index(c) for c in fases]].astype(np.float64)
    if escala == "01":
        z = z * (mx - mn + 1e-7) + mn
    return z


def corr_pares(perf):
    """perf: lista de vectores -> (min, mediana) de Pearson entre todos los pares."""
    cs = [np.corrcoef(a, b)[0, 1] for a, b in itertools.combinations(perf, 2)]
    return (float(np.min(cs)), float(np.median(cs))) if cs else (np.nan, np.nan)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grupos", default="BUS10,BUS14,L2V,L4V")
    ap.add_argument("--semillas", default="0,1,2")
    ap.add_argument("--timegan", default="")
    ap.add_argument("--escala", default="01", choices=["01", "fisica"])
    ap.add_argument("--salida", default=str(ROOT / "results" / "acople" / "ruido"))
    ap.add_argument("--figs", default=str(ROOT / "results" / "acople" / "figs_ruido"))
    ap.add_argument("--sobrescribir", action="store_true")
    a = ap.parse_args()
    grupos = [g.strip() for g in a.grupos.split(",") if g.strip()]
    semillas = [int(s) for s in a.semillas.split(",")]
    out, figs = Path(a.salida), Path(a.figs)
    if (out / "resumen_ruido.csv").exists() and not a.sobrescribir:
        sys.exit("ya existe %s (usar --sobrescribir)" % (out / "resumen_ruido.csv"))
    out.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    modelos = list(MODELOS) + ([("tg", "TimeGAN", None)] if a.timegan else [])

    datos20, _ = gc.cargar_real(str(ROOT / "data" / "PMU_AlexyDonald2.csv"))
    res = {}        # (grupo, modelo, semilla) -> perfiles; (grupo, 'real', -1) -> perfiles del real
    filas_esp, filas_pos, filas_res = [], [], []
    for g in grupos:
        fases = GRUPOS_FASES[g]
        datos = datos20[:, [gc.CANALES.index(c) for c in fases]]
        mn, mx = datos.min(axis=0), datos.max(axis=0)
        idx48 = np.arange(48)[None, :] + np.arange(len(datos) - 47)[:, None]
        wr_n = gc.normalizar(datos[idx48], mn, mx)
        pr = perfiles(wr_n)
        res[(g, "real", -1)] = pr
        plano = pr["d2"].max(axis=0) / pr["d2"].min(axis=0)
        p("%s %s | real: %d ventanas; |d2| por posicion max/min por fase %s" % (
            g, fases, len(wr_n), ["%.3f" % v for v in plano]))
        for m, _, patron in modelos:
            lista = [(-1, None)] if m == "tg" else [(s, RUNS / (patron % ((s,) if m == "cand" else (g, s))) / "pmu_sintetico.npz")
                                                     for s in semillas]
            for s, ruta in lista:
                if m == "tg":
                    w = cargar_timegan(a.timegan, a.escala, fases, mn, mx)
                elif not ruta.exists():
                    p("  %s %s s%d: falta %s (se omite)" % (g, m, s, ruta))
                    continue
                else:
                    w = extraer(ruta, fases)
                s_n = gc.normalizar(w, mn, mx)
                ps = perfiles(s_n)
                res[(g, m, s)] = ps
                for v in ("cruda", "sin_recta", "sin_senoide"):
                    coc = (ps[v] + EPS) / (pr[v] + EPS)
                    for j, c in enumerate(fases):
                        for k in range(25):
                            filas_esp.append([g, m, s, v, c, k, "%.1f" % FREQ[k], "%.6g" % pr[v][k, j],
                                              "%.6g" % ps[v][k, j], "%.6g" % coc[k, j]])
                for tipo, ks in (("d2", range(1, 47)), ("d1", range(0, 47))):
                    sr = ps[tipo] / pr[tipo]
                    for j, c in enumerate(fases):
                        for i, k in enumerate(ks):
                            filas_pos.append([g, m, s, tipo, c, k, "%.6g" % pr[tipo][i, j], "%.6g" % ps[tipo][i, j],
                                              "%.6g" % sr[i, j]])
                # resumen (promedio de fases)
                fila = {"grupo": g, "modelo": m, "semilla": s, "n_ventanas": len(w)}
                for v in ("cruda", "sin_recta", "sin_senoide"):
                    lc = np.log10((ps[v] + EPS) / (pr[v] + EPS)).mean(axis=1)       # media geometrica sobre fases
                    exc = np.maximum(ps[v] - pr[v], 0.0).sum(axis=1)
                    k0 = 0 if v == "cruda" else 1
                    tot = exc[k0:].sum()
                    for nb, k1, k2 in BANDAS:
                        fila["%s_coc_%s" % (v, nb)] = 10 ** lc[k1:k2 + 1].mean()
                        fila["%s_fracexc_%s" % (v, nb)] = exc[k1:k2 + 1].sum() / tot if tot > 0 else np.nan
                    if v == "cruda":
                        fila["cruda_coc_k0"] = 10 ** lc[0]
                        fila["cruda_fracexc_k0"] = exc[0] / tot if tot > 0 else np.nan
                    fila["%s_kmax" % v] = int(k0 + np.argmax(lc[k0:]))
                    fila["%s_coc_max" % v] = 10 ** lc[k0:].max()
                    fila["%s_coc_min" % v] = 10 ** lc[k0:].min()
                sr = (ps["d2"] / pr["d2"]).mean(axis=1)
                fila["rug_sr_media"] = sr.mean()
                fila["rug_sr_borde"] = sr[BORDE].mean()
                fila["rug_sr_centro"] = sr[CENTRO].mean()
                fila["rug_borde_centro"] = sr[BORDE].mean() / sr[CENTRO].mean()
                fila["rug_sr_k1"] = sr[0]
                fila["rug_sr_k46"] = sr[-1]
                fila["rug_pos_max"] = int(1 + np.argmax(sr))
                fila["rug_pos_min"] = int(1 + np.argmin(sr))
                fila["rug_max_min"] = sr.max() / sr.min()
                filas_res.append(fila)
    with open(str(out / "cociente_espectral.csv"), "w", newline="") as f:
        w_ = csv.writer(f)
        w_.writerow(["grupo", "modelo", "semilla", "variante", "fase", "k", "freq_hz", "p_real", "p_sint", "cociente"])
        w_.writerows(filas_esp)
    with open(str(out / "rugosidad_posicion.csv"), "w", newline="") as f:
        w_ = csv.writer(f)
        w_.writerow(["grupo", "modelo", "semilla", "tipo", "fase", "posicion", "real", "sint", "s_r"])
        w_.writerows(filas_pos)
    claves = list(filas_res[0].keys())
    with open(str(out / "resumen_ruido.csv"), "w", newline="") as f:
        w_ = csv.DictWriter(f, claves)
        w_.writeheader()
        for fila in filas_res:
            w_.writerow({k: ("%.6g" % v if isinstance(v, float) else v) for k, v in fila.items()})

    # ---------------- informe de texto
    p("\n== a) Cociente espectral sintetico/real por bandas (media geometrica sobre fases; por semilla) [medido] ==")
    cab = "%-6s %-5s %3s" % ("grupo", "mod", "s")
    for v in ("cruda", "sin_recta", "sin_senoide"):
        p("-- variante %s --" % v)
        p(cab + ("   coc_k0" if v == "cruda" else "") + "  coc_baja coc_media coc_alta | fracexc baja media alta | kmax")
        for fl in filas_res:
            p("%-6s %-5s %3s" % (fl["grupo"], fl["modelo"], fl["semilla"]) +
              ("  %7.3g" % fl["cruda_coc_k0"] if v == "cruda" else "") +
              "  %8.3g %9.3g %8.3g | %7.3f %5.3f %5.3f | %4d" % (
                  fl[v + "_coc_baja"], fl[v + "_coc_media"], fl[v + "_coc_alta"], fl[v + "_fracexc_baja"],
                  fl[v + "_fracexc_media"], fl[v + "_fracexc_alta"], fl[v + "_kmax"]))
    p("\n== b) Rugosidad (|d2|) por posicion, s/r promediado sobre fases [medido] ==")
    p("%-6s %-5s %3s %9s %9s %9s %8s %7s %7s %7s" % ("grupo", "mod", "s", "s/r_media", "s/r_borde", "s/r_centro",
                                                   "bor/cen", "pos_max", "pos_min", "max/min"))
    for fl in filas_res:
        p("%-6s %-5s %3s %9.3g %9.3g %9.3g %8.3f %7d %7d %7.3f" % (
            fl["grupo"], fl["modelo"], fl["semilla"], fl["rug_sr_media"], fl["rug_sr_borde"], fl["rug_sr_centro"],
            fl["rug_borde_centro"], fl["rug_pos_max"], fl["rug_pos_min"], fl["rug_max_min"]))
    p("\n== c) Consistencia de la forma de los perfiles (Pearson entre pares) [medido] ==")
    p("espectro: log10 del cociente sin recta en k = 1..24 (media de fases); posicion: s/r de |d2| / su media")
    for m, _, _ in modelos:
        claves_m = [k for k in res if k[1] == m]
        if len(claves_m) < 2:
            continue
        esp = [np.log10((res[k]["sin_recta"][1:] + EPS) / (res[(k[0], "real", -1)]["sin_recta"][1:] + EPS)).mean(axis=1)
               for k in claves_m]
        pos = []
        for k in claves_m:
            sr = (res[k]["d2"] / res[(k[0], "real", -1)]["d2"]).mean(axis=1)
            pos.append(sr / sr.mean())
        ce, cp = corr_pares(esp), corr_pares(pos)
        p("  %-5s todos los grupos y semillas (%d perfiles): espectro min %.3f mediana %.3f | posicion min %.3f mediana %.3f"
          % (m, len(claves_m), ce[0], ce[1], cp[0], cp[1]))
        for g in grupos:
            kg = [k for k in claves_m if k[0] == g]
            if len(kg) < 2:
                continue
            ie = [esp[claves_m.index(k)] for k in kg]
            ip = [pos[claves_m.index(k)] for k in kg]
            ce, cp = corr_pares(ie), corr_pares(ip)
            p("        %-6s entre semillas (%d): espectro min %.3f | posicion min %.3f" % (g, len(kg), ce[0], cp[0]))
    # entre modelos: perfil medio sobre semillas y grupos
    medias = {}
    for m, _, _ in modelos:
        ks = [k for k in res if k[1] == m]
        if ks:
            medias[m] = np.mean([np.log10((res[k]["sin_recta"][1:] + EPS) /
                                          (res[(k[0], "real", -1)]["sin_recta"][1:] + EPS)).mean(axis=1) for k in ks], axis=0)
    for m1, m2 in itertools.combinations(sorted(medias), 2):
        p("  perfil espectral medio %s vs %s: Pearson %.3f" % (m1, m2, np.corrcoef(medias[m1], medias[m2])[0, 1]))
    (out / "resumen_ruido.txt").write_text("\n".join(_rep) + "\n")
    figuras(res, grupos, modelos, figs)
    print("Salidas en", out, "y", figs)


def figuras(res, grupos, modelos, figs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    gc.estilo()
    fk = FREQ / 1000.0
    ng = len(grupos)

    def coc(k, v):
        return 10 ** np.log10((res[k][v] + EPS) / (res[(k[0], "real", -1)][v] + EPS)).mean(axis=1)

    # F_ruido_espectro: cociente sin recta, un panel por grupo, color = modelo, lineas finas = semillas
    fig, ax = plt.subplots(1, ng, figsize=(4.2 * ng, 4.0), sharey=True, squeeze=False)
    ax = ax[0]
    for a, g in zip(ax, grupos):
        for m, _, _ in modelos:
            ks = [k for k in res if k[0] == g and k[1] == m]
            if not ks:
                continue
            cs = np.array([coc(k, "sin_recta") for k in ks])
            for c in cs:
                a.plot(fk[1:], c[1:], color=COLOR[m], lw=0.8, alpha=0.45, ls=ESTILO[m])
            a.plot(fk[1:], 10 ** np.log10(cs).mean(axis=0)[1:], color=COLOR[m], lw=2, ls=ESTILO[m],
                   label="%s (n=%d)" % (ETIQ[m], len(ks)))
        a.axhline(1.0, color="#8a8985", lw=0.8, ls=":")
        a.set_yscale("log")
        a.set_xlabel("frecuencia del componente (kHz)")
        a.set_title(g)
    ax[0].set_ylabel("potencia sintética / real\n(ventana sin su recta; media geom. de fases)")
    fig.suptitle("Cociente espectral sintético/real por componente de la ventana de 48\n"
                 "(gruesa: media geométrica de semillas; finas: cada semilla)", y=1.06)
    fig.tight_layout()
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=max(len(l), 1), frameon=False, fontsize=9)
    fig.savefig(str(figs / "F_ruido_espectro.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # F_ruido_espectro_variantes: cruda / sin recta / sin senoide, media de semillas
    vs = [("cruda", "cruda"), ("sin_recta", "sin recta"), ("sin_senoide", "sin senoide de 49.9 Hz")]
    fig, ax = plt.subplots(len(vs), ng, figsize=(4.2 * ng, 3.2 * len(vs)), sharex=True, sharey=True, squeeze=False)
    for i, (v, vt) in enumerate(vs):
        for jg, g in enumerate(grupos):
            a = ax[i, jg]
            for m, _, _ in modelos:
                ks = [k for k in res if k[0] == g and k[1] == m]
                if not ks:
                    continue
                cs = np.array([coc(k, v) for k in ks])
                k0 = 0 if v == "cruda" else 1
                a.plot(fk[k0:], 10 ** np.log10(cs).mean(axis=0)[k0:], color=COLOR[m], lw=1.8, ls=ESTILO[m],
                       label=ETIQ[m])
            a.axhline(1.0, color="#8a8985", lw=0.8, ls=":")
            a.set_yscale("log")
            if i == 0:
                a.set_title(g)
            if jg == 0:
                a.set_ylabel("sint./real — %s" % vt)
            if i == len(vs) - 1:
                a.set_xlabel("frecuencia (kHz)")
    fig.suptitle("Cociente espectral en tres variantes (media geométrica de semillas y fases)", y=1.01)
    fig.tight_layout()
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.005), ncol=max(len(l), 1), frameon=False, fontsize=9)
    fig.savefig(str(figs / "F_ruido_espectro_variantes.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # F_ruido_posicion: s/r de |d2| por posicion (arriba) y normalizado por su media en el centro (abajo)
    pos = np.arange(1, 47)
    fig, ax = plt.subplots(2, ng, figsize=(4.2 * ng, 7.0), sharex=True, squeeze=False)
    for jg, g in enumerate(grupos):
        for m, _, _ in modelos:
            ks = [k for k in res if k[0] == g and k[1] == m]
            if not ks:
                continue
            srs = np.array([(res[k]["d2"] / res[(k[0], "real", -1)]["d2"]).mean(axis=1) for k in ks])
            for sr in srs:
                ax[0, jg].plot(pos, sr, color=COLOR[m], lw=0.8, alpha=0.45, ls=ESTILO[m])
                ax[1, jg].plot(pos, sr / sr[CENTRO].mean(), color=COLOR[m], lw=0.8, alpha=0.45, ls=ESTILO[m])
            ax[0, jg].plot(pos, srs.mean(axis=0), color=COLOR[m], lw=2, ls=ESTILO[m], label="%s (n=%d)" % (ETIQ[m], len(ks)))
            nm = (srs / srs[:, CENTRO].mean(axis=1, keepdims=True)).mean(axis=0)
            ax[1, jg].plot(pos, nm, color=COLOR[m], lw=2, ls=ESTILO[m])
        ax[0, jg].set_yscale("log")
        ax[0, jg].set_title(g)
        ax[1, jg].axhline(1.0, color="#8a8985", lw=0.8, ls=":")
        ax[1, jg].set_xlabel("posición central k de la 2.ª diferencia (1..46)")
        for a in ax[:, jg]:
            a.axvspan(0.5, 2.5, color="#d8d7d2", alpha=0.5, lw=0)
            a.axvspan(44.5, 46.5, color="#d8d7d2", alpha=0.5, lw=0)
    ax[0, 0].set_ylabel("rugosidad s/r por posición\n(|2.ª dif.| media; media de fases)")
    ax[1, 0].set_ylabel("s/r dividido por su media\nen k = 6..41")
    fig.suptitle("Rugosidad por posición dentro de la ventana\n(gris: posiciones de borde k = 1, 2, 45, 46)", y=1.03)
    fig.tight_layout()
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.005), ncol=max(len(l), 1), frameon=False, fontsize=9)
    fig.savefig(str(figs / "F_ruido_posicion.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
