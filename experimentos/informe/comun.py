# -*- coding: utf-8 -*-
"""
comun.py -- Utilidades compartidas por los scripts del informe final (experimentos/informe/).
Solo lectura y calculo: no entrena ningun modelo generador.

- Rutas, grupos de tension, colores fijos y estilos (informe y poster).
- Carga del real, de las ventanas FF (candidata, (a), (b)) y del CSV del TimeGAN.
- Ajuste de senoide de 49.9 Hz por ventana (a + b cos + c sin), fasores y componentes simetricas.
Salidas de todo el informe: results/informe/.
"""
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experimentos"))
import graficas_comparacion as gc  # noqa: E402

RUNS = ROOT / "results" / "runs"
ACOPLE = ROOT / "results" / "acople"
INFORME = ROOT / "results" / "informe"
DATOS_INF = INFORME / "datos"
CSV_REAL = ROOT / "data" / "PMU_AlexyDonald2.csv"
# CSV del TimeGAN: variable de entorno TIMEGAN_CSV o, si no existe, data/synthetic_pmu_data.csv (relativo a la raiz del
# repo; data/ y *.csv estan en .gitignore). Ver experimentos/LEEME_timegan.md.
CSV_TG = Path(os.environ.get("TIMEGAN_CSV", str(ROOT / "data" / "synthetic_pmu_data.csv")))
CANALES = gc.CANALES
GRUPOS = ["BUS10", "BUS14", "L2V", "L4V"]
FASES = {"BUS10": ["BUS10Va", "BUS10Vb", "BUS10Vc"], "BUS14": ["BUS14Va", "BUS14Vb", "BUS14Vc"],
         "L2V": ["L2Va_FLT", "L2Vb_FLT", "L2Vc_FLT"], "L4V": ["L4Va_FLT", "L4Vb_FLT", "L4Vc_FLT"]}
SEMILLAS = [0, 1, 2]
MODELOS = ["cand", "acop", "fft"]
PATRON = {"cand": "candidata_s%d", "acop": "acople_%s_s%d", "fft": "acoplefft_%s_s%d"}

# Colores fijos (pedido del usuario): real gris oscuro, candidata azul, (a) naranja, (b) verde, TimeGAN morado,
# barajado gris claro. Codificacion secundaria (estilo de linea / trama) para no depender solo del color.
COLOR = {"real": "#3a3a3a", "cand": "#2a78d6", "acop": "#eb6834", "fft": "#1baf7a", "tg": "#8a5cc2",
         "barajado": "#b8b8b8"}
LINEA = {"real": "-", "cand": "-", "acop": "--", "fft": "-", "tg": ":", "barajado": "-."}
TRAMA = {"cand": "", "acop": "//", "fft": "", "tg": "..", "barajado": ""}
ETIQ = {"real": "real", "cand": "candidata (por canal)", "acop": "(a) DFT 147", "fft": "(b) DFT por fase",
        "tg": "TimeGAN", "barajado": "barajado"}
ETIQ_CORTA = {"real": "real", "cand": "candidata", "acop": "(a)", "fft": "(b)", "tg": "TimeGAN",
              "barajado": "barajado"}
COLOR_FASE = {"Va": "#3a3a3a", "Vb": "#2a78d6", "Vc": "#c0392b"}   # solo para las 3 fases dentro de una ventana
NOMBRE_GRUPO = {"BUS10": "BUS10", "BUS14": "BUS14", "L2V": "L2V", "L4V": "L4V"}

FS = 20000.0
F0 = 49.9
_T = np.arange(48) / FS
BASE_SEN = np.column_stack([np.ones(48), np.cos(2 * np.pi * F0 * _T), np.sin(2 * np.pi * F0 * _T)])
PINV_SEN = np.linalg.pinv(BASE_SEN)

# Zonas (indices de inicio de ventana de 48), CLAUDE.md: excluir 1501-4582 y 10500-13800; L4: 5700-10400.
def mascara_sana(n_ventanas, grupo):
    i = np.arange(n_ventanas)
    fin = i + 47
    if grupo == "L4V":
        return (i >= 5700) & (fin <= 10400)
    fuera1 = (fin < 1501) | (i > 4582)
    fuera2 = (fin < 10500) | (i > 13800)
    return fuera1 & fuera2


# ------------------------------------------------------------------ estilo
def estilo(poster=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    base = 17 if poster else 8.5
    plt.rcParams.update({
        "font.size": base, "axes.titlesize": base, "axes.labelsize": base,
        "xtick.labelsize": base - (1 if poster else 0.5), "ytick.labelsize": base - (1 if poster else 0.5),
        "legend.fontsize": base - (1 if poster else 0.5), "font.family": "DejaVu Sans",
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#6b6b6b",
        "axes.linewidth": 1.4 if poster else 0.7, "xtick.color": "#4a4a4a", "ytick.color": "#4a4a4a",
        "axes.labelcolor": "#222222", "text.color": "#222222", "axes.grid": True, "grid.color": "#e6e6e6",
        "grid.linewidth": 0.8 if poster else 0.5, "axes.axisbelow": True, "lines.linewidth": 3.0 if poster else 1.3,
        "legend.frameon": False, "savefig.facecolor": "white", "figure.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": True,
    })
    return plt


# Tamanos: una columna ~ 3.5 in; media pagina ~ 7.0 in de ancho.
COL1 = 3.5
MEDIA = 7.0


def guardar(fig, nombre, carpeta):
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(carpeta / (nombre + ".pdf")), bbox_inches="tight")
    fig.savefig(str(carpeta / (nombre + ".png")), dpi=300, bbox_inches="tight")


# ------------------------------------------------------------------ datos
_REAL = {}


def real20():
    if "d" not in _REAL:
        d, _ = gc.cargar_real(str(CSV_REAL))
        _REAL["d"] = d
    return _REAL["d"]


def idx(canales):
    return [CANALES.index(c) for c in canales]


def minmax(canales):
    d = real20()[:, idx(canales)]
    return d.min(axis=0), d.max(axis=0)


def ventanas_reales(canales):
    d = real20()[:, idx(canales)]
    i48 = np.arange(48)[None, :] + np.arange(len(d) - 47)[:, None]
    return d[i48]          # (19954, 48, C) fisico


def ruta_modelo(m, grupo, s):
    if m == "cand":
        return RUNS / (PATRON[m] % s) / "pmu_sintetico.npz"
    return RUNS / (PATRON[m] % (grupo, s)) / "pmu_sintetico.npz"


def ventanas_modelo(m, grupo, s, canales=None):
    canales = canales or FASES[grupo]
    z = np.load(str(ruta_modelo(m, grupo, s)))
    nombres = [str(c) for c in z["canales"]]
    return z["sintetico"][:, :, [nombres.index(c) for c in canales]].astype(np.float64)


def timegan_filas():
    """synthetic_pmu_data.csv -> (20000, 20) fisico en el orden CANALES."""
    import pandas as pd
    if not CSV_TG.exists():
        sys.exit("no existe %s: definir TIMEGAN_CSV (ver experimentos/LEEME_timegan.md)" % CSV_TG)
    df = pd.read_csv(str(CSV_TG))
    df.columns = df.columns.str.strip()
    assert list(df.columns[1:21]) == CANALES
    return df[CANALES].values.astype(np.float64)


def desventanear(w):
    """Igual que data_out.export_to_csv del TimeGAN: posicion 0 de cada ventana + posiciones 1..47 de la ultima."""
    return np.concatenate([w[:, 0, :], w[-1, 1:, :]], axis=0)


# ------------------------------------------------------------------ senoide, fasores, secuencias
def coef_seno(w):
    """w: (N, 48) fisico -> (N, 3) coeficientes [a, b, c] de a + b cos + c sin (49.9 Hz)."""
    return w.dot(PINV_SEN.T)


def fasor(w):
    """Fasor del fundamental (amplitud de pico) por ventana: A e^{j phi} con x = A cos(wt + phi) => b - j c.
    Misma convencion de fase que metricas_semillas.fase_deg (atan2(-c, b))."""
    c = coef_seno(w)
    return c[:, 1] - 1j * c[:, 2]


A_OP = np.exp(2j * np.pi / 3)


def secuencias(w3):
    """w3: (N, 48, 3) fisico (Va, Vb, Vc) -> |V0|/|V1|, |V2|/|V1| por ventana (convencion: secuencia positiva
    = Vb atrasada 120 grados respecto a Va)."""
    va, vb, vc = (fasor(w3[:, :, j]) for j in range(3))
    v0 = (va + vb + vc) / 3.0
    v1 = (va + A_OP * vb + A_OP ** 2 * vc) / 3.0
    v2 = (va + A_OP ** 2 * vb + A_OP * vc) / 3.0
    return np.abs(v0) / np.abs(v1), np.abs(v2) / np.abs(v1)


def fmt(v, dec=None):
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


def pm(v, ddof=1):
    v = np.asarray([x for x in v if np.isfinite(x)], dtype=float)
    if v.size == 0:
        return "-"
    if v.size == 1:
        return fmt(v[0]) + " (n=1)"
    return "%s ± %s" % (fmt(v.mean()), fmt(v.std(ddof=ddof)))


# ------------------------------------------------------------------ metricas ya calculadas (analisis_grupo.py)
CORTO = ["Va", "Vb", "Vc"]
FUENTE_DISC = {"cand": "ff_candidata", "acop": "ff_acop", "fft": "ff_fft", "real": "real", "barajado": "barajado"}


def ruta_metricas(grupo):
    return ACOPLE / "grupos" / grupo / ("metricas_%s.csv" % grupo.lower())


def ruta_disc(grupo, h10=True):
    suf = "_h10" if h10 else ""
    if grupo == "BUS10":
        return ACOPLE / ("disc_bus10%s.csv" % suf)
    return ACOPLE / "grupos" / grupo / ("disc_%s%s.csv" % (grupo.lower(), suf))


_MET = {}


def metricas(grupo):
    if grupo not in _MET:
        import csv as _csv
        val = {}
        with open(str(ruta_metricas(grupo))) as f:
            for r in _csv.DictReader(f):
                val[(r["conjunto"], r["metrica"])] = float(r["valor"])
        _MET[grupo] = val
    return _MET[grupo]


def por_semilla(grupo, fam, metrica, promedio_fases=False):
    """Valores por semilla (lista ordenada s0, s1, s2) de una metrica de metricas_<g>.csv.
    promedio_fases: metrica con %s para la fase (p. ej. 'rug_sr_%s'); se promedian las 3 fases dentro de la semilla
    (igual que tabla_tensiones.md). Real/barajado: lista de un valor."""
    val = metricas(grupo)
    claves = [fam] if fam in ("real", "barajado") else ["%s_s%d" % (fam, s) for s in SEMILLAS]
    out = []
    for k in claves:
        if promedio_fases:
            out.append(float(np.mean([val[(k, metrica % c)] for c in CORTO])))
        else:
            out.append(val[(k, metrica)])
    return out


def disc_por_semilla(grupo, fam, h10=True, recorte="no"):
    import csv as _csv
    fuente = FUENTE_DISC[fam]
    d = []
    with open(str(ruta_disc(grupo, h10))) as f:
        for r in _csv.DictReader(f):
            if r["fuente"] == fuente and r["recorte"] == recorte:
                d.append((int(r["semilla"]), float(r["score"])))
    return [v for _, v in sorted(d)]
