#!/usr/bin/env bash
# lanzar_acople_fase.sh -- opcion (b): BUS10 con una DFT de 49 por fase (--grupo-modo dft_fase), semillas 0-2 en paralelo,
# 4 hilos cada una. Mismos argumentos que results/runs/acople_BUS10_s<s>/comando.txt salvo --grupo-modo y la carpeta.
# Salida: results/runs/acoplefft_BUS10_s<s>/ y, al terminar las tres, results/acople/TERMINADO_dft_fase.
# Desacoplado:  setsid nohup experimentos/lanzar_acople_fase.sh > /dev/null 2>&1 &
# Variables (pruebas): SEMILLAS="0 1 2"  EPOCAS=8000  RAIZ=results.  No borra nada; omite carpetas con contenido.
set -u
cd "$(dirname "$0")/.." || exit 1
REPO=$(pwd)
PY="$HOME/miniconda3/envs/py36_ff/bin/python"
EPOCAS="${EPOCAS:-8000}"
SEMILLAS="${SEMILLAS:-0 1 2}"
RAIZ="${RAIZ:-$REPO/results}"
mkdir -p "$RAIZ/acople" "$RAIZ/runs"
LOG="$RAIZ/acople/dft_fase.log"
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
CH="BUS10Va,BUS10Vb,BUS10Vc"

una() {
  s="$1"; d="$RAIZ/runs/acoplefft_BUS10_s${s}"
  if [ -e "$d" ] && [ -n "$(ls -A "$d" 2>/dev/null)" ]; then log "OMITIDA s$s: $d ya tiene contenido"; return 0; fi
  mkdir -p "$d"
  { git -C "$REPO" rev-parse HEAD; git -C "$REPO" status --short; } > "$d/git.txt" 2>&1
  echo "OMP_NUM_THREADS=4 $PY experimentos/pmu_pipeline.py --grupo $CH --grupo-modo dft_fase --hilos 4 --semilla $s --lr 5e-5 --gamma 1.0 --epocas $EPOCAS --paso 5 --n_muestras 19953 --guardar-en 2000,4000 --display 200 --guardar-pesos --salida $d/pmu_sintetico.npz" > "$d/comando.txt"
  echo "inicio=$(date '+%F %T')" > "$d/estado.txt"
  log "INICIO s$s"
  OMP_NUM_THREADS=4 "$PY" experimentos/pmu_pipeline.py --grupo "$CH" --grupo-modo dft_fase --hilos 4 --semilla "$s" \
    --lr 5e-5 --gamma 1.0 --epocas "$EPOCAS" --paso 5 --n_muestras 19953 --guardar-en 2000,4000 \
    --display 200 --guardar-pesos --salida "$d/pmu_sintetico.npz" > "$d/pipeline.log" 2>&1
  rc=$?
  { echo "fin=$(date '+%F %T')"; echo "codigo=$rc"; } >> "$d/estado.txt"
  if [ $rc -ne 0 ] || [ ! -f "$d/pmu_sintetico.npz" ]; then log "FALLO s$s (codigo $rc)"; else log "FIN s$s ok"; fi
}

log "=== inicio dft_fase | EPOCAS=$EPOCAS SEMILLAS='$SEMILLAS' ==="
pids=""
for s in $SEMILLAS; do una "$s" & pids="$pids $!"; done
for p in $pids; do wait "$p"; done
log "todas terminaron"
date '+%F %T' > "$RAIZ/acople/TERMINADO_dft_fase"
