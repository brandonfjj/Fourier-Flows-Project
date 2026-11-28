#!/usr/bin/env bash
# lanzar_bus10_final.sh -- Espera a que termine la opcion (b) (results/acople/TERMINADO_dft_fase), luego:
#   1. analisis_bus10.py (metricas por fase con real, barajado, candidata, (a) y (b)) -> results/acople/
#   2. metricas_tf/disc_bus10.py (discriminativa de 3 canales, semilla 0, sin y con recorte) -> results/acople/disc_bus10.csv
#   3. analisis_bus10.py --solo-tabla (agrega la fila de la discriminativa a tabla_bus10.md/.csv)
# Desacoplado:  setsid nohup experimentos/lanzar_bus10_final.sh > /dev/null 2>&1 &
# Log: results/acople/bus10_final.log (y disc_bus10.log). No borra nada; analisis_bus10.py aborta si ya hay metricas.
set -u
cd "$(dirname "$0")/.." || exit 1
PY="$HOME/miniconda3/envs/py36_ff/bin/python"
A=results/acople
LOG="$A/bus10_final.log"
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
log "esperando $A/TERMINADO_dft_fase"
n=0
until [ -f "$A/TERMINADO_dft_fase" ]; do
  sleep 60; n=$((n + 1))
  if [ $n -ge 360 ]; then log "ABORTA: 6 h sin TERMINADO_dft_fase"; exit 1; fi
done
ok=0; for s in 0 1 2; do [ -f "results/runs/acoplefft_BUS10_s$s/pmu_sintetico.npz" ] && ok=$((ok + 1)); done
log "(b) termino: $ok de 3 semillas con salida"
parcial=""; [ $ok -lt 3 ] && parcial="--b-parcial"
"$PY" experimentos/analisis_bus10.py $parcial > "$A/analisis_bus10.log" 2>&1; log "analisis_bus10 codigo $?"
if [ -f results/runs/acoplefft_BUS10_s0/pmu_sintetico.npz ]; then f="real,barajado,ff_candidata,ff_acop,ff_fft"
else f="real,barajado,ff_candidata,ff_acop"; log "sin (b) s0: la discriminativa no incluye ff_fft"; fi
TF_CPP_MIN_LOG_LEVEL=3 "$PY" experimentos/metricas_tf/disc_bus10.py --salida "$A/disc_bus10.csv" --fuentes "$f" \
  > "$A/disc_bus10.log" 2>&1; log "disc_bus10 codigo $?"
"$PY" experimentos/analisis_bus10.py --solo-tabla >> "$A/analisis_bus10.log" 2>&1; log "tabla codigo $?"
date '+%F %T' > "$A/TERMINADO_bus10"
log "fin"
