#!/usr/bin/env bash
# post_acople_grupos.sh -- Pasos 2 y 3 de la tarea del 13 de noviembre para BUS10, BUS14, L2V y L4V (no entrena modelos FF).
# Lo llama lanzar_acople_grupos.sh cuando terminan las 9 corridas de (b) y existe results/acople/LISTO_codigo_2_3.
#   1. ruido_acople.py (paso 3)                       -> results/acople/ruido/, results/acople/figs_ruido/
#   2. analisis_grupo.py --grupo G --b-parcial (paso 2) -> results/acople/grupos/G/ (metricas, tabla, figuras)
#   3. metricas_tf/disc_grupo.py (discriminativa de 3 canales, hidden=1 y hidden=10, semillas 0-2) para BUS14, L2V y
#      L4V (BUS10 ya la tiene en results/acople/disc_bus10*.csv); un proceso por grupo en paralelo
#   4. analisis_grupo.py --solo-tabla (agrega la discriminativa) y --resumen -> results/acople/tabla_tensiones.md
#   5. timegan_parcial.py con (b) de los 4 grupos -> results/acople/tabla_timegan_parcial.md (la version anterior, solo
#      con (b) de BUS10, se mueve con mv -n a tabla_timegan_parcial_BUS10solo.md)
# Uso manual:  experimentos/post_acople_grupos.sh >> results/acople/grupos_13nov.log 2>&1
# No borra nada. analisis_grupo.py y ruido_acople.py abortan si ya existen sus resultados (no sobrescriben).
set -u
cd "$(dirname "$0")/.." || exit 1
PY="$HOME/miniconda3/envs/py36_ff/bin/python"
A=results/acople
GR="$A/grupos"
log() { echo "[$(date '+%F %T')] post: $*"; }
mkdir -p "$GR"
export TF_CPP_MIN_LOG_LEVEL=3

log "1. ruido_acople.py (4 grupos)"
"$PY" experimentos/ruido_acople.py --grupos BUS10,BUS14,L2V,L4V > "$A/ruido_acople.log" 2>&1
log "ruido_acople codigo $?"

for G in BUS10 BUS14 L2V L4V; do
  mkdir -p "$GR/$G"
  n=0; for s in 0 1 2; do [ -f "results/runs/acoplefft_${G}_s$s/pmu_sintetico.npz" ] && n=$((n + 1)); done
  log "2. analisis_grupo $G ((b): $n de 3 semillas)"
  "$PY" experimentos/analisis_grupo.py --grupo "$G" --b-parcial > "$GR/$G/analisis.log" 2>&1
  log "analisis_grupo $G codigo $?"
done

disc_grupo() {
  G="$1"; g=$(echo "$G" | tr 'A-Z' 'a-z')
  for s in 0 1 2; do
    "$PY" experimentos/metricas_tf/disc_grupo.py --grupo "$G" --semilla "$s" --salida "$GR/$G/disc_$g.csv"
  done
  for s in 0 1 2; do
    "$PY" experimentos/metricas_tf/disc_grupo.py --grupo "$G" --semilla "$s" --hidden 10 --salida "$GR/$G/disc_${g}_h10.csv"
  done
}
log "3. discriminativa BUS14, L2V, L4V (en paralelo, un proceso por grupo)"
pids=""
for G in BUS14 L2V L4V; do
  disc_grupo "$G" > "$GR/$G/disc.log" 2>&1 &
  pids="$pids $!"
done
for p in $pids; do wait "$p"; done
log "discriminativa terminada"

for G in BUS10 BUS14 L2V L4V; do
  "$PY" experimentos/analisis_grupo.py --grupo "$G" --solo-tabla >> "$GR/$G/analisis.log" 2>&1
  log "4. tabla $G codigo $?"
done
"$PY" experimentos/analisis_grupo.py --resumen > "$A/tabla_tensiones.log" 2>&1
log "4. resumen tabla_tensiones codigo $?"

if [ -f "$A/tabla_timegan_parcial.md" ]; then
  mv -n "$A/tabla_timegan_parcial.md" "$A/tabla_timegan_parcial_BUS10solo.md"
  [ -f "$A/tabla_timegan_parcial.csv" ] && mv -n "$A/tabla_timegan_parcial.csv" "$A/tabla_timegan_parcial_BUS10solo.csv"
fi
"$PY" experimentos/timegan_parcial.py > "$A/timegan_parcial.log" 2>&1
log "5. timegan_parcial codigo $?"
log "fin"
