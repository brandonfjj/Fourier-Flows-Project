#!/usr/bin/env bash
# correr_timegan.sh <ventanas.npy> [01|fisica] -- Agrega la columna "TimeGAN" a todas las tablas (no entrena el TimeGAN).
# Ventanas: (N, 48, 20) en el orden de CANALES; ver experimentos/LEEME_timegan.md. Escala por defecto 01.
# Requiere que ya existan los resultados FF (results/acople/grupos/<G>/ de post_acople_grupos.sh y
# results/metricas_tf/temporales_s0.csv); las filas FF de la discriminativa se COPIAN (cp -n) y solo se calculan las
# filas 'timegan'. Salidas en results/acople/timegan/ (aborta si ya tiene contenido; no sobrescribe nada).
#   <G>/                 analisis_grupo.py --timegan (tabla_<g>.md con columna TimeGAN, figuras, discriminativa 3 canales)
#   tabla_tensiones_timegan.md   resumen de los 4 grupos
#   ruido/, figs_ruido/  ruido_acople.py --timegan
#   temporales_20canales.csv     discriminativa y predictiva de 20 canales (semana 11) con la fuente timegan, semilla 0
# Desacoplado:  setsid nohup experimentos/correr_timegan.sh /ruta/generated_data.npy > /dev/null 2>&1 &
set -u
cd "$(dirname "$0")/.." || exit 1
[ $# -ge 1 ] || { echo "uso: $0 <ventanas.npy> [01|fisica]"; exit 1; }
TG="$(readlink -f "$1")"; ESC="${2:-01}"
[ -f "$TG" ] || { echo "no existe $TG"; exit 1; }
PY="$HOME/miniconda3/envs/py36_ff/bin/python"
export TF_CPP_MIN_LOG_LEVEL=3
OUT=results/acople/timegan
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then echo "ya hay resultados en $OUT (no se sobrescribe)"; exit 1; fi
mkdir -p "$OUT"
LOG="$OUT/correr_timegan.log"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
log "inicio | ventanas $TG | escala $ESC"
"$PY" -c "import numpy as np, sys; z = np.load(sys.argv[1], mmap_mode='r'); print('forma', z.shape, z.dtype); sys.exit(0 if z.ndim == 3 and z.shape[1:] == (48, 20) else 1)" "$TG" >> "$LOG" 2>&1 \
  || { log "ABORTA: el archivo no tiene forma (N, 48, 20)"; exit 1; }

for G in BUS10 BUS14 L2V L4V; do
  g=$(echo "$G" | tr 'A-Z' 'a-z'); mkdir -p "$OUT/$G"
  if [ "$G" = BUS10 ]; then s1=results/acople/disc_bus10.csv; s10=results/acople/disc_bus10_h10.csv
  else s1=results/acople/grupos/$G/disc_$g.csv; s10=results/acople/grupos/$G/disc_${g}_h10.csv; fi
  [ -f "$s1" ] && cp -n "$s1" "$OUT/$G/disc_$g.csv"
  [ -f "$s10" ] && cp -n "$s10" "$OUT/$G/disc_${g}_h10.csv"
  for s in 0 1 2; do
    "$PY" experimentos/metricas_tf/disc_grupo.py --grupo "$G" --semilla "$s" --fuentes timegan --timegan "$TG" \
      --escala "$ESC" --salida "$OUT/$G/disc_$g.csv" >> "$OUT/$G/disc.log" 2>&1
    "$PY" experimentos/metricas_tf/disc_grupo.py --grupo "$G" --semilla "$s" --fuentes timegan --timegan "$TG" \
      --escala "$ESC" --hidden 10 --salida "$OUT/$G/disc_${g}_h10.csv" >> "$OUT/$G/disc.log" 2>&1
  done
  log "discriminativa 3 canales $G hecha"
  "$PY" experimentos/analisis_grupo.py --grupo "$G" --b-parcial --timegan "$TG" --escala "$ESC" --salida "$OUT/$G" \
    > "$OUT/$G/analisis.log" 2>&1
  log "analisis_grupo $G codigo $?"
done
"$PY" experimentos/analisis_grupo.py --resumen --base "$OUT" --salida "$OUT/tabla_tensiones_timegan" > "$OUT/resumen.log" 2>&1
log "resumen codigo $?"
"$PY" experimentos/ruido_acople.py --timegan "$TG" --escala "$ESC" --salida "$OUT/ruido" --figs "$OUT/figs_ruido" \
  > "$OUT/ruido.log" 2>&1
log "ruido codigo $?"
[ -f results/metricas_tf/temporales_s0.csv ] && cp -n results/metricas_tf/temporales_s0.csv "$OUT/temporales_20canales.csv"
"$PY" experimentos/metricas_tf/correr_metricas_tf.py --fuentes timegan --timegan "$TG" --escala "$ESC" \
  --salida "$OUT/temporales_20canales.csv" > "$OUT/temporales_20canales.log" 2>&1
log "discriminativa y predictiva de 20 canales codigo $?"
log "fin"
