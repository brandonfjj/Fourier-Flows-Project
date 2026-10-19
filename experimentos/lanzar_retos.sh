#!/usr/bin/env bash
# lanzar_retos.sh -- Experimentos de los retos del profesor (E1, E1b, E2, E3). 3 canales x semillas 0, 1, 2.
#
# Cada corrida va a results/retos/<EXP>/s<semilla>_<condicion>/ con pipeline.log, comando.txt,
# pmu_sintetico*.npz y validacion*.csv (uno por punto guardado). NO sobrescribe: aborta si la carpeta tiene contenido.
# La linea base (paso 5, min-max, 2000 epocas, gamma 0.999) ya existe en results/runs/ y no se repite.
#
#   E1   convergencia: 8000 epocas, guarda en 2000/4000/8000, bloque de validacion, perdida cada 100 pasos
#   E1b  igual que E1 pero sin decaimiento de la tasa (--gamma 1.0)       [solo si se decide; ver informe]
#   E2   normalizacion: margen 0.1 y zscore, 2000 epocas, 3 semillas      [descartado el 2026-10-18; se deja disponible]
#   E2c  control de normalizacion: solo zscore, semilla 0, 2000 epocas      [decidido el 2026-10-18]
#   E3   paso 1, 2000 epocas (mismas 2000 actualizaciones que paso 5: el lote es todo el conjunto)
#
# Uso:
#   experimentos/lanzar_retos.sh E1 --dry-run
#   nohup experimentos/lanzar_retos.sh E1 > /dev/null 2>&1 &      # luego: tail -F results/retos/E1/lanzador.log
# Opciones: --semillas "0 1 2"  --paralelo N (semillas a la vez; cada una usa 3 procesos)  --dry-run
# Trazabilidad: guarda el hash de git y los cambios sin commit en lanzador.log, <corrida>/git.txt y en cada .json
# (clave "git"). Si hay cambios sin commit en experimentos/ o ff_safe.py, avisa pero no aborta.
set -euo pipefail

PY="$HOME/miniconda3/envs/py36_ff/bin/python"
RAIZ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CANALES="BUS10Va,BUS10Vc,L4Ia_FLT"
NMUESTRAS=19953

EXP="${1:-}"; shift || true
SEMILLAS=""; DRY=0; PARALELO=""
while [ $# -gt 0 ]; do
  case "$1" in
    --semillas) SEMILLAS="$2"; shift 2;;
    --paralelo) PARALELO="$2"; shift 2;;
    --dry-run)  DRY=1; shift;;
    -h|--help)  sed -n '2,19p' "$0"; exit 0;;
    *) echo "Argumento desconocido: $1" >&2; exit 2;;
  esac
done

# condiciones: "nombre|argumentos extra"; paralelo por defecto segun memoria.
# GB_PROC = memoria por proceso medida en la prueba de humo (paso 5: 0.33 GB; paso 1: 0.91 GB)
case "$EXP" in
  E1)  CONDS=("e8000_g0999|--epocas 8000 --guardar-en 2000,4000 --valid-bloque --display 100"); PAR=${PARALELO:-3}; GB_PROC=0.33;;
  E1b) CONDS=("e8000_g1|--epocas 8000 --guardar-en 2000,4000 --valid-bloque --display 100 --gamma 1.0"); PAR=${PARALELO:-3}; GB_PROC=0.33;;
  E2)  CONDS=("margen01|--epocas 2000 --norm margen --margen 0.1" "zscore|--epocas 2000 --norm zscore"); PAR=${PARALELO:-3}; GB_PROC=0.33;;
  E2c) CONDS=("zscore|--epocas 2000 --norm zscore"); PAR=${PARALELO:-1}; GB_PROC=0.33; SEMILLAS=${SEMILLAS:-0};;
  E3)  CONDS=("paso1_e2000|--epocas 2000 --paso 1"); PAR=${PARALELO:-1}; GB_PROC=0.91;;
  *) echo "Experimento desconocido: '$EXP' (E1, E1b, E2, E2c, E3)" >&2; exit 2;;
esac
SEMILLAS=${SEMILLAS:-"0 1 2"}

cd "$RAIZ"
GIT_HASH=$(git rev-parse HEAD)
GIT_CAMBIOS=$(git status --porcelain)
info_git() {
  echo "git HEAD: $GIT_HASH ($(git rev-parse --abbrev-ref HEAD))"
  if [ -n "$GIT_CAMBIOS" ]; then echo "cambios sin commit:"; echo "$GIT_CAMBIOS" | sed 's/^/  /'; else echo "sin cambios sin commit"; fi
  if echo "$GIT_CAMBIOS" | grep -qE '^.. (experimentos/|ff_safe\.py)'; then
    echo "AVISO: hay cambios sin commit en experimentos/ o ff_safe.py; el hash no describe exactamente el codigo usado."
  fi
}
info_memoria() {
  local disp necesita
  disp=$(awk '/MemAvailable/ {printf "%.1f", $2/1048576}' /proc/meminfo)
  necesita=$(awk -v p="$PAR" -v g="$GB_PROC" 'BEGIN {printf "%.1f", p*3*g + p*0.1}')
  echo "memoria: disponible ${disp} GiB; estimada para $PAR corrida(s) a la vez: ${necesita} GiB [estimacion]"
  awk -v d="$disp" -v n="$necesita" 'BEGIN {exit !(n > d - 0.8)}' && \
    echo "AVISO: la memoria estimada deja menos de 0.8 GiB libres; espera a que termine otro experimento o baja --paralelo." || true
}
BASE="results/retos/$EXP"
TRABAJOS=()
for cond in "${CONDS[@]}"; do
  nombre="${cond%%|*}"; extra="${cond#*|}"
  for s in $SEMILLAS; do
    R="$BASE/s${s}_${nombre}"
    if [ -d "$R" ] && [ -n "$(ls -A "$R")" ]; then
      echo "ABORTO: $R ya tiene contenido (no se sobrescribe)." >&2; exit 1
    fi
    TRABAJOS+=("$R|$PY -u experimentos/pmu_pipeline.py --semilla $s --canales $CANALES --workers 3 --n_muestras $NMUESTRAS $extra --salida $R/pmu_sintetico.npz")
  done
done

echo "[$EXP] ${#TRABAJOS[@]} corridas de 3 canales, $PAR a la vez (cada una con 3 procesos)"
if [ "$DRY" -eq 1 ]; then
  info_git; info_memoria
  for t in "${TRABAJOS[@]}"; do echo "  ${t%%|*}:"; echo "    ${t#*|}"; done
  # Verifica que el pipeline acepta los argumentos (sin entrenar): reemplaza --salida por la prueba de normalizacion
  for t in "${TRABAJOS[@]}"; do
    c="${t#*|}"; ${c%% --salida *} --prueba-normalizacion > /dev/null || { echo "Argumentos invalidos: $c" >&2; exit 1; }
  done
  echo "[dry-run] argumentos aceptados por pmu_pipeline.py; no se entreno nada."
  exit 0
fi

mkdir -p "$BASE"
exec > >(tee -a "$BASE/lanzador.log") 2>&1
correr() {
  local R="${1%%|*}" c="${1#*|}"
  mkdir -p "$R"
  { date '+%F %T'; echo "$c"; } > "$R/comando.txt"
  local t0; t0=$(date +%s)
  { echo "hash: $GIT_HASH"; echo "cambios sin commit al lanzar:"; echo "$GIT_CAMBIOS"; } > "$R/git.txt"
  if $c > "$R/pipeline.log" 2>&1; then
    GIT_HASH="$GIT_HASH" GIT_CAMBIOS="$GIT_CAMBIOS" "$PY" -c '
import glob, json, os, sys
for r in glob.glob(os.path.join(sys.argv[1], "pmu_sintetico*.json")):
    d = json.load(open(r))
    d["git"] = {"hash": os.environ["GIT_HASH"], "cambios_sin_commit": os.environ["GIT_CAMBIOS"].splitlines()}
    json.dump(d, open(r, "w"), indent=2)
' "$R"
    for npz in "$R"/pmu_sintetico*.npz; do
      "$PY" experimentos/validar_salida.py --npz "$npz" > "${npz%.npz}.validacion.log" 2>&1 || echo "AVISO validacion $npz"
    done
    echo "[$(date +%T)] listo $R ($(( $(date +%s) - t0 )) s)"
  else
    echo "[$(date +%T)] FALLO $R; ver $R/pipeline.log"; tail -3 "$R/pipeline.log"
  fi
}
echo "== [$(date '+%F %T')] inicio $EXP"
info_git; info_memoria
# Se espera solo a los PID de las corridas: un wait sin argumentos tambien espera al tee de "exec > >(tee ...)",
# que no termina hasta que el script cierra su salida (cuelgue observado con bash 5.1 el 2026-10-18).
# Con PIDS vacio, wait "${PIDS[@]}" equivaldria a un wait sin argumentos: por eso la condicion.
n=0
PIDS=()
for t in "${TRABAJOS[@]}"; do
  correr "$t" &
  PIDS+=($!)
  n=$((n + 1))
  if [ $((n % PAR)) -eq 0 ]; then wait "${PIDS[@]}"; PIDS=(); fi
done
if [ ${#PIDS[@]} -gt 0 ]; then wait "${PIDS[@]}"; fi
echo "== [$(date '+%F %T')] fin $EXP. Analisis: $PY experimentos/analisis_retos.py"
