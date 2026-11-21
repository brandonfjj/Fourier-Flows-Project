#!/usr/bin/env bash
# lanzar_acople_grupos.sh -- opcion (b) (--grupo-modo dft_fase) en BUS14, L2V y L4V, semillas 0-2 (9 corridas),
# maximo 3 simultaneas, 4 hilos cada una. Argumentos identicos a results/runs/acoplefft_BUS10_s0/comando.txt
# salvo --grupo, --semilla y la carpeta (results/runs/acoplefft_<grupo>_s<s>/).
# Despues de las 9 corridas espera results/acople/LISTO_codigo_2_3 y corre experimentos/post_acople_grupos.sh
# (pasos 2 y 3 para BUS10, BUS14, L2V y L4V). Al final crea results/acople/TERMINADO_13nov.
# Desacoplado:  setsid nohup experimentos/lanzar_acople_grupos.sh > /dev/null 2>&1 &
# Solo mostrar los comandos:  experimentos/lanzar_acople_grupos.sh --dry-run
# Variables (pruebas): EPOCAS=8000  RAIZ=results  MAXPAR=3. No borra nada; omite carpetas con contenido.
set -u
cd "$(dirname "$0")/.." || exit 1
REPO=$(pwd)
PY="$HOME/miniconda3/envs/py36_ff/bin/python"
EPOCAS="${EPOCAS:-8000}"
RAIZ="${RAIZ:-$REPO/results}"
MAXPAR="${MAXPAR:-3}"
DRY=0; [ "${1:-}" = "--dry-run" ] && DRY=1

canales() {
  case "$1" in
    BUS14) echo "BUS14Va,BUS14Vb,BUS14Vc" ;;
    L2V)   echo "L2Va_FLT,L2Vb_FLT,L2Vc_FLT" ;;
    L4V)   echo "L4Va_FLT,L4Vb_FLT,L4Vc_FLT" ;;
    BUS10) echo "BUS10Va,BUS10Vb,BUS10Vc" ;;
  esac
}
comando() {  # $1 grupo, $2 semilla -> linea identica al formato de comando.txt de BUS10
  g="$1"; s="$2"; d="$RAIZ/runs/acoplefft_${g}_s${s}"
  echo "OMP_NUM_THREADS=4 $PY experimentos/pmu_pipeline.py --grupo $(canales "$g") --grupo-modo dft_fase --hilos 4 --semilla $s --lr 5e-5 --gamma 1.0 --epocas $EPOCAS --paso 5 --n_muestras 19953 --guardar-en 2000,4000 --display 200 --guardar-pesos --salida $d/pmu_sintetico.npz"
}

TRABAJOS="BUS14:0 BUS14:1 BUS14:2 L2V:0 L2V:1 L2V:2 L4V:0 L4V:1 L4V:2"
if [ $DRY -eq 1 ]; then
  for t in $TRABAJOS; do comando "${t%%:*}" "${t##*:}"; done
  exit 0
fi

mkdir -p "$RAIZ/acople" "$RAIZ/runs"
LOG="$RAIZ/acople/grupos_13nov.log"
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }

una() {
  g="$1"; s="$2"; d="$RAIZ/runs/acoplefft_${g}_s${s}"
  if [ -e "$d" ] && [ -n "$(ls -A "$d" 2>/dev/null)" ]; then log "OMITIDA $g s$s: $d ya tiene contenido"; return 0; fi
  mkdir -p "$d"
  { git -C "$REPO" rev-parse HEAD; git -C "$REPO" status --short; } > "$d/git.txt" 2>&1
  comando "$g" "$s" > "$d/comando.txt"
  echo "inicio=$(date '+%F %T')" > "$d/estado.txt"
  log "INICIO $g s$s"
  OMP_NUM_THREADS=4 "$PY" experimentos/pmu_pipeline.py --grupo "$(canales "$g")" --grupo-modo dft_fase --hilos 4 \
    --semilla "$s" --lr 5e-5 --gamma 1.0 --epocas "$EPOCAS" --paso 5 --n_muestras 19953 --guardar-en 2000,4000 \
    --display 200 --guardar-pesos --salida "$d/pmu_sintetico.npz" > "$d/pipeline.log" 2>&1
  rc=$?
  { echo "fin=$(date '+%F %T')"; echo "codigo=$rc"; } >> "$d/estado.txt"
  if [ $rc -ne 0 ] || [ ! -f "$d/pmu_sintetico.npz" ]; then log "FALLO $g s$s (codigo $rc)"; else log "FIN $g s$s ok"; fi
}

log "=== inicio grupos (b) | EPOCAS=$EPOCAS MAXPAR=$MAXPAR | trabajos: $TRABAJOS ==="
# Cola con a lo sumo MAXPAR procesos; se sondea con kill -0 (sin 'wait -n' ni 'wait' sin argumentos).
pids=""
for t in $TRABAJOS; do
  while :; do
    vivos=""; n=0
    for p in $pids; do if kill -0 "$p" 2>/dev/null; then vivos="$vivos $p"; n=$((n + 1)); fi; done
    pids="$vivos"
    [ $n -lt "$MAXPAR" ] && break
    sleep 30
  done
  una "${t%%:*}" "${t##*:}" &
  pids="$pids $!"
  sleep 2
done
for p in $pids; do wait "$p" 2>/dev/null; done
log "las 9 corridas terminaron"
ok=0; for t in $TRABAJOS; do g="${t%%:*}"; s="${t##*:}"; [ -f "$RAIZ/runs/acoplefft_${g}_s${s}/pmu_sintetico.npz" ] && ok=$((ok + 1)); done
log "corridas con salida: $ok de 9"

log "esperando $RAIZ/acople/LISTO_codigo_2_3"
n=0
until [ -f "$RAIZ/acople/LISTO_codigo_2_3" ]; do
  sleep 60; n=$((n + 1))
  if [ $n -ge 720 ]; then log "ABORTA: 12 h sin LISTO_codigo_2_3"; exit 1; fi
done
if [ -x experimentos/post_acople_grupos.sh ]; then
  log "inicio post_acople_grupos.sh (pasos 2 y 3)"
  experimentos/post_acople_grupos.sh >> "$LOG" 2>&1
  log "post_acople_grupos.sh codigo $?"
else
  log "FALTA experimentos/post_acople_grupos.sh ejecutable: no se corren los pasos 2 y 3"
fi
date '+%F %T' > "$RAIZ/acople/TERMINADO_13nov"
log "fin"
