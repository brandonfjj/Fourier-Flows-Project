#!/usr/bin/env bash
# lanzar_acople_noche.sh -- 12 corridas acopladas (4 grupos x semillas 0-2), 3 simultaneas, 4 hilos cada una.
# Orden: BUS10 s0,s1,s2; BUS14 s0, L2V s0, L4V s0; BUS14 s1, L2V s1, L4V s1; BUS14 s2, L2V s2, L4V s2.
# Al final: evaluar_acople.py por grupo, results/acople/resumen_noche.md y results/acople/TERMINADO.
# Desacoplado de la terminal:  setsid nohup experimentos/lanzar_acople_noche.sh > /dev/null 2>&1 &
# Variables (para pruebas):  EPOCAS=8000  SOLO="BUS10:0 BUS10:1" (grupo:semilla; vacio = las 12)
#                            PRUEBA=1 -> todo dentro de una carpeta temporal results/tmp_prueba_acople_XXXXXX (se imprime)
# Si una corrida falla, se anota y siguen las demas. No borra nada.
set -u
cd "$(dirname "$0")/.." || exit 1
REPO=$(pwd)
PY="$HOME/miniconda3/envs/py36_ff/bin/python"
EPOCAS="${EPOCAS:-8000}"
SOLO="${SOLO:-}"
ORDEN="BUS10:0 BUS10:1 BUS10:2 BUS14:0 L2V:0 L4V:0 BUS14:1 L2V:1 L4V:1 BUS14:2 L2V:2 L4V:2"

canales_de() {
  case "$1" in
    BUS10) echo "BUS10Va,BUS10Vb,BUS10Vc";;
    BUS14) echo "BUS14Va,BUS14Vb,BUS14Vc";;
    L2V)   echo "L2Va_FLT,L2Vb_FLT,L2Vc_FLT";;
    L4V)   echo "L4Va_FLT,L4Vb_FLT,L4Vc_FLT";;
    *) return 1;;
  esac
}

if [ "${1:-}" != "--una" ]; then
  if [ "${PRUEBA:-0}" = "1" ]; then RAIZ=$(mktemp -d "$REPO/results/tmp_prueba_acople_XXXXXX"); else RAIZ="$REPO/results"; fi
else
  RAIZ="$RAIZ"
fi
export RAIZ EPOCAS REPO PY
mkdir -p "$RAIZ/acople" "$RAIZ/runs"
LOG="$RAIZ/acople/noche.log"
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }

# ---------------- modo worker: una corrida ----------------
if [ "${1:-}" = "--una" ]; then
  g="$2"; s="$3"
  d="$RAIZ/runs/acople_${g}_s${s}"
  ch=$(canales_de "$g") || { log "grupo desconocido $g"; exit 0; }
  if [ -e "$d" ] && [ -n "$(ls -A "$d" 2>/dev/null)" ]; then log "OMITIDA $g s$s: $d ya tiene contenido"; exit 0; fi
  mkdir -p "$d"
  { git -C "$REPO" rev-parse HEAD; git -C "$REPO" status --short; } > "$d/git.txt" 2>&1
  cmd="OMP_NUM_THREADS=4 $PY experimentos/pmu_pipeline.py --grupo $ch --hilos 4 --semilla $s --lr 5e-5 --gamma 1.0 --epocas $EPOCAS --paso 5 --n_muestras 19953 --guardar-en 2000,4000 --display 200 --guardar-pesos --salida $d/pmu_sintetico.npz"
  [ "$EPOCAS" -le 4000 ] && cmd=$(echo "$cmd" | sed 's/ --guardar-en 2000,4000//')   # solo pruebas cortas
  echo "$cmd" > "$d/comando.txt"
  echo "inicio=$(date '+%F %T')" > "$d/estado.txt"
  log "INICIO $g s$s"
  OMP_NUM_THREADS=4 "$PY" experimentos/pmu_pipeline.py --grupo "$ch" --hilos 4 --semilla "$s" --lr 5e-5 --gamma 1.0 \
    --epocas "$EPOCAS" --paso 5 --n_muestras 19953 $( [ "$EPOCAS" -gt 4000 ] && echo "--guardar-en 2000,4000" ) \
    --display 200 --guardar-pesos --salida "$d/pmu_sintetico.npz" > "$d/pipeline.log" 2>&1
  rc=$?
  { echo "fin=$(date '+%F %T')"; echo "codigo=$rc"; } >> "$d/estado.txt"
  if [ $rc -ne 0 ] || [ ! -f "$d/pmu_sintetico.npz" ]; then log "FALLO $g s$s (codigo $rc, ver $d/pipeline.log)"; else log "FIN $g s$s ok"; fi
  exit 0
fi

# ---------------- modo principal ----------------
log "=== inicio de la noche | EPOCAS=$EPOCAS SOLO='$SOLO' RAIZ=$RAIZ ==="
cola=""
for it in $ORDEN; do
  if [ -n "$SOLO" ]; then case " $SOLO " in *" $it "*) ;; *) continue;; esac; fi
  cola="$cola${it%%:*} ${it##*:}"$'\n'
done
printf '%s' "$cola" | xargs -P 3 -L 1 "$REPO/experimentos/lanzar_acople_noche.sh" --una
log "todas las corridas terminaron; evaluando"

grupos=""; semillas=""
for it in $ORDEN; do
  if [ -n "$SOLO" ]; then case " $SOLO " in *" $it "*) ;; *) continue;; esac; fi
  g=${it%%:*}; s=${it##*:}
  case ",$grupos," in *",$g,"*) ;; *) grupos="$grupos${grupos:+,}$g";; esac
  case ",$semillas," in *",$s,"*) ;; *) semillas="$semillas${semillas:+,}$s";; esac
done
for g in ${grupos//,/ }; do
  args=""
  for s in ${semillas//,/ }; do
    f="$RAIZ/runs/acople_${g}_s${s}/pmu_sintetico.npz"
    [ -f "$f" ] && args="$args --conjunto acop_s$s=$f"
  done
  if [ -z "$args" ]; then log "EVALUACION $g: sin corridas terminadas"; continue; fi
  if "$PY" experimentos/evaluar_acople.py --grupo "$(canales_de "$g")" --salida "$RAIZ/acople/$g" $args \
       > "$RAIZ/acople/evaluar_$g.log" 2>&1; then log "EVALUACION $g ok"; else log "EVALUACION $g FALLO (ver evaluar_$g.log)"; fi
done
if "$PY" experimentos/resumen_acople.py "$RAIZ" "$grupos" "$semillas" >> "$LOG" 2>&1; then log "resumen escrito"; else log "RESUMEN FALLO"; fi
touch "$RAIZ/acople/TERMINADO"
log "=== fin de la noche ==="
