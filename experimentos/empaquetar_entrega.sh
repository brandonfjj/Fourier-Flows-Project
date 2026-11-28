#!/usr/bin/env bash
# Arma la carpeta de entrega (codigo + resultados livianos, SIN los datos confidenciales) y, opcionalmente, el .zip.
# Solo COPIA: no modifica ni borra nada del repo ni de results/.
#
# Uso:
#   experimentos/empaquetar_entrega.sh [--destino DIR] [--dry-run] [--zip]
#     --destino  carpeta de salida (por defecto: ../entrega_fourier_flows, fuera del repo)
#     --dry-run  solo muestra que se copiaria y cuanto pesa
#     --zip      ademas crea DIR.zip
#
# Estructura: DIR/Fourier-flows/ con la misma forma del repo, para que los scripts
# (ROOT = parents[N]) encuentren data/ y results/ sin cambios. Para reproducir, se coloca el CSV en data/.
# Este script no se incluye en la entrega (solo la arma).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DESTINO="$(dirname "$ROOT")/entrega_fourier_flows"
DRY=0
ZIP=0
while [ $# -gt 0 ]; do
  case "$1" in
    --destino) DESTINO="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    --zip) ZIP=1; shift ;;
    *) echo "Opcion desconocida: $1" >&2; exit 1 ;;
  esac
done
PY="$HOME/miniconda3/envs/py36_ff/bin/python"

# Filtros de results/ (orden importa: el primer patron que coincide gana)
FILTROS=(
  # Pesados y regenerables: ventanas sinteticas y checkpoints
  --include='/informe/datos/*.npz'      # pequenos (~4 MB) y los usan las figuras del informe
  --exclude='*.npz'
  --exclude='*.pt'
  # Marcas de proceso (archivos vacios de "termino")
  --exclude='TERMINADO*'
  --exclude='LISTO_*'
  # Notas de trabajo y de bitacora (no son resultados)
  --exclude='/informe/informe_tarea_*.md'
  --exclude='/acople/informe_tarea_*.md'
  --exclude='/informe/cronologia_nov.md'
  --exclude='/diagnosticos/informe_retos.md'
  --exclude='__pycache__/'
)

cd "$ROOT"
if [ -n "$(git status --porcelain)" ]; then
  echo "AVISO: hay cambios sin commit; git archive usa HEAD ($(git rev-parse --short HEAD)) y no los incluye."
fi

if [ "$DRY" = 1 ]; then
  echo "== Prueba (no se copia nada) =="
  echo "Destino: $DESTINO"
  echo "Codigo (git archive HEAD $(git rev-parse --short HEAD), rama $(git branch --show-current)): $(git ls-files | wc -l) archivos"
  echo "Datos: no se incluyen (confidenciales)"
  echo "== results/ con filtros =="
  rsync -an --prune-empty-dirs --stats "${FILTROS[@]}" results/ /nonexistent_dummy/ 2>/dev/null \
    | grep -E 'Number of regular files transferred|Total transferred file size' || true
  echo "== Tamano por carpeta de results/ (filtrado) =="
  rsync -an --prune-empty-dirs --out-format='%l %n' "${FILTROS[@]}" results/ /nonexistent_dummy/ 2>/dev/null \
    | awk '$2 !~ /\/$/ {split($2,a,"/"); d=(a[2]=="")?"(raiz)":a[1]; s[d]+=$1; n[d]++}
           END {for (d in s) printf "%8.1f MB %5d arch.  %s\n", s[d]/1e6, n[d], d}' | sort -rn
  exit 0
fi

if [ -e "$DESTINO" ]; then
  echo "ERROR: $DESTINO ya existe; no se sobrescribe. Muevalo o elija otro --destino." >&2
  exit 1
fi

DIR="$DESTINO/Fourier-flows"
mkdir -p "$DIR"
echo "1/2 Codigo (git archive HEAD)..."
git archive --format=tar HEAD -- . ":(exclude)experimentos/empaquetar_entrega.sh" | tar -x -C "$DIR"
git rev-parse HEAD > "$DIR/COMMIT.txt"
echo "2/2 Resultados (filtrados)..."
rsync -a --prune-empty-dirs "${FILTROS[@]}" results/ "$DIR/results/"
echo "Listo: $(du -sh "$DESTINO" | cut -f1) en $DESTINO"

if [ "$ZIP" = 1 ]; then
  ZIPF="$DESTINO.zip"
  if [ -e "$ZIPF" ]; then echo "ERROR: $ZIPF ya existe; no se sobrescribe." >&2; exit 1; fi
  "$PY" - "$DESTINO" "$ZIPF" <<'EOF'
import os, sys, zipfile
src, out = sys.argv[1], sys.argv[2]
base = os.path.dirname(os.path.abspath(src))
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for d, _, fs in os.walk(src):
        for f in sorted(fs):
            p = os.path.join(d, f)
            z.write(p, os.path.relpath(p, base))
print("Zip: %s (%.1f MB)" % (out, os.path.getsize(out) / 1e6))
EOF
fi
