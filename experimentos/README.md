# Experimentos: Fourier Flows para datos sintéticos de PMU

Scripts de la Investigación 2 (Proyecto Eléctrico, UCR). Aplican Fourier Flows (Alaa, ICLR 2021) a señales de
µPMU simuladas, para compararlo con un TimeGAN con restricciones físicas. El modelo base es el del repositorio
original (`SequentialFlows.py`), que no se modifica. Aquí se usan dos subclases de la raíz del repositorio:

- `ff_safe.py` (`FourierFlowSafe`): evita una división por cero al normalizar el espectro y permite elegir el
  decaimiento de la tasa de aprendizaje (`gamma`). Se usa en los modelos por canal y en el acople (a).
- `ff_fase.py` (`FourierFlowFase`): una DFT de 49 por fase y los espectros concatenados. Es el acople (b),
  el modelo principal.

**Los datos (`data/PMU_AlexyDonald2.csv`) son confidenciales y no están en el repositorio.** Todo lo que se genera
a partir de ellos va a `results/`, que está ignorado por git.

## Requisitos

- Entorno conda con Python 3.6, PyTorch 1.3.1 y numpy/pandas/matplotlib de esa época (`py36_ff`).
  Las métricas de `metricas_tf/` necesitan además TensorFlow 1.15.
- El CSV de datos en `data/PMU_AlexyDonald2.csv`. Para la comparación con el TimeGAN, su salida
  `synthetic_pmu_data.csv` en la variable de entorno `TIMEGAN_CSV` (ver `LEEME_timegan.md`).
- Los scripts calculan la raíz del repositorio a partir de su propia ubicación, así que se pueden ejecutar
  desde cualquier carpeta.
- Los comandos exactos de cada entrenamiento, figura y tabla del informe están en `results/informe/REPRODUCIR.md`.

## Etapas y scripts

### 1. Pipeline por canal (línea base)

| Script | Función |
|---|---|
| `pmu_pipeline.py` | Entrena y muestrea: un flujo por canal (20 canales) o un grupo de tres fases (`--grupo`, `--grupo-modo concat` = acople (a), `dft_fase` = acople (b)); guarda el sintético desnormalizado |
| `validar_salida.py` | Integridad, rango, estadísticos, rugosidad y distancia espectral por canal |
| `graficas_comparacion.py` | Figuras real frente a sintético (ventanas, PCA, espectro, histogramas, métricas) |
| `listar_corridas.py` | Tabla resumen de todas las corridas (`results/corridas.csv`) |
| `correr_corrida.sh` | Encadena los cuatro pasos anteriores en una carpeta por corrida |
| `analisis_rep.py` | Reproducibilidad (corrida repetida con la misma semilla) y métricas de una corrida |
| `agregar_semillas.py`, `metricas_semillas.py`, `fig_agregados.py` | Semillas 0, 1 y 2 de la línea base: media ± desviación y figuras (`results/agregados/`) |

### 2. Retos: convergencia, normalización y paso entre ventanas

| Script | Función |
|---|---|
| `diag_retos.py` | Diagnósticos sin entrenar: fuera de rango, normalización, paso 1 frente a 5, convergencia (`results/diagnosticos/`) |
| `lanzar_retos.sh` | Experimentos E1 (8000 épocas), E1b (tasa constante), E2c (z-score) y E3 (paso 1) en `results/retos/` |
| `analisis_retos.py` | Tablas y figuras de los experimentos frente a la línea base (`results/retos/analisis/`) |
| `fig_exposicion_fuera.py`, `figs_exposicion.py` | Figuras simples para la exposición de 5 minutos |
| `analisis_candidata.py`, `analisis_candidata_semillas.py` | Candidata por canal (5e-5 constante, 8000 épocas) frente a la línea base (`results/candidata/`) |

### 3. Acople de las tres fases

| Script | Función |
|---|---|
| `prueba_acople.py` | Pruebas sin entrenar del modo de grupo (ida y vuelta de la normalización y de las ventanas) |
| `lanzar_acople_noche.sh` | Acople (a), 4 grupos × semillas 0-2 |
| `lanzar_acople_fase.sh`, `lanzar_acople_grupos.sh` | Acople (b) en BUS10 y en BUS14, L2V y L4V |
| `evaluar_acople.py`, `resumen_acople.py` | Métricas del acople por grupo y resumen de las corridas (a) |
| `analisis_bus10.py`, `analisis_grupo.py` | Fuera de rango por fase, similitud estadística, desfases y tablas por grupo (`results/acople/`) |
| `lanzar_bus10_final.sh`, `post_acople_grupos.sh` | Encadenan los análisis de cada grupo cuando terminan las corridas |
| `ruido_acople.py` | Rugosidad y espectro de alta frecuencia (temblor) de los sintéticos (`results/acople/ruido/`) |

### 4. Comparación con el TimeGAN y métricas temporales

| Script | Función |
|---|---|
| `metricas_tf/` | Métricas discriminativa y predictiva del TimeGAN adaptadas, con partición por bloques de tiempo (ver `metricas_tf/LEEME.md`) |
| `timegan_parcial.py` | Comparación parcial con `synthetic_pmu_data.csv` (un valor por ventana: distribuciones, correlaciones e identidades) |
| `correr_timegan.sh`, `prueba_timegan.py` | Agregan la columna del TimeGAN a las tablas si se consiguen sus ventanas (N, 48, 20), y prueban ese procedimiento |

### 5. Informe final (`informe/`)

| Script | Función |
|---|---|
| `informe/calculos.py` | Cálculos para el informe (ruido absoluto, componentes simétricas, ventanas tipo falla) |
| `informe/figuras.py`, `informe/secuencias_falla_figs.py` | Figuras del informe y del póster |
| `informe/tablas.py` | Tablas en LaTeX y Markdown y `numeros_clave.md` |
| `informe/verificar.py` | Recálculo independiente de cinco números y revisión de las tablas `.tex` |
| `informe/comun.py` | Utilidades compartidas (colores, zonas sanas, ajuste de la senoide) |

Orden: `calculos.py` → `figuras.py` → `tablas.py` → `verificar.py`. Salida en `results/informe/` (ver su `LEEME.md`).

### Estudios previos y diagnósticos de los datos

| Script | Función |
|---|---|
| `pmu_nominal2.py`, `ring_test.py` | Ventanas de un ciclo (401 muestras) en la zona sana; anillo de la fundamental |
| `pmu_aligned.py`, `pmu_semillas.py` | Ventanas alineadas a un cruce por cero; variabilidad entre semillas |
| `pmu_3fases.py`, `analisis_3fases.py`, `control_independencia.py`, `fig_desfases.py` | Tres fases con un flujo por canal: desfases y componentes simétricas |
| `ff48_prueba.py`, `fig_ff48.py` | Primera prueba con ventanas de 48 muestras |
| `diag_picos.py`, `diag_canales.py`, `diag_l4_tramos.py`, `fig_eventos.py` | Pico por ciclo (falla y sobretensión), fasores de los grupos trifásicos, tramos sanos de L4 y figura de los eventos |
| `exploratorios/` | Primeras pruebas y versiones antiguas |

Las salidas de los estudios previos están en `results/exploratorios/` (ver su `LEEME.txt`).

## Resultados

```
results/                     (no versionado)
├── runs/<id>/               una carpeta por entrenamiento completo (ver runs/LEEME.txt)
├── agregados/               línea base: semillas 0-2
├── diagnosticos/            diagnósticos de los retos (sin entrenar)
├── retos/                   experimentos E1, E1b, E2c, E3 y su análisis
├── candidata/               candidata por canal frente a la línea base
├── acople/                  acople (a) y (b) por grupo, ruido, discriminativa y comparación con el TimeGAN
├── metricas_tf/             métricas discriminativa y predictiva de 20 canales
├── informe/                 figuras, tablas y números del informe final
├── pruebas/                 pruebas cortas del pipeline
├── exploratorios/           salidas de los estudios previos, una carpeta por estudio
└── corridas.csv             tabla generada por listar_corridas.py
```

Las corridas de `correr_corrida.sh` se identifican como `s<semilla>_e<épocas>_lr<lr>_p<paso>_<etiqueta>`, por
ejemplo `s0_e2000_lr1e-4_p5_orig`. Las demás se nombran por modelo: `candidata_s<semilla>`,
`acople_<grupo>_s<semilla>` (a) y `acoplefft_<grupo>_s<semilla>` (b). Cada carpeta de corrida contiene el sintético
(`pmu_sintetico.npz` y su `.json` con la configuración), los registros (`pipeline.log`, `comando.txt` y la pérdida
por canal o grupo), la validación y, en las corridas por canal, las figuras (`figs/`).

## Lanzar una corrida por canal

```bash
# Ensayo: muestra la carpeta y los comandos sin ejecutar nada
experimentos/correr_corrida.sh --etiqueta s1 --semilla 1 --dry-run

# Corrida real en segundo plano (unos 23 min con 6 procesos, 2000 épocas)
nohup experimentos/correr_corrida.sh --etiqueta s1 --semilla 1 > /dev/null 2>&1 &

# Seguir el avance (Ctrl+C sale del visor, no detiene la corrida)
tail -F results/runs/s1_e2000_lr1e-4_p5_s1/corrida.log
```

Opciones: `--semilla`, `--epocas`, `--lr`, `--paso`, `--workers`, `--n_muestras`, `--etiqueta` (obligatoria) y
`--dry-run`. El script se detiene en el primer paso que falle y no sobrescribe una carpeta que ya tenga contenido.
Las corridas de la candidata y del acople usan `pmu_pipeline.py` directamente, con opciones que `correr_corrida.sh`
no pasa (`--gamma`, `--grupo`, `--grupo-modo`, `--hilos`, `--guardar-en`); sus comandos están en `comando.txt` y en
`results/informe/REPRODUCIR.md`.

Con la misma semilla y configuración el resultado es idéntico bit a bit; para medir la variabilidad entre
corridas hay que cambiar la semilla.

## Listar las corridas

```bash
python experimentos/listar_corridas.py
```

Imprime una línea por corrida (fecha, parámetros, forma, tiempo, reintentos, pérdida final media y si tiene
validación y figuras) y la guarda en `results/corridas.csv`.
