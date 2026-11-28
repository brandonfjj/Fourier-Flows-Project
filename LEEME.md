# Fourier Flows para datos sintéticos de µPMU

Investigación 2 (Proyecto Eléctrico, Escuela de Ingeniería Eléctrica, UCR). Se implementa Fourier Flows
(Alaa et al., ICLR 2021) para generar ventanas sintéticas de señales de µPMU simuladas en HYPERSIM y se compara
con un TimeGAN con restricciones físicas.

**Pregunta:** ¿Fourier Flows logra igual o mejor calidad que el TimeGAN con una implementación más simple?
Las métricas son temporales (discriminativa y predictiva), estadísticas y espectrales.

Este repositorio parte de <https://github.com/ahmedmalaa/Fourier-flows>. El `README.md` en inglés es el del
repositorio original; este `LEEME.md` describe el trabajo del proyecto.

## Por dónde empezar

Los resultados finales (figuras, tablas y números citados en el informe y el póster) están en `results/informe/`:

| Archivo o carpeta | Contenido |
|---|---|
| `results/informe/LEEME.md` | Descripción de cada figura y tabla, y notas metodológicas |
| `results/informe/figs/` | Figuras del informe (`F_*`, PDF vectorial y PNG de 300 dpi) |
| `results/informe/figs_poster/` | Figuras del póster (`P_*`) |
| `results/informe/tablas/` | Tablas en LaTeX (booktabs) y en Markdown |
| `results/informe/numeros_clave.md` | Números citados en el texto, con su archivo de origen |
| `results/informe/verificacion.md` | Recálculo independiente de cinco números y revisión de las tablas `.tex` |
| `results/informe/REPRODUCIR.md` | Comandos para regenerar cada entrenamiento, figura y tabla |

## Modelos comparados

| Nombre | Descripción | Corridas (`results/runs/`) |
|---|---|---|
| Línea base por canal | Un flujo univariado por canal (20 canales), tasa 1e-4 con decaimiento 0.999 por paso, 2000 épocas | `s0_e2000_lr1e-4_p5_orig`, `s0_..._rep`, `s1_..._base`, `s2_..._base` |
| Candidata por canal | Igual, con tasa constante 5e-5 y 8000 épocas (resultado de los experimentos de convergencia) | `candidata_s0` a `candidata_s2` |
| (a) DFT 147 | Las tres fases de un grupo concatenadas en una sola DFT de 147 muestras | `acople_<grupo>_s<semilla>` |
| (b) DFT por fase | Una DFT de 49 por fase y los espectros concatenados (**modelo principal**, `ff_fase.py`) | `acoplefft_<grupo>_s<semilla>` |
| TimeGAN | Comparación parcial con la salida disponible (`synthetic_pmu_data.csv`), sin reentrenarlo | `results/acople/tabla_timegan_parcial.md` |

Grupos de tres fases: BUS10, BUS14, L2V y L4V. Semillas 0, 1 y 2. Ventanas de 48 muestras, como en el TimeGAN; Fourier Flows se entrena con paso 5 entre
ventanas (el TimeGAN usa paso 1).

## Código

**Del repositorio original, sin modificar:** `SequentialFlows.py`, `run_experiment_2.py`, `data_loading.py`,
`filters/`, `fourier/`, `metrics/`, `models/`, `utils/`, `data/synthetic.py`, el cuaderno `ICLR 2021 - Experiment 1.ipynb`,
`README.md`, `environment.yml` y `requirements.txt`. Solo se amplió `.gitignore`.

**Nuevo en este proyecto:**

| Archivo o carpeta | Función |
|---|---|
| `ff_safe.py` | `FourierFlowSafe`: piso de 1e-6 a la desviación espectral (evita NaN al normalizar) y decaimiento de la tasa configurable (`gamma`) |
| `ff_fase.py` | `FourierFlowFase`: una DFT por fase para el acople de las tres fases (modelo (b)) |
| `experimentos/pmu_pipeline.py` | Entrenamiento y muestreo (por canal o por grupo de fases), salida desnormalizada |
| `experimentos/README.md` | Guía del pipeline por canal (validación, figuras, lanzar una corrida) |
| `experimentos/diag_retos.py`, `lanzar_retos.sh`, `analisis_retos.py` | Diagnósticos y experimentos de convergencia, normalización y paso entre ventanas |
| `experimentos/analisis_grupo.py`, `evaluar_acople.py`, `ruido_acople.py`, `timegan_parcial.py` | Análisis del acople de fases y comparación con el TimeGAN |
| `experimentos/metricas_tf/` | Métricas discriminativa y predictiva del TimeGAN adaptadas, con partición por bloques de tiempo (ver su `LEEME.md`) |
| `experimentos/informe/` | Cálculos, figuras, tablas y verificación del informe final |
| `experimentos/LEEME_timegan.md` | Notas sobre el código y la salida del TimeGAN |
| `experimentos/exploratorios/` | Primeras pruebas y versiones antiguas de los scripts |

## Resultados (`results/`)

| Carpeta | Contenido |
|---|---|
| `informe/` | Material final (ver arriba) |
| `runs/` | Una carpeta por entrenamiento: configuración (`.json`, `comando.txt`), registros de pérdida por canal, validación y figuras (ver `runs/LEEME.txt`) |
| `agregados/` | Línea base: agregados de las semillas 0-2 |
| `diagnosticos/` | Diagnósticos sin entrenar: fuera de rango, normalización, paso entre ventanas y convergencia |
| `retos/` | Experimentos E1, E1b, E2c y E3; tablas y figuras en `retos/analisis/` |
| `candidata/` | Candidata por canal frente a la línea base |
| `acople/` | Acople de fases (a) y (b) por grupo, ruido, métrica discriminativa de 3 canales y comparación parcial con el TimeGAN |
| `metricas_tf/` | Métricas discriminativa y predictiva de 20 canales |
| `pruebas/`, `exploratorios/` | Pruebas de humo y estudios previos (ver `exploratorios/LEEME.txt`) |

**No se incluyen** las ventanas sintéticas completas (`pmu_sintetico*.npz`) ni los pesos de los modelos (`*.pt`),
por tamaño: se regeneran con los comandos de `comando.txt`. Sí se incluyen los `.npz` pequeños de
`results/informe/datos/` que usan las figuras.

## Datos

Los datos son confidenciales y **no se incluyen**. Para volver a correr los scripts:

- `data/PMU_AlexyDonald2.csv`: 20 001 filas, 23 columnas (`Time`, 20 señales, `EstadoEtiqueta1`, `Etiqueta`), 20 kHz.
  sha256 `40b3fb8c4544aa5ca7d1980d4a54719df9d7741c0563e6340660ae2b813eb21b`.
- Salida del TimeGAN (`synthetic_pmu_data.csv`): ruta en la variable de entorno `TIMEGAN_CSV`
  (por defecto `data/synthetic_pmu_data.csv`).

## Entorno

Conda con Python 3.6.13, PyTorch 1.3.1 (CPU) y TensorFlow 1.15.5 (solo para `experimentos/metricas_tf/`).
Los scripts calculan la raíz del repositorio a partir de su propia ubicación. Los tiempos medidos de cada
entrenamiento están en `results/informe/tablas/T_tiempos.md`.
