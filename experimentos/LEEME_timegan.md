# Ventanas del TimeGAN para la comparación completa

`synthetic_pmu_data.csv` (salida de `data_out.py`) solo guarda un valor por ventana (la posición 0), así que no sirve
para rugosidad, espectro, desfases, PCA de ventanas, discriminativa ni predictiva (ver
`results/acople/tabla_timegan_parcial.md`). Para esas métricas hacen falta las ventanas completas del TimeGAN.

## Formato esperado

- Un archivo `.npy` (`np.save`), `float32` o `float64`, forma **(N, 48, 20)**, sin NaN.
- N: cualquiera. `main_timegan.py` genera una ventana por ventana real: N = 19 953. Con N ≥ 19 483 la
  discriminativa usa el mismo tamaño que FF (14 625 de entrenamiento y 4 858 de prueba); con menos ventanas se
  submuestrean los reales, igual que con la candidata s1 y s2.
- Orden de los 20 canales = columnas 1 a 20 del CSV de datos = `CANALES` de `pmu_pipeline.py` = orden del TimeGAN
  (`FEATURES_MAP` de `timegan.py`):
  `BUS10Va, BUS10Vb, BUS10Vc, BUS14Va, BUS14Vb, BUS14Vc, L2Ia_FLT, L2Ib_FLT, L2Ic_FLT, L2In_FLT, L2Va_FLT, L2Vb_FLT,
  L2Vc_FLT, L4Ia_FLT, L4Ib_FLT, L4Ic_FLT, L4In_FLT, L4Va_FLT, L4Vb_FLT, L4Vc_FLT`.
- Escala (`--escala`):
  - `01` (por defecto): la de `generated_data` tal como sale de `timegan()`: (x − min)/(max − min + 1e-7), con el
    min y el max de toda la serie (20 001 filas) por canal (`MinMaxScaler` de `data_loading.py`), sin recortar.
    Los scripts la pasan a unidades físicas con x = s·(max − min + 1e-7) + min.
  - `fisica`: si ya se desnormalizaron. `data_out.py` desnormaliza con s·(max − min) + min (sin el 1e-7); la
    diferencia es ≤ 1e-7 en unidades físicas y no importa.
- El orden de las ventanas da igual: ninguna métrica usa el índice temporal de las ventanas sintéticas.

## De qué variable sacarlas (antes de `data_out.py`)

En `main_timegan.py` del TimeGAN:

```python
generated_data = timegan(ori_data, parameters, ori_labels)   # lista de 19 953 arreglos (48, 20) en [0, 1]
# agregar AQUÍ, antes de export_to_csv:
np.save('generated_data.npy', np.asarray(generated_data, dtype=np.float32))
export_to_csv(generated_data, 'synthetic_pmu_data.csv')
```

`export_to_csv` se queda solo con `seq[0, :]` de cada ventana (más la cola de la última) y descarta el resto; por eso
el arreglo hay que guardarlo antes. Todas las ventanas miden 48 (`ori_time` = 48 en todas), así que
`np.asarray(generated_data)` da (19 953, 48, 20).

- El código del TimeGAN **no se toca en este repo**: pedir a quien lo corre que agregue esa línea o que envíe el
  arreglo.
- Opcional: `np.save('generated_labels.npy', np.asarray(ori_labels))` (las etiquetas con que se condicionó cada
  ventana, en el mismo orden) por si se quiere comparar con y sin condición. La permutación con que
  `real_data_loading` baraja las ventanas reales es local y no se devuelve: sin cambiar `data_loading.py` no se puede
  saber de qué ventana real viene cada etiqueta.
- Recordar al comparar: el TimeGAN es condicional (recibe `Etiqueta`, que es un umbral sobre |BUS10Va|) y su salida
  pasa por una sigmoide (no puede salir de [0, 1]: el % fuera de rango no es comparable).

## Comando para correr todo

Requisito: que ya existan los resultados FF por grupo (`experimentos/post_acople_grupos.sh`, lo corre el orquestador
`lanzar_acople_grupos.sh`) y `results/metricas_tf/temporales_s0.csv`. Luego:

```bash
cd <raíz del repo>
setsid nohup experimentos/correr_timegan.sh /ruta/generated_data.npy 01 > /dev/null 2>&1 &
tail -F results/acople/timegan/correr_timegan.log
```

`correr_timegan.sh` escribe todo en `results/acople/timegan/` (aborta si ya tiene contenido; no sobrescribe nada):

| salida | qué es |
|---|---|
| `<G>/tabla_<g>.md/.csv`, `<G>/figs_<g>/` | `analisis_grupo.py --timegan`: la tabla de cada grupo de tensión (BUS10, BUS14, L2V, L4V) con la columna «TimeGAN» |
| `<G>/disc_<g>.csv`, `<G>/disc_<g>_h10.csv` | discriminativa de 3 canales (misma partición por bloques de tiempo); las filas FF se copian de los CSV existentes y solo se calculan las del TimeGAN (`metricas_tf/disc_grupo.py --fuentes timegan`), semillas del discriminador 0-2, hidden=1 y hidden=10 |
| `tabla_tensiones_timegan.md/.csv` | resumen de los 4 grupos (`analisis_grupo.py --resumen`) |
| `ruido/`, `figs_ruido/` | caracterización del ruido (`ruido_acople.py --timegan`) |
| `temporales_20canales.csv` | discriminativa y predictiva de 20 canales de la semana 11 (`metricas_tf/correr_metricas_tf.py --fuentes timegan`), semilla 0; las filas FF se copian de `results/metricas_tf/temporales_s0.csv` |

Tiempo estimado [hipótesis, por los tiempos de corridas anteriores]: discriminativa de 3 canales ~30 s por corrida
× 48 corridas ≈ 25 min; 20 canales ≈ 10 min; el resto ≈ 3 min. Total ≈ 40 min.

Comandos sueltos (si se quiere un solo paso):

```bash
PY=~/miniconda3/envs/py36_ff/bin/python
TG=/ruta/generated_data.npy
$PY experimentos/analisis_grupo.py --grupo BUS10 --b-parcial --timegan $TG --escala 01 --salida <carpeta>
$PY experimentos/metricas_tf/disc_grupo.py --grupo BUS10 --semilla 0 --fuentes timegan --timegan $TG --salida <csv>
$PY experimentos/ruido_acople.py --timegan $TG --salida <carpeta> --figs <carpeta>
$PY experimentos/metricas_tf/correr_metricas_tf.py --fuentes timegan --timegan $TG --salida <csv>
```

## Prueba del procedimiento (2026-11-13) [medido]

`experimentos/prueba_timegan.py --dir <carpeta temporal> --disc` guarda las ventanas de (b) BUS10 s0 en este formato
(BUS10Va/b/c = (b); los otros 17 canales = candidata s0, solo para completar la forma) y comprueba que la columna
«TimeGAN» sale igual a la de (b) con `--semillas 0`:

- `--escala fisica`: 74 de 74 métricas idénticas bit a bit; 0 de 39 celdas distintas en la tabla.
- `--escala 01`: 64 de 74 métricas idénticas bit a bit, el resto difiere a lo sumo 2.2e-16 (absoluta) / 1.7e-15
  (relativa) por el redondeo de ida y vuelta; 0 de 39 celdas distintas en la tabla.
- Discriminativa (hidden=1, 2000 it., semilla 0): TimeGAN = (b) = `results/acople/disc_bus10.csv` (0.046007 sin
  recorte, 0.054755 con recorte); real 0.015233 y barajado 0.115994, iguales al CSV existente.
- `ruido_acople.py --timegan`: el resumen del TimeGAN coincide en todas las columnas con el de (b) s0.
- `correr_metricas_tf.py --fuentes timegan`: prueba de humo (600 ventanas por lado, 50 iteraciones) sin errores.

## Ubicación de `synthetic_pmu_data.csv` (comparación parcial)

`experimentos/timegan_parcial.py` y los scripts de `experimentos/informe/` (`comun.py`, `verificar.py`) leen el CSV
viejo del TimeGAN desde:

1. la variable de entorno `TIMEGAN_CSV`, si está definida; si no,
2. `data/synthetic_pmu_data.csv`, relativo a la raíz del repo (`data/` y `*.csv` están en `.gitignore`: nunca se versiona).

`timegan_parcial.py` acepta además `--csv-timegan <ruta>`, que tiene prioridad. Si el archivo no existe, los scripts
se detienen con un mensaje que lo dice. Ejemplo:

```bash
export TIMEGAN_CSV=/ruta/a/la/copia/del/TimeGAN/synthetic_pmu_data.csv
~/miniconda3/envs/py36_ff/bin/python experimentos/timegan_parcial.py --sobrescribir
```

No se guarda en el repositorio ninguna ruta local de la copia del TimeGAN.
