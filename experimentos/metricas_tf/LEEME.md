# metricas_tf

Copias adaptadas de las metricas discriminativa y predictiva del TimeGAN (los originales no se tocan) y el script
que las corre con una particion por bloques de tiempo.

- `utils.py`: copia sin cambios (salvo fin de linea).
- `discriminative_metrics.py`, `predictive_metrics.py`: adaptadas; los cambios estan en el docstring de cada funcion.
- `particion.py`: ventanas de 48 (19 953), normalizacion igual a la del TimeGAN, bloques de prueba y comprobaciones.
  `python particion.py` imprime la particion.
- `correr_metricas_tf.py`: discriminativa y predictiva para real, barajado, ff_base y ff_candidata.
  `--dry-run` lista las corridas, `--humo` hace la prueba de humo (~6 s). Reanuda si el CSV existe.

Entorno: `~/miniconda3/envs/py36_ff/bin/python` (TF 1.15.5). Exportar `TF_CPP_MIN_LOG_LEVEL=3` para menos ruido.
