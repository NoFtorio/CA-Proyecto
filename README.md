# Análisis Paralelo y Distribuido de Reseñas de Amazon Electronics

Proyecto académico de **Cómputo Avanzado** sobre análisis masivo de texto del corpus **Amazon Reviews 2023 (categoría `Electronics`)**, ejecutado en Linux/WSL2 (Debian, Python 3.13, OpenMPI) bajo tres paradigmas de ejecución con **equivalencia determinista exacta**:

1. **Secuencial** (`src/secuencial.py`, $p = 1$).
2. **Paralelo en memoria compartida** (`src/paralelo_procesos.py`, `multiprocessing.Pool`, $p \in \{1, 2, 4, 8\}$).
3. **Distribuido por paso de mensajes** (`src/paralelo_mpi.py`, `mpi4py` / OpenMPI con `scatter`, `reduce` y `gather`, $p \in \{1, 2, 4, 8\}$).

El pipeline procesa archivos JSONL por bloques mediante particionado por rangos de bytes alineados a salto de línea (`\n`), ejecutando limpieza léxica, clasificación de sentimientos por diccionario, conteo de 1-, 2- y 3-gramas, análisis de polaridad sobre 7 aspectos del dominio y tendencias temporales.

De forma aislada, el directorio `anexo_ml/` incluye un experimento comparativo en memoria sobre la subtarea de polaridad en el 100% de `I1` (50,000 reseñas), contrastando variantes léxicas frente al Transformer preentrenado `nlptown/bert-base-multilingual-uncased-sentiment` (GPU RTX 3050 Ti y CPU en muestra estratificada de 1,000 reseñas). *(Se descartó realizar fine-tuning con DistilBERT por relación costo/beneficio y enfoque de la asignatura.)*

---

## Estructura del proyecto

```text
CA-Proyecto/
├── src/                                    # Núcleo oficial secuencial, paralelo y utilidades
│   ├── __init__.py
│   ├── recursos.py                         # Carga de stopwords, lexicón y aspectos
│   ├── analisis.py                         # Limpieza, sentimiento, n-gramas, aspectos y tendencias
│   ├── particionador.py                    # Particionado por bytes alineado a '\n' y lectura por bloques
│   ├── secuencial.py                       # Implementación base en 1 proceso
│   ├── paralelo_procesos.py                # Implementación paralela con multiprocessing
│   ├── paralelo_mpi.py                     # Implementación distribuida con mpi4py (scatter/reduce/gather)
│   ├── validar.py                          # Validación 3-way de equivalencia exacta y métricas
│   ├── benchmark.py                        # Automatización del benchmark oficial (81 ejecuciones, reanudable)
│   ├── graficas.py                         # Generación de las 9 figuras oficiales (240 DPI)
│   └── data_prep/                          # Scripts de construcción e inspección de datos y recursos
│       ├── construir_instancias.py         # Descarga en streaming y muestreo anidado I1 ⊂ I2 ⊂ I3
│       ├── inspeccionar_instancias.py      # Auditoría de esquema, ratings, fechas y SHA-256
│       ├── construir_recursos_lexicos.py   # Generación y congelado de stopwords (NLTK) y lexicón (VADER)
│       ├── explorar_ngramas_i1.py          # Sondeo exploratorio en I1 para curación de aspectos
│       └── congelar_aspectos.py            # Validación y sellado de aspectos_electronics.json
├── configuracion/
│   └── config_experimento.json             # Parámetros de referencia del diseño experimental
├── recursos/                               # Recursos léxicos congelados y sellados (SHA-256)
│   ├── stopwords_en.txt                    # 195 stopwords NLTK (excluyendo not, no, nor, never)
│   ├── lexicon_sentimiento.json            # 7,206 términos VADER escalados ×10 a enteros [-39, +34]
│   ├── aspectos_electronics.json           # 7 aspectos del dominio (89 unigramas + 39 bigramas = 128)
│   ├── checksums_recursos.sha256           # Hashes SHA-256 de los 3 recursos congelados
│   ├── reporte_recursos_lexicos.json       # Auditoría de construcción de stopwords y lexicón
│   └── reporte_aspectos.json               # Auditoría de construcción del diccionario de aspectos
├── data/
│   └── instances/
│       ├── I1_electronics_50k.jsonl        # Incluida en Git (19.45 MB) para pruebas inmediatas
│       ├── checksums.sha256                # Hashes SHA-256 de I1, I2 e I3
│       └── dataset_build_report.json       # Reporte de extracción y muestreo (seed=42)
│       # I2_electronics_250k.jsonl (96.59 MB) e I3_electronics_1M.jsonl (387.97 MB)
│       # están excluidos en .gitignore; reconstruir con src/data_prep/construir_instancias.py
├── salidas/                                # Resultados agregados y benchmark oficial
│   ├── analisis_I1.json
│   ├── analisis_I2.json
│   ├── analisis_I3.json
│   ├── benchmark_crudo.csv                 # 81 corridas individuales (3 instancias × 9 configs × 3 reps)
│   └── benchmark_resumen.csv               # Promedios, std, desglose por fase, speedup y eficiencia
├── informe/
│   └── figuras/                            # 11 gráficas en alta resolución (240 DPI)
│       ├── 01_tiempos_ejecucion.png
│       ├── 02_speedup.png
│       ├── 02b_speedup_desglosado_modelos.png
│       ├── 03_eficiencia.png
│       ├── 04_desglose_fases_I1_I2_I3.png
│       ├── 05_sentimientos_matriz_I3.png
│       ├── 06_top_ngramas_I3.png
│       ├── 07_aspectos_polaridad_I3.png
│       ├── 08_tendencias_anuales_I3.png
│       ├── 09_anexo_pareto_calidad_vs_throughput_I1.png
│       └── 10_anexo_matrices_comparativas_I1.png
├── anexo_ml/                               # Anexo comparativo aislado (solo polaridad en RAM)
│   ├── __init__.py
│   ├── benchmark_dl.py                     # Evaluación léxicos vs. BERT preentrenado (GPU y CPU)
│   ├── graficas_dl.py                      # Generación de figuras 09 y 10 (240 DPI)
│   ├── requirements_anexo.txt              # Dependencias externas del anexo (PyTorch/Transformers)
│   └── salidas/
│       ├── benchmark_dl_crudo.csv
│       ├── benchmark_dl_resumen.csv
│       ├── metricas_dl.json
│       └── errores_compartidos.json
├── .gitignore
├── requirements.txt                        # Dependencias externas del núcleo oficial
└── README.md
```

---

## Requisitos e instalación

El proyecto está validado en **Linux / WSL2 (Debian)** con **Python 3.13** y **OpenMPI**.

### 1. Dependencias del sistema (Debian/Ubuntu)

```bash
sudo apt update
sudo apt install -y openmpi-bin libopenmpi-dev python3-venv python3-dev
```

### 2. Entorno virtual y dependencias del núcleo oficial

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Dependencias opcionales del anexo comparativo (`anexo_ml/`)

Solo necesarias si se desea ejecutar `anexo_ml/benchmark_dl.py`:

```bash
pip install -r anexo_ml/requirements_anexo.txt
```

> Para inferencia acelerada en GPU NVIDIA, instala `torch` desde el índice CUDA oficial compatible con tu controlador antes o en lugar del `torch` por defecto.

---

## Datos e instancias experimentales

Todas las instancias provienen de **Amazon Reviews 2023 (`Electronics.jsonl.gz`)**, saneadas en 5 campos (`text`, `rating`, `timestamp`, `parent_asin`, `category`) y construidas mediante muestreo determinista anidado sin reemplazo ($I_1 \subset I_2 \subset I_3$, `seed=42`).

| Instancia | Archivo | Reseñas | Tamaño | En repositorio Git |
| :--- | :--- | ---: | ---: | :--- |
| **I1 · Pequeña** | `data/instances/I1_electronics_50k.jsonl` | 50,000 | 19.45 MB | **Sí** (pruebas inmediatas) |
| **I2 · Mediana** | `data/instances/I2_electronics_250k.jsonl` | 250,000 | 96.59 MB | No (excluida en `.gitignore`) |
| **I3 · Grande** | `data/instances/I3_electronics_1M.jsonl` | 1,000,000 | 387.97 MB | No (excluida en `.gitignore`) |

### Reconstruir `I2` e `I3` (y verificar integridad)

Para pruebas rápidas **no hace falta descargar nada**: `I1_electronics_50k.jsonl` ya está incluido en el repositorio.

Para reconstruir `I2` e `I3` (streaming directo desde la URL oficial de Amazon Reviews 2023 o desde un archivo local descargado):

```bash
# Descarga directa en streaming (genera I1, I2 e I3 con seed=42 + checksums.sha256)
python3 src/data_prep/construir_instancias.py --out-dir data/instances --seed 42

# Alternativa usando un archivo local Electronics.jsonl.gz ya descargado
python3 src/data_prep/construir_instancias.py --local-file data/raw/Electronics.jsonl.gz --seed 42

# Inspeccionar las instancias y verificar hashes SHA-256
python3 src/data_prep/inspeccionar_instancias.py --dir data/instances --verify-hash
```

> Los recursos léxicos en `recursos/` ya están congelados y sellados con SHA-256. Si se requiriera regenerarlos desde cero, existen los scripts `src/data_prep/construir_recursos_lexicos.py`, `src/data_prep/explorar_ngramas_i1.py` y `src/data_prep/congelar_aspectos.py`.

---

## Ejecución y comandos CLI

Todos los comandos asumen ejecución desde la raíz del repositorio con el entorno virtual activado (`source .venv/bin/activate`).

### 1. Ejecución individual de cada paradigma

```bash
# Secuencial (default: --entrada data/instances/I1_electronics_50k.jsonl --bloque 5000)
python3 -m src.secuencial --entrada data/instances/I1_electronics_50k.jsonl --bloque 5000

# Multiprocessing (default: --entrada I1 --trabajadores 4 --bloque 5000)
python3 -m src.paralelo_procesos --entrada data/instances/I1_electronics_50k.jsonl --trabajadores 4 --bloque 5000

# MPI con mpi4py (nota: el --entrada por defecto de paralelo_mpi.py es I3; especificar I1 para prueba rápida)
mpiexec -n 4 python3 -m src.paralelo_mpi --entrada data/instances/I1_electronics_50k.jsonl --bloque 5000
```

> En equipos con 6 núcleos físicos (12 hilos lógicos), para lanzar `p = 8` ranks en OpenMPI usa `--use-hwthread-cpus` (tal como hace automáticamente `src/benchmark.py` cuando `procesos > 6`):
> `mpiexec --use-hwthread-cpus -n 8 python3 -m src.paralelo_mpi --entrada data/instances/I1_electronics_50k.jsonl`

### 2. Validación de equivalencia funcional exacta (3-way)

Comprueba igualdad exacta en los 8 campos de salida (`total_resenas`, `sentimientos`, `matriz_confusion`, `aspectos`, `tendencias`, `unigramas`, `bigramas` y `trigramas`) entre Secuencial, Multiprocessing y MPI, e imprime matriz de confusión y métricas del clasificador:

```bash
python3 -m src.validar --entrada data/instances/I1_electronics_50k.jsonl --procesos 4
```

### 3. Benchmark oficial y regeneración de gráficas

```bash
# Prueba rápida solo sobre I1 (1 repetición) en una carpeta aparte para no tocar salidas/
python3 -m src.benchmark --instancias I1 --trabajadores 1 2 4 --repeticiones 1 --bloque 5000 --salida salidas_prueba

# Benchmark completo oficial (81 ejecuciones: requiere I1, I2 e I3; soporta reanudación automática)
python3 -m src.benchmark --instancias I1 I2 I3 --trabajadores 1 2 4 8 --repeticiones 3 --bloque 5000 --salida salidas

# Regeneración de las 9 figuras oficiales (240 DPI)
python3 -m src.graficas --salidas salidas --figuras informe/figuras
```

### 4. Anexo comparativo aislado (`anexo_ml/`)

Evalúa únicamente polaridad en memoria sobre el 100% de `I1` (50,000 reseñas) más la referencia CPU de BERT sobre muestra estratificada (`--n-cpu 1000`):

```bash
# Benchmark del anexo (GPU CUDA + referencia CPU; añadir --forzar-cpu si no hay GPU NVIDIA)
python3 -m anexo_ml.benchmark_dl --instancias I1 --repeticiones 3 --n-cpu 1000 --reps-cpu 3 --semilla 42 --batch-gpu 64 --batch-cpu 32 --max-length 128 --salida anexo_ml/salidas

# Generación de las figuras 09 y 10 del anexo (240 DPI)
python3 -m anexo_ml.graficas_dl --instancia I1 --entrada anexo_ml/salidas --salida-figuras informe/figuras
```

---

## Resultados del benchmark oficial

Resumen verificado de las **81 ejecuciones oficiales** registradas en [salidas/benchmark_resumen.csv](salidas/benchmark_resumen.csv) (3 repeticiones por configuración, `tamano_bloque = 5000`). El speedup de cómputo puro se calcula como $S_{\text{comp}} = T_{\text{comp,sec}} / T_{\text{comp},p}$.

| Instancia | Estrategia | $p$ | Total (s) | I/O (s) | Cómputo (s) | Comm+Merge (s) | % Comm+Merge | $S_{\text{comp}}$ | $S_{\text{total}}$ | Eficiencia |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **I1 (50k)** | Secuencial | 1 | 4.11 ± 0.25 | 0.04 | 4.06 | 0.00 | 0.0% | 1.00× | 1.00× | 100.0% |
| | Multiprocessing | 1 | 5.55 ± 0.06 | 0.05 | 3.94 | 1.56 | 28.1% | 1.03× | 0.74× | 74.1% |
| | Multiprocessing | 2 | 3.55 ± 0.10 | 0.03 | 2.02 | 1.50 | 42.2% | 2.01× | 1.16× | 58.0% |
| | Multiprocessing | 4 | 2.53 ± 0.04 | 0.02 | 1.09 | 1.42 | 56.3% | 3.73× | 1.63× | 40.7% |
| | Multiprocessing | 8 | **2.38 ± 0.05** | 0.01 | 0.68 | 1.68 | 70.8% | **5.98×** | **1.73×** | 21.6% |
| | MPI (`mpi4py`) | 1 | 5.37 ± 0.07 | 0.05 | 3.99 | 1.33 | 24.7% | 1.02× | 0.76× | 76.5% |
| | MPI (`mpi4py`) | 2 | 3.57 ± 0.13 | 0.03 | 2.10 | 1.44 | 40.3% | 1.94× | 1.15× | 57.6% |
| | MPI (`mpi4py`) | 4 | 2.59 ± 0.02 | 0.02 | 1.13 | 1.45 | 56.0% | 3.60× | 1.58× | 39.6% |
| | MPI (`mpi4py`) | 8 | 2.55 ± 0.11 | 0.01 | 0.80 | 1.74 | 68.3% | 5.09× | 1.61× | 20.1% |
| **I2 (250k)** | Secuencial | 1 | 21.80 ± 0.32 | 0.23 | 21.56 | 0.00 | 0.0% | 1.00× | 1.00× | 100.0% |
| | Multiprocessing | 1 | 32.77 ± 1.03 | 0.22 | 24.13 | 8.42 | 25.7% | 0.89× | 0.67× | 66.5% |
| | Multiprocessing | 2 | 21.18 ± 0.20 | 0.12 | 11.77 | 9.29 | 43.9% | 1.83× | 1.03× | 51.5% |
| | Multiprocessing | 4 | 16.86 ± 0.32 | 0.07 | 7.09 | 9.69 | 57.5% | 3.04× | 1.29× | 32.3% |
| | Multiprocessing | 8 | 13.52 ± 0.46 | 0.05 | 4.04 | 9.43 | 69.7% | 5.33× | 1.61× | 20.2% |
| | MPI (`mpi4py`) | 1 | 29.87 ± 0.53 | 0.24 | 22.21 | 7.42 | 24.8% | 0.97× | 0.73× | 73.0% |
| | MPI (`mpi4py`) | 2 | 20.25 ± 0.64 | 0.13 | 11.73 | 8.39 | 41.4% | 1.84× | 1.08× | 53.8% |
| | MPI (`mpi4py`) | 4 | 14.66 ± 0.62 | 0.07 | 6.06 | 8.81 | 60.1% | 3.56× | 1.49× | 37.2% |
| | MPI (`mpi4py`) | 8 | **12.34 ± 0.16** | 0.05 | 3.66 | 8.78 | 71.2% | **5.90×** | **1.77×** | 22.1% |
| **I3 (1M)** | Secuencial | 1 | 93.08 ± 0.57 | 0.93 | 92.14 | 0.00 | 0.0% | 1.00× | 1.00× | 100.0% |
| | Multiprocessing | 1 | 127.92 ± 2.85 | 0.95 | 93.38 | 33.59 | 26.3% | 0.99× | 0.73× | 72.8% |
| | Multiprocessing | 2 | 82.41 ± 0.86 | 0.52 | 48.82 | 33.06 | 40.1% | 1.89× | 1.13× | 56.5% |
| | Multiprocessing | 4 | 61.59 ± 0.22 | 0.29 | 25.76 | 35.53 | 57.7% | 3.58× | 1.51× | 37.8% |
| | Multiprocessing | 8 | **58.51 ± 1.80** | 0.18 | 16.15 | 42.18 | 72.1% | **5.70×** | **1.59×** | 19.9% |
| | MPI (`mpi4py`) | 1 | 126.38 ± 9.21 | 1.16 | 92.10 | 33.11 | 26.2% | 1.00× | 0.74× | 73.7% |
| | MPI (`mpi4py`) | 2 | 79.33 ± 0.42 | 0.53 | 47.35 | 31.46 | 39.7% | 1.95× | 1.17× | 58.7% |
| | MPI (`mpi4py`) | 4 | 59.48 ± 0.49 | 0.27 | 24.93 | 34.34 | 57.7% | 3.70× | 1.56× | 39.1% |
| | MPI (`mpi4py`) | 8 | 61.68 ± 2.46 | 0.28 | 17.03 | 44.48 | 72.1% | 5.41× | 1.51× | 18.9% |

### Hallazgo principal de escalabilidad (Ley de Amdahl)

- La lectura desde disco (`I/O`) representa **~1.0% o menos** del tiempo total (`0.93 s` en I3 secuencial; `0.18–0.28 s` en $p = 8$), descartando que el almacenamiento sea el cuello de botella.
- La fase paralela de **cómputo puro escala entre 5.09× y 5.98×** en $p = 8$ (`5.70×` en MP y `5.41×` en MPI sobre `I3`).
- Sin embargo, la **serialización (`pickle`) y fusión secuencial (`combinar_resultados`)** de los grandes `Counter` de bigramas y trigramas crece hasta absorber **68.3%–72.1%** del tiempo total en $p = 8$ (`42.18 s` en MP y `44.48 s` en MPI en `I3`), imponiendo un techo de **speedup total de 1.51×–1.77×** consistente con la **Ley de Amdahl**.
- En `p = 1`, tanto MP como MPI son más lentos que la versión secuencial (`0.67×–0.76×`) precisamente por el costo base de creación de procesos/ranks y serialización de los acumuladores.

---

## Resultados del análisis de texto (`I1`, `I2` e `I3`)

Métricas verificadas en [salidas/analisis_I1.json](salidas/analisis_I1.json), [salidas/analisis_I2.json](salidas/analisis_I2.json) y [salidas/analisis_I3.json](salidas/analisis_I3.json) (estabilidad estadística al escalar el corpus):

| Instancia | Reseñas | Accuracy | F1 Macro | F1 Negativa | F1 Neutral | F1 Positiva | Pred. Pos / Neg / Neu |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **I1** | 50,000 | 75.22% | 0.4616 | 0.4246 | 0.0947 | 0.8654 | 81.61% / 9.84% / 8.55% |
| **I2** | 250,000 | 75.11% | 0.4575 | 0.4205 | 0.0877 | 0.8644 | 81.59% / 9.72% / 8.69% |
| **I3** | 1,000,000 | 75.15% | 0.4591 | 0.4214 | 0.0913 | 0.8645 | 81.63% / 9.70% / 8.68% |

### Aspectos del dominio y n-gramas en `I3` (1,000,000 reseñas)

- **Distribución de referencia (estrellas) en `I3`:** Positiva `791,652` (79.17%), Negativa `136,733` (13.67%), Neutral `71,615` (7.16%).
- **Menciones y polaridad por aspecto en `I3`:**
  - `connectivity`: `209,467` menciones (`11.3%` neg) · `price`: `202,777` (`9.2%` neg) · `quality`: `190,250` (`7.4%` neg) · `audio`: `148,616` (`9.0%` neg) · `battery`: `98,768` (**`12.2%` neg**, mayor tasa negativa) · `screen`: `79,181` (`9.2%` neg) · `camera`: `75,715` (`9.1%` neg).
- **Top 5 n-gramas en `I3`:**
  - *Unigramas:* `not` (797,316), `great` (300,080), `one` (242,605), `good` (217,455), `use` (216,663).
  - *Bigramas:* `works great` (46,814), `not work` (31,650), `works well` (27,824), `sound quality` (27,019), `easy use` (21,925).
  - *Trigramas:* `would highly recommend` (2,758), `would not recommend` (2,573), `sound quality good` (2,487), `not work well` (2,449), `would definitely recommend` (2,324).
- **Serie temporal (`tendencias` en `I3`):** 280 meses cubiertos (`1998-03` a `2023-03`, con corte parcial de recolección en 2023).

---

## Anexo comparativo aislado (`anexo_ml/`)

Resultados verificados en [anexo_ml/salidas/benchmark_dl_resumen.csv](anexo_ml/salidas/benchmark_dl_resumen.csv), [anexo_ml/salidas/metricas_dl.json](anexo_ml/salidas/metricas_dl.json) y [anexo_ml/salidas/errores_compartidos.json](anexo_ml/salidas/errores_compartidos.json) evaluando **únicamente la subtarea de polaridad en RAM** sobre `I1`:

| Modelo | Dispositivo | $N$ eval | Inferencia (s) | Throughput (res/s) | Proy. 1M (min) | Accuracy | F1 Macro | F1 Neg | F1 Neu | F1 Pos |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lexico_base` | CPU | 50,000 | 1.48 ± 0.22 | 33,878.4 | 0.49 | 75.22% | 0.4616 | 0.4246 | 0.0947 | 0.8654 |
| `lexico_neg_dom` | CPU | 50,000 | 1.45 ± 0.05 | 34,478.0 | 0.48 | 76.49% | 0.5062 | 0.5536 | 0.0937 | 0.8714 |
| `lexico_neg_dom_banda` | CPU | 50,000 | 1.42 ± 0.04 | 35,142.8 | 0.47 | 75.29% | 0.5169 | 0.5441 | 0.1386 | 0.8679 |
| `dl_bert_gpu` | CUDA (RTX 3050 Ti) | 50,000 | 129.46 ± 0.42 | 386.2 | 43.15 | 85.36% | 0.6824 | 0.7468 | 0.3694 | 0.9309 |
| `dl_bert_cpu` | CPU (muestra estrat.) | 1,000 | 83.85 ± 0.55 | 11.9 | 1,397.43 | 85.10% | 0.6892 | 0.7848 | 0.3568 | 0.9260 |

- **Compromiso calidad vs. velocidad:** las mejoras léxicas con negación/dominio y banda neutra elevan el F1 Macro de `0.4616` a `0.5169` (+0.0553) sin penalizar velocidad (~34k–35k res/s). El modelo `nlptown/bert-base-multilingual-uncased-sentiment` alcanza `0.6824` de F1 Macro (`85.36%` accuracy), pero `lexico_base` en CPU es **~87.7× más rápido** que BERT en GPU y **~2,847× más rápido** que BERT en CPU (proyección para 1M reseñas: `0.49 min` vs. `43.15 min` en GPU y `~23.3 h` en CPU).
- **Límite estructural de la clase neutral (3 estrellas):** incluso el Transformer preentrenado solo alcanza un recall de `43.69%` (`F1 = 0.3694`) en la clase neutral. En `I1`, `lexico_base` y BERT concuerdan en el `71.65%` de las predicciones: ambos aciertan en `68.10%` (`34,051`), ambos fallan en `7.53%` (`3,765`), solo BERT acierta en `17.25%` (`8,627`) y solo el léxico acierta en `7.11%` (`3,557`).

---

## Figuras generadas (`informe/figuras/`, 240 DPI)

| Archivo | Descripción |
| :--- | :--- |
| `01_tiempos_ejecucion.png` | Tiempo total promedio ± std por estrategia y $p$ en `I1`, `I2` e `I3`. |
| `02_speedup.png` | Speedup total real frente al escalamiento lineal ideal ($S = p$). |
| `02b_speedup_desglosado_modelos.png` | Speedup de cómputo puro vs. speedup total y peso porcentual de `Comm + Merge`. |
| `03_eficiencia.png` | Eficiencia paralela ($E_p = S_p / p$) en `I1`, `I2` e `I3`. |
| `04_desglose_fases_I1_I2_I3.png` | Desglose apilado por fase (`I/O`, cómputo y `Comm + Merge`) en las 9 configuraciones. |
| `05_sentimientos_matriz_I3.png` | Distribución predicha y matriz de confusión normalizada en `I3`. |
| `06_top_ngramas_I3.png` | Top 15 unigramas, bigramas y trigramas más frecuentes en `I3`. |
| `07_aspectos_polaridad_I3.png` | Volumen de menciones y distribución de polaridad en los 7 aspectos (`I3`). |
| `08_tendencias_anuales_I3.png` | Evolución histórica anual de polaridad y top 5 aspectos en `I3`. |
| `09_anexo_pareto_calidad_vs_throughput_I1.png` | Frontera de Pareto calidad (F1 Macro / F1 Neutral) vs. throughput (escala log) en `I1`. |
| `10_anexo_matrices_comparativas_I1.png` | Matrices de confusión lado a lado: `lexico_base` vs. BERT preentrenado en `I1`. |
