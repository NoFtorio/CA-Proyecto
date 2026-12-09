# Análisis Paralelo y Distribuido de Reseñas de Amazon Electronics

Proyecto de análisis masivo de texto sobre el corpus **Amazon Reviews 2023 (categoría Electronics)** implementado en Python bajo tres paradigmas de ejecución equivalentes: **secuencial**, **paralelo en memoria compartida (`multiprocessing`)** y **distribuido por paso de mensajes (`mpi4py` / OpenMPI)**.

El sistema ejecuta limpieza léxica, clasificación de sentimientos basada en diccionario, extracción de n-gramas (1-, 2- y 3-gramas), detección de polaridad por aspectos del dominio y series temporales anuales, garantizando **equivalencia determinista exacta** entre las tres estrategias. Adicionalmente, incluye un anexo comparativo aislado (`anexo_ml/`) que contrasta el enfoque léxico frente a un modelo Transformer preentrenado (`nlptown/bert-base-multilingual-uncased-sentiment`) en términos de calidad (F1 por clase / F1 Macro) y costo computacional.

---

## Estructura del proyecto

```text
CA-Proyecto/
├── src/                        # Código oficial del núcleo secuencial y paralelo
│   ├── recursos.py             # Carga de stopwords, lexicón y diccionario de aspectos
│   ├── analisis.py             # Limpieza, sentimiento, n-gramas, aspectos y tendencias
│   ├── particionador.py        # Particionado por rangos de bytes alineados a salto de línea
│   ├── secuencial.py           # Implementación base en 1 proceso
│   ├── paralelo_procesos.py    # Implementación paralela con multiprocessing
│   ├── paralelo_mpi.py         # Implementación distribuida con mpi4py (OpenMPI)
│   ├── validar.py              # Validación de equivalencia exacta 3-way y métricas
│   ├── benchmark.py            # Automatización del benchmark (81 ejecuciones oficiales)
│   └── graficas.py             # Generación de las 9 figuras oficiales (240 DPI)
├── recursos/                   # Recursos léxicos estáticos (lexicon.csv, stopwords, aspectos)
├── data/
│   └── instances/              # Instancias JSONL (no versionadas por tamaño)
│       ├── I1_electronics_50k.jsonl
│       ├── I2_electronics_250k.jsonl
│       └── I3_electronics_1M.jsonl
├── salidas/                    # Resultados agregados y métricas oficiales
│   ├── analisis_I1.json
│   ├── analisis_I2.json
│   ├── analisis_I3.json
│   ├── benchmark_crudo.csv
│   └── benchmark_resumen.csv
├── informe/
│   └── figuras/                # 11 gráficas en alta resolución (01–08 oficiales + 02b + 09–10 anexo)
├── anexo_ml/                   # Anexo opcional: sensibilidad léxica y referencia vs. BERT
│   ├── benchmark_dl.py
│   ├── graficas_dl.py
│   ├── requirements_anexo.txt
│   └── salidas/
├── requirements.txt
└── README.md