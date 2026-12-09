import argparse
import multiprocessing as mp
from pathlib import Path
import time

from src.analisis import combinar_resultados, crear_acumulador, procesar_bloque
from src.particionador import calcular_rangos, leer_bloques_rango
from src.recursos import cargar_recursos
from src.secuencial import imprimir_resumen


def un_trabajador(
    tarea: tuple[str | Path, int, int, str | Path, int],
) -> tuple[dict, float, float]:
    """Procesa un único rango [inicio, fin) y devuelve (acumulador, t_lectura, t_computo)."""
    ruta_archivo, inicio, fin, carpeta_recursos, tamano_bloque = tarea

    recursos = cargar_recursos(carpeta_recursos)
    acumulador = crear_acumulador(list(recursos["aspectos"].keys()))

    t_lectura = 0.0
    t_computo = 0.0

    t_marca = time.perf_counter()
    for bloque in leer_bloques_rango(ruta_archivo, inicio, fin, tamano_bloque):
        t_lectura += time.perf_counter() - t_marca

        t_comp = time.perf_counter()
        procesar_bloque(bloque, recursos, acumulador)
        t_computo += time.perf_counter() - t_comp

        t_marca = time.perf_counter()
    t_lectura += time.perf_counter() - t_marca

    return acumulador, t_lectura, t_computo


def ejecutar_procesos_paralelos(
    ruta_archivo: str | Path,
    carpeta_recursos: str | Path = "recursos",
    trabajadores: int = 2,
    tamano_bloque: int = 5000,
) -> tuple[dict, dict]:
    """Reparte el archivo en rangos de bytes y ejecuta el análisis en paralelo."""
    if trabajadores < 1:
        raise ValueError("trabajadores debe ser >= 1")

    t_inicio = time.perf_counter()

    recursos = cargar_recursos(carpeta_recursos)
    base = crear_acumulador(list(recursos["aspectos"].keys()))

    rangos = calcular_rangos(ruta_archivo, trabajadores)
    tareas = [
        (ruta_archivo, ini, fin, carpeta_recursos, tamano_bloque)
        for ini, fin in rangos
    ]

    t_lectura_max = 0.0
    t_computo_max = 0.0

    with mp.Pool(processes=trabajadores) as pool:
        for parcial, t_lec, t_comp in pool.imap_unordered(
            un_trabajador, tareas, chunksize=1
        ):
            base = combinar_resultados(base, parcial)
            t_lectura_max = max(t_lectura_max, t_lec)
            t_computo_max = max(t_computo_max, t_comp)

    t_total = time.perf_counter() - t_inicio
    tiempos = {
        "total": t_total,
        "lectura": t_lectura_max,
        "computo": t_computo_max,
        "comm_merge": max(0.0, t_total - (t_lectura_max + t_computo_max)),
    }
    return base, tiempos


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ejecutor paralelo con multiprocessing.")
    parser.add_argument(
        "--entrada",
        default="data/instances/I1_electronics_50k.jsonl",
        help="Ruta al archivo .jsonl",
    )
    parser.add_argument("--trabajadores", type=int, default=4, help="Número de procesos")
    parser.add_argument("--bloque", type=int, default=5000, help="Reseñas por bloque")
    args = parser.parse_args()

    res, tiempos = ejecutar_procesos_paralelos(
        args.entrada,
        trabajadores=args.trabajadores,
        tamano_bloque=args.bloque,
    )
    imprimir_resumen(f"MULTIPROCESSING (p={args.trabajadores})", res, tiempos)

    #python -m src.paralelo_proceso