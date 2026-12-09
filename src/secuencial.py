import argparse
from pathlib import Path
import time

from src.analisis import crear_acumulador, procesar_bloque
from src.particionador import leer_bloques_rango
from src.recursos import cargar_recursos


def ejecutar_secuencial(
    ruta_archivo: str | Path,
    carpeta_recursos: str | Path = "recursos",
    tamano_bloque: int = 5000,
) -> tuple[dict, dict]:
    """Procesa todo el archivo en un solo proceso y devuelve (resultado, tiempos)."""
    t_inicio = time.perf_counter()

    recursos = cargar_recursos(carpeta_recursos)
    acumulador = crear_acumulador(list(recursos["aspectos"].keys()))
    tamano_bytes = Path(ruta_archivo).stat().st_size

    t_lectura = 0.0
    t_computo = 0.0

    t_marca = time.perf_counter()
    for bloque in leer_bloques_rango(ruta_archivo, 0, tamano_bytes, tamano_bloque):
        t_lectura += time.perf_counter() - t_marca

        t_comp = time.perf_counter()
        procesar_bloque(bloque, recursos, acumulador)
        t_computo += time.perf_counter() - t_comp

        t_marca = time.perf_counter()
    t_lectura += time.perf_counter() - t_marca

    tiempos = {
        "total": time.perf_counter() - t_inicio,
        "lectura": t_lectura,
        "computo": t_computo,
        "comm_merge": 0.0,
    }
    return acumulador, tiempos


def imprimir_resumen(titulo: str, resultado: dict, tiempos: dict | float) -> None:
    
    tiempo_total = tiempos["total"] if isinstance(tiempos, dict) else tiempos
    print(f"\n=== {titulo} ===")
    print(f"  Tiempo total   : {tiempo_total:.3f} s")
    print(f"  Total reseñas  : {resultado['total_resenas']:,}")
    print(f"  Sentimientos   : {resultado['sentimientos']}")
    print(f"  Top 5 bigramas : {resultado['bigramas'].most_common(5)}")
    print("  Aspectos       :")
    for asp, conteos in resultado["aspectos"].items():
        total_asp = sum(conteos.values())
        print(f"    - {asp:<13}: {total_asp:>6,} {conteos}")
    if isinstance(tiempos, dict):
        print(
            f"  Desglose       : lectura={tiempos['lectura']:.3f}s | "
            f"cómputo={tiempos['computo']:.3f}s | "
            f"comm+merge={tiempos['comm_merge']:.3f}s"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ejecutor secuencial limpio.")
    parser.add_argument(
        "--entrada",
        default="data/instances/I1_electronics_50k.jsonl",
        help="Ruta al archivo .jsonl",
    )
    parser.add_argument("--bloque", type=int, default=5000, help="Reseñas por bloque")
    args = parser.parse_args()

    res, tiempos = ejecutar_secuencial(args.entrada, tamano_bloque=args.bloque)
    imprimir_resumen("SECUENCIAL", res, tiempos)

    #python -m src.secuencial