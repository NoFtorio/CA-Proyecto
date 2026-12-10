import argparse
from pathlib import Path
from mpi4py import MPI
import json

from src.analisis import combinar_resultados, crear_acumulador, procesar_bloque
from src.particionador import calcular_rangos, leer_bloques_rango
from src.recursos import cargar_recursos
from src.secuencial import imprimir_resumen


def ejecutar_mpi(
    ruta_archivo: str | Path,
    carpeta_recursos: str | Path = "recursos",
    tamano_bloque: int = 5000,
) -> tuple[dict | None, dict]:
 
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    

    # Sincronizar todos los procesos antes de iniciar el cronómetro
    comm.Barrier()
    t_total_ini = MPI.Wtime()

    recursos = cargar_recursos(carpeta_recursos)
    parcial = crear_acumulador(list(recursos["aspectos"].keys()))

    # Rank 0 reparte los rangos (inicio, fin)
    if rank == 0:
        rangos = calcular_rangos(ruta_archivo, size)
    else:
        rangos = None

    # Cada rank lee su rango y analiza sus bloques
    ini, fin = comm.scatter(rangos, root=0)

    # Lectura (I/O) y cómputo por separado
    t_lectura_local = 0.0
    t_computo_local = 0.0

    t_marca = MPI.Wtime()
    for bloque in leer_bloques_rango(ruta_archivo, ini, fin, tamano_bloque):
        t_lectura_local += MPI.Wtime() - t_marca

        t_comp = MPI.Wtime()
        procesar_bloque(bloque, recursos, parcial)
        t_computo_local += MPI.Wtime() - t_comp

        t_marca = MPI.Wtime()
    t_lectura_local += MPI.Wtime() - t_marca

    # Comunicación y agregación
    t_comm_ini = MPI.Wtime()

    # obtener el cuello de botella (máximo) entre ranks
    t_lectura_max = comm.reduce(t_lectura_local, op=MPI.MAX, root=0)
    t_computo_max = comm.reduce(t_computo_local, op=MPI.MAX, root=0)

    # Recolectar los acumuladores completos con diccionarios dinámicos
    parciales = comm.gather(parcial, root=0)

    # Rank 0 combina los parciales y arma el diccionario de tiempos
    if rank == 0:
        assert parciales is not None

        # Adopta el diccionario de Rank 0 en  en lugar de copiarlo 
        base = parciales[0]
        for resultado_parcial in parciales[1:]:
            combinar_resultados(base, resultado_parcial)

        t_comm_merge = MPI.Wtime() - t_comm_ini
        t_total = MPI.Wtime() - t_total_ini

        tiempos = {
            "total": t_total,
            "lectura": t_lectura_max,
            "computo": t_computo_max,
            "comm_merge": t_comm_merge,
        }
        return base, tiempos

    return None, {}


if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description="Ejecutor paralelo limpio con mpi4py.")
    parser.add_argument("--guardar-resultado", default=None, help="Guarda el diccionario completo en JSON")
    parser.add_argument("--guardar-tiempos", default=None, help="Guarda solo el diccionario de tiempos en JSON")

    parser.add_argument(
        "--entrada",
        default="data/instances/I3_electronics_1M.jsonl",
        help="Ruta al archivo .jsonl",
    )
    parser.add_argument("--bloque", type=int, default=5000, help="Reseñas por bloque")
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    resultado, tiempos = ejecutar_mpi(args.entrada, tamano_bloque=args.bloque)

    if rank == 0 and resultado is not None:
        if args.guardar_resultado:
            with open(args.guardar_resultado, "w", encoding="utf-8") as f:
                json.dump(resultado, f)
        if args.guardar_tiempos:
            with open(args.guardar_tiempos, "w", encoding="utf-8") as f:
                json.dump(tiempos, f)
        imprimir_resumen(f"MPI (p={size})", resultado, tiempos["total"])
        print(
            f"  Desglose       : lectura={tiempos['lectura']:.3f}s | "
            f"cómputo={tiempos['computo']:.3f}s | "
            f"comm+merge={tiempos['comm_merge']:.3f}s"
        )