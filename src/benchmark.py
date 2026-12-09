import argparse
import csv
import gc
import json
from pathlib import Path
import statistics
import subprocess
import sys

from src.paralelo_procesos import ejecutar_procesos_paralelos
from src.secuencial import ejecutar_secuencial
from src.validar import calcular_metricas_clasificador

INSTANCIAS = {
    "I1": Path("data/instances/I1_electronics_50k.jsonl"),
    "I2": Path("data/instances/I2_electronics_250k.jsonl"),
    "I3": Path("data/instances/I3_electronics_1M.jsonl"),
}


def correr_mpi(ruta: Path, procesos: int, bloque: int) -> dict:
    """Lanza paralelo_mpi.py con mpiexec y lee el diccionario de tiempos resultante."""
    tmp_tiempos = Path("tmp_tiempos_mpi.json")
    cmd = ["mpiexec"]
    if procesos > 6:
        cmd.append("--use-hwthread-cpus")
    cmd += [
        "-n", str(procesos),
        sys.executable, "-m", "src.paralelo_mpi",
        "--entrada", str(ruta),
        "--bloque", str(bloque),
        "--guardar-tiempos", str(tmp_tiempos),
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        with open(tmp_tiempos, "r", encoding="utf-8") as f:
            return json.load(f)
    finally:
        if tmp_tiempos.exists():
            tmp_tiempos.unlink()


def guardar_resumen_analisis(nombre_instancia: str, resultado: dict, carpeta_salida: Path) -> None:
    """Guarda los resultados del análisis (Top 30 n-gramas) para generar gráficas rápido."""
    metricas = calcular_metricas_clasificador(resultado["matriz_confusion"])
    resumen = {
        "instancia": nombre_instancia,
        "total_resenas": resultado["total_resenas"],
        "sentimientos": resultado["sentimientos"],
        "matriz_confusion": resultado["matriz_confusion"],
        "metricas_clasificador": metricas,
        "aspectos": resultado["aspectos"],
        "tendencias": resultado["tendencias"],
        "top_unigramas": resultado["unigramas"].most_common(30),
        "top_bigramas": resultado["bigramas"].most_common(30),
        "top_trigramas": resultado["trigramas"].most_common(30),
    }
    ruta_json = carpeta_salida / f"analisis_{nombre_instancia}.json"
    with open(ruta_json, "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)


def generar_resumen_csv(filas_crudas: list[dict], ruta_resumen: Path) -> None:
    """Agrupa repeticiones y calcula promedio, desviación estándar, Speedup y Eficiencia."""
    grupos: dict[tuple[str, str, int], list[dict]] = {}
    for fila in filas_crudas:
        clave = (fila["instancia"], fila["estrategia"], fila["trabajadores"])
        grupos.setdefault(clave, []).append(fila)

    # Tiempo base secuencial (promedio) por cada instancia
    t_base_sec = {}
    for (inst, est, _), lista in grupos.items():
        if est == "secuencial":
            t_base_sec[inst] = statistics.mean(x["total_s"] for x in lista)

    columnas = [
        "instancia", "estrategia", "trabajadores", "repeticiones",
        "total_media_s", "total_std_s",
        "lectura_media_s", "computo_media_s", "comm_merge_media_s",
        "speedup", "eficiencia",
    ]

    with open(ruta_resumen, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columnas)
        writer.writeheader()

        for (inst, est, p), lista in grupos.items():
            totales = [x["total_s"] for x in lista]
            media_total = statistics.mean(totales)
            std_total = statistics.stdev(totales) if len(totales) > 1 else 0.0

            t_sec = t_base_sec.get(inst, media_total)
            speedup = t_sec / media_total if media_total > 0 else 0.0
            eficiencia = speedup / p

            writer.writerow({
                "instancia": inst,
                "estrategia": est,
                "trabajadores": p,
                "repeticiones": len(lista),
                "total_media_s": round(media_total, 4),
                "total_std_s": round(std_total, 4),
                "lectura_media_s": round(statistics.mean(x["lectura_s"] for x in lista), 4),
                "computo_media_s": round(statistics.mean(x["computo_s"] for x in lista), 4),
                "comm_merge_media_s": round(statistics.mean(x["comm_merge_s"] for x in lista), 4),
                "speedup": round(speedup, 4),
                "eficiencia": round(eficiencia, 4),
            })


def ejecutar_benchmark(
    nombres_instancias: list[str],
    lista_p: list[int],
    repeticiones: int,
    bloque: int,
    carpeta_salida: Path,
) -> None:
    carpeta_salida.mkdir(parents=True, exist_ok=True)
    ruta_crudo = carpeta_salida / "benchmark_crudo.csv"
    ruta_resumen = carpeta_salida / "benchmark_resumen.csv"

    columnas_crudo = [
        "instancia", "estrategia", "trabajadores", "repeticion",
        "total_s", "lectura_s", "computo_s", "comm_merge_s",
    ]
    filas_crudas: list[dict] = []
    completadas: set[tuple[str, str, int, int]] = set()

    # Cargar progreso previo si ya existe benchmark_crudo.csv
    existe_previo = ruta_crudo.exists() and ruta_crudo.stat().st_size > 0
    if existe_previo:
        with open(ruta_crudo, "r", newline="", encoding="utf-8") as f_prev:
            for fila in csv.DictReader(f_prev):
                fila_limpia = {
                    "instancia": fila["instancia"],
                    "estrategia": fila["estrategia"],
                    "trabajadores": int(fila["trabajadores"]),
                    "repeticion": int(fila["repeticion"]),
                    "total_s": float(fila["total_s"]),
                    "lectura_s": float(fila["lectura_s"]),
                    "computo_s": float(fila["computo_s"]),
                    "comm_merge_s": float(fila["comm_merge_s"]),
                }
                filas_crudas.append(fila_limpia)
                completadas.add((
                    fila_limpia["instancia"],
                    fila_limpia["estrategia"],
                    fila_limpia["trabajadores"],
                    fila_limpia["repeticion"],
                ))
        print(f"[REANUDAR] Se cargaron {len(completadas)} corridas previas desde {ruta_crudo}")

    modo = "a" if existe_previo else "w"
    with open(ruta_crudo, modo, newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=columnas_crudo)
        if not existe_previo:
            writer.writeheader()

        def registrar(inst: str, est: str, p: int, rep: int, tiempos: dict) -> None:
            fila = {
                "instancia": inst,
                "estrategia": est,
                "trabajadores": p,
                "repeticion": rep,
                "total_s": round(tiempos["total"], 4),
                "lectura_s": round(tiempos["lectura"], 4),
                "computo_s": round(tiempos["computo"], 4),
                "comm_merge_s": round(tiempos["comm_merge"], 4),
            }
            filas_crudas.append(fila)
            completadas.add((inst, est, p, rep))
            writer.writerow(fila)
            f_csv.flush()
            print(
                f"  [{inst}] {est:<15} p={p} rep {rep}/{repeticiones} -> "
                f"total={fila['total_s']:>6.2f}s | lec={fila['lectura_s']:>5.2f}s | "
                f"comp={fila['computo_s']:>6.2f}s | comm={fila['comm_merge_s']:>6.2f}s"
            )

        for nombre in nombres_instancias:
            ruta = INSTANCIAS[nombre]
            print(f"\n=== Instancia {nombre} ({ruta}) ===")

            # 1. Secuencial
            for rep in range(1, repeticiones + 1):
                if (nombre, "secuencial", 1, rep) in completadas:
                    continue
                res, tiempos = ejecutar_secuencial(ruta, tamano_bloque=bloque)
                if not (carpeta_salida / f"analisis_{nombre}.json").exists():
                    guardar_resumen_analisis(nombre, res, carpeta_salida)
                del res
                gc.collect()
                registrar(nombre, "secuencial", 1, rep, tiempos)

            # 2. Multiprocessing
            for p in lista_p:
                for rep in range(1, repeticiones + 1):
                    if (nombre, "multiprocessing", p, rep) in completadas:
                        continue
                    res, tiempos = ejecutar_procesos_paralelos(
                        ruta, trabajadores=p, tamano_bloque=bloque
                    )
                    del res
                    gc.collect()
                    registrar(nombre, "multiprocessing", p, rep, tiempos)

            # 3. MPI
            for p in lista_p:
                for rep in range(1, repeticiones + 1):
                    if (nombre, "mpi", p, rep) in completadas:
                        continue
                    tiempos = correr_mpi(ruta, p, bloque)
                    gc.collect()
                    registrar(nombre, "mpi", p, rep, tiempos)

    generar_resumen_csv(filas_crudas, ruta_resumen)
    print("\n[OK] Benchmark completado.")
    print(f"     Crudo   : {ruta_crudo}")
    print(f"     Resumen : {ruta_resumen}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark oficial de las 3 estrategias.")
    parser.add_argument(
        "--instancias", nargs="+", choices=["I1", "I2", "I3"], default=["I1", "I2", "I3"]
    )
    parser.add_argument("--trabajadores", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--repeticiones", type=int, default=3)
    parser.add_argument("--bloque", type=int, default=5000)
    parser.add_argument("--salida", type=Path, default=Path("salidas"))
    args = parser.parse_args()

    ejecutar_benchmark(
        nombres_instancias=args.instancias,
        lista_p=args.trabajadores,
        repeticiones=args.repeticiones,
        bloque=args.bloque,
        carpeta_salida=args.salida,
    )

    #python -m src.benchmark --instancias I1 --repeticiones 1
    #python -m src.benchmark --instancias I1 I2 I3 --trabajadores 1 2 4 8 --repeticiones 3

    #python -m src.benchmark --instancias I1 I2 I3 --trabajadores 1 2 4 6 8 --repeticiones 3

