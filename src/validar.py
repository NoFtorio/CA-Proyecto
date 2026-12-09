import argparse
import json
from pathlib import Path
import subprocess
import sys

from src.analisis import CLASES
from src.paralelo_procesos import ejecutar_procesos_paralelos
from src.secuencial import ejecutar_secuencial


def calcular_metricas_clasificador(matriz: dict) -> dict:
    """Calcula Accuracy, Precision, Recall, F1 por clase y F1 Macro desde la matriz 3x3."""
    total = sum(matriz[r][p] for r in CLASES for p in CLASES)
    aciertos = sum(matriz[c][c] for c in CLASES)
    accuracy = aciertos / total if total > 0 else 0.0

    por_clase = {}
    for c in CLASES:
        tp = matriz[c][c]
        fp = sum(matriz[real][c] for real in CLASES if real != c)
        fn = sum(matriz[c][pred] for pred in CLASES if pred != c)
        soporte = sum(matriz[c].values())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        por_clase[c] = {
            "soporte": soporte,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    f1_macro = sum(por_clase[c]["f1"] for c in CLASES) / len(CLASES)
    return {
        "total": total,
        "accuracy": accuracy,
        "f1_macro": f1_macro,
        "por_clase": por_clase,
    }


def imprimir_evaluacion(matriz: dict, metricas: dict) -> None:
    """Imprime la matriz de confusión 3x3 y las métricas por clase."""
    print("\n=== MATRIZ DE CONFUSIÓN (Filas = Estrellas reales | Columnas = Predicción léxica) ===")
    print(f"  {'Real \\ Pred':<12} {'negativa':>10} {'neutral':>10} {'positiva':>10} {'Soporte':>10}")
    for real in CLASES:
        fila = matriz[real]
        soporte = sum(fila.values())
        print(
            f"  {real:<12} {fila['negativa']:>10,} {fila['neutral']:>10,} "
            f"{fila['positiva']:>10,} {soporte:>10,}"
        )

    print("\n=== MÉTRICAS DEL CLASIFICADOR LÉXICO ===")
    print(f"  Accuracy global : {metricas['accuracy']:.4f} ({metricas['accuracy'] * 100:.2f}%)")
    print(f"  F1-score Macro  : {metricas['f1_macro']:.4f}")
    print(f"\n  {'Clase':<12} {'Precision':>10} {'Recall':>10} {'F1-score':>10} {'Soporte':>10}")
    for c in CLASES:
        m = metricas["por_clase"][c]
        print(
            f"  {c:<12} {m['precision']:>10.4f} {m['recall']:>10.4f} "
            f"{m['f1']:>10.4f} {m['soporte']:>10,}"
        )


def validar_equivalencia(ruta_archivo: str | Path, procesos: int = 4) -> None:
    """Ejecuta las 3 estrategias y comprueba equivalencia 100% exacta en todos los campos."""
    print(f"Validando equivalencia exacta en {ruta_archivo} (p={procesos})...")

    r_sec, t_sec = ejecutar_secuencial(ruta_archivo)
    r_mp, t_mp = ejecutar_procesos_paralelos(ruta_archivo, trabajadores=procesos)

    tmp_mpi = Path("tmp_validacion_mpi.json")
    try:
        subprocess.run(
            [
                "mpiexec", "-n", str(procesos),
                sys.executable, "-m", "src.paralelo_mpi",
                "--entrada", str(ruta_archivo),
                "--guardar-resultado", str(tmp_mpi),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        with open(tmp_mpi, "r", encoding="utf-8") as f:
            r_mpi = json.load(f)
    finally:
        if tmp_mpi.exists():
            tmp_mpi.unlink()

    campos_directos = ("total_resenas", "sentimientos", "matriz_confusion", "aspectos", "tendencias")
    campos_counter = ("unigramas", "bigramas", "trigramas")

    for campo in campos_directos:
        assert r_sec[campo] == r_mp[campo], f"Diferencia Sec vs MP en '{campo}'"
        assert r_sec[campo] == r_mpi[campo], f"Diferencia Sec vs MPI en '{campo}'"

    for campo in campos_counter:
        assert dict(r_sec[campo]) == dict(r_mp[campo]), f"Diferencia Sec vs MP en '{campo}'"
        assert dict(r_sec[campo]) == r_mpi[campo], f"Diferencia Sec vs MPI en '{campo}'"

    print("\n[OK] EQUIVALENCIA EXACTA CONFIRMADA (Secuencial == Multiprocessing == MPI)")
    print(f"     Campos validados: {', '.join(campos_directos + campos_counter)}")
    print(f"     Tiempos -> Sec: {t_sec['total']:.3f}s | MP(p={procesos}): {t_mp['total']:.3f}s")

    mes_ejemplo = sorted(r_sec["tendencias"].keys())[-1]
    print(f"     Muestra tendencia ({mes_ejemplo}): {r_sec['tendencias'][mes_ejemplo]}")

    metricas = calcular_metricas_clasificador(r_sec["matriz_confusion"])
    imprimir_evaluacion(r_sec["matriz_confusion"], metricas)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Valida equivalencia 3-way y evalúa el clasificador.")
    parser.add_argument(
        "--entrada",
        default="data/instances/I1_electronics_50k.jsonl",
        help="Ruta al archivo .jsonl",
    )
    parser.add_argument("--procesos", type=int, default=4, help="Trabajadores para MP y MPI")
    args = parser.parse_args()

    validar_equivalencia(args.entrada, procesos=args.procesos)

    #python -m src.validar