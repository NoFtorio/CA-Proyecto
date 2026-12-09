from collections.abc import Iterator
from pathlib import Path


def calcular_rangos(ruta: str | Path, num_partes: int) -> list[tuple[int, int]]:
    """
    Divide un archivo de texto/JSONL en `num_partes` intervalos de bytes [inicio, fin)
    alineados a saltos de línea ('\\n').
    """
    if num_partes < 1:
        raise ValueError(f"num_partes debe ser >= 1, se recibió {num_partes}")

    ruta_archivo = Path(ruta)
    tamano = ruta_archivo.stat().st_size

    if num_partes == 1:
        return [(0, tamano)]

    rangos: list[tuple[int, int]] = []
    pos_anterior = 0

    with open(ruta_archivo, "rb") as f:
        for i in range(1, num_partes):
            corte_aprox = (tamano * i) // num_partes

            # Si una línea muy larga ya rebasó este punto, asignamos un rango vacío
            if corte_aprox <= pos_anterior:
                rangos.append((pos_anterior, pos_anterior))
                continue

            f.seek(corte_aprox)
            f.readline()  # Avanza hasta el byte inmediatamente posterior al '\n'
            fin = f.tell()

            rangos.append((pos_anterior, fin))
            pos_anterior = fin

    # El último tramo siempre cierra exactamente al final del archivo
    rangos.append((pos_anterior, tamano))
    return rangos


def leer_bloques_rango(
    ruta: str | Path,
    inicio: int,
    fin: int,
    tamano_bloque: int = 5000,
) -> Iterator[list[bytes]]:
    """
    Generador que lee el rango [inicio, fin) del archivo en modo binario
    y entrega bloques de hasta `tamano_bloque` líneas crudas (bytes UTF-8).
    """
    if inicio >= fin:
        return

    bloque: list[bytes] = []

    with open(ruta, "rb") as f:
        f.seek(inicio)

        while f.tell() < fin:
            linea = f.readline()
            if not linea:
                break

            bloque.append(linea)
            if len(bloque) >= tamano_bloque:
                yield bloque
                bloque = []

    if bloque:
        yield bloque


if __name__ == "__main__":  #prueba 
    # Prueba práctica sobre I1 (50,000 reseñas) para ver los rangos y verificar exactitud
    import json

    archivo = Path("data/instances/I1_electronics_50k.jsonl")

    print("=== Ejemplo visual: repartiendo I1 entre 4 trabajadores ===")
    rangos_4 = calcular_rangos(archivo, num_partes=4)
    total_4 = 0
    for idx, (ini, fin) in enumerate(rangos_4):
        lineas_worker = sum(len(b) for b in leer_bloques_rango(archivo, ini, fin))
        total_4 += lineas_worker
        mb = (fin - ini) / (1024 * 1024)
        print(f"  Trabajador {idx}: bytes [{ini:>10,} .. {fin:>10,}) -> {mb:5.2f} MB | {lineas_worker:>6,} reseñas")
    print(f"  Suma total  : {total_4:,} reseñas\n")

    print("=== Auditoría de exactitud para p = 1, 2, 3, 4, 8 ===")
    for p in (1, 2, 3, 4, 8):
        rangos = calcular_rangos(archivo, num_partes=p)
        assert len(rangos) == p, f"Se esperaban {p} rangos, se obtuvieron {len(rangos)}"

        conteo = 0
        for ini, fin in rangos:
            for bloque in leer_bloques_rango(archivo, ini, fin, tamano_bloque=5000):
                for linea in bloque:
                    json.loads(linea)  # Falla inmediatamente si alguna línea quedó cortada
                    conteo += 1

        assert conteo == 50_000, f"Conteo incorrecto para p={p}: {conteo}"
        print(f"  [OK] p={p}: {len(rangos)} rangos válidos -> {conteo:,} líneas JSON íntegras.")

        #python -m src.particionador