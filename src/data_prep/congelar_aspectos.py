#!/usr/bin/env python3
"""
Fase 2 (Cierre): Valida y congela el diccionario curado de 7 aspectos para Electronics.
Genera:
  - recursos/aspectos_electronics.json
  - recursos/reporte_aspectos.json
Actualiza:
  - recursos/checksums_recursos.sha256 (sellando los 3 recursos léxicos congelados)
"""

import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

RE_UNIGRAMA_VALIDO = re.compile(r"^[a-z]{2,}$")
RE_BIGRAMA_VALIDO = re.compile(r"^[a-z]{2,} [a-z]{2,}$")

# Diccionario curado con base en la exploración empírica de I1 (50k reseñas)
ASPECTOS_ELECTRONICS: dict[str, dict[str, list[str]]] = {
    "price": {
        "unigramas": [
            "price", "prices", "priced", "cost", "costs", "expensive",
            "cheap", "cheaper", "value", "worth", "money", "affordable", "budget",
        ],
        "bigramas": [
            "worth money", "waste money", "good price", "great price",
            "good value", "great value", "great deal", "good deal", "price point",
        ],
    },
    "connectivity": {
        "unigramas": [
            "bluetooth", "wifi", "wireless", "connection", "connect", "connected",
            "connectivity", "signal", "pairing", "pair", "usb", "hdmi", "ethernet",
            "cable", "cables", "cord", "adapter", "port", "ports", "router",
        ],
        "bigramas": [
            "wi fi", "usb cable", "hdmi cable", "bluetooth connection", "wifi signal",
        ],
    },
    "quality": {
        "unigramas": [
            "quality", "material", "materials", "durability", "durable", "sturdy",
            "build", "flimsy", "plastic", "solid", "lightweight", "craftsmanship",
        ],
        "bigramas": [
            "build quality", "good quality", "great quality",
            "poor quality", "high quality", "well made",
        ],
    },
    "audio": {
        "unigramas": [
            "sound", "audio", "volume", "bass", "treble", "stereo",
            "headphones", "headphone", "earbuds", "earbud", "headset",
            "speaker", "speakers", "microphone", "mic", "noise",
        ],
        "bigramas": [
            "sound quality", "audio quality", "noise canceling",
            "noise cancelling", "ear buds",
        ],
    },
    "battery": {
        "unigramas": [
            "battery", "batteries", "charger", "charging", "charge", "rechargeable",
        ],
        "bigramas": [
            "battery life", "battery power", "fast charging",
            "usb charging", "power bank",
        ],
    },
    "camera": {
        "unigramas": [
            "camera", "cameras", "photo", "photos", "lens",
            "lenses", "zoom", "webcam", "shutter", "tripod",
        ],
        "bigramas": [
            "camera quality", "photo quality", "image quality",
        ],
    },
    "screen": {
        "unigramas": [
            "screen", "screens", "display", "monitor", "monitors", "brightness",
            "resolution", "touchscreen", "glare", "pixels", "lcd", "oled",
        ],
        "bigramas": [
            "screen protector", "touch screen", "screen size",
            "screen quality", "display quality", "picture quality",
        ],
    },
}


def calcular_sha256(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        while bloque := f.read(1024 * 1024):
            h.update(bloque)
    return h.hexdigest()


def cargar_stopwords(ruta_sw: Path) -> set[str]:
    if not ruta_sw.exists():
        raise FileNotFoundError(
            f"No existe {ruta_sw}. Ejecuta primero construir_recursos_lexicos.py."
        )
    with open(ruta_sw, "r", encoding="utf-8") as f:
        return {linea.strip() for linea in f if linea.strip()}


def validar_aspectos(
    aspectos: dict[str, dict[str, list[str]]],
    stopwords: set[str],
) -> tuple[dict[str, dict[str, list[str]]], list[str]]:
    """
    Ejecuta validaciones estrictas de formato, minúsculas, espacios,
    ausencia de stopwords y unicidad. Devuelve el diccionario ordenado
    y la lista de errores encontrados (vacía si todo es válido).
    """
    errores: list[str] = []
    unigramas_globales: dict[str, str] = {}
    bigramas_globales: dict[str, str] = {}
    aspectos_limpios: dict[str, dict[str, list[str]]] = {}

    for nombre_aspecto, grupos in aspectos.items():
        if nombre_aspecto != nombre_aspecto.strip().lower():
            errores.append(f"Nombre de aspecto inválido (debe ser minúsculas sin espacios): '{nombre_aspecto}'")

        vistos_uni: set[str] = set()
        vistos_bi: set[str] = set()

        # 1. Validar unigramas
        for term in grupos.get("unigramas", []):
            if term != term.strip().lower():
                errores.append(f"[{nombre_aspecto}] Unigrama con mayúsculas o espacios extra: '{term}'")
            if not RE_UNIGRAMA_VALIDO.match(term):
                errores.append(f"[{nombre_aspecto}] Unigrama fuera de formato [a-z]{{2,}}: '{term}'")
            if term in stopwords:
                errores.append(f"[{nombre_aspecto}] Unigrama prohibido (es stopword): '{term}'")
            if term in vistos_uni:
                errores.append(f"[{nombre_aspecto}] Unigrama duplicado en el mismo aspecto: '{term}'")
            if term in unigramas_globales:
                errores.append(
                    f"[{nombre_aspecto}] Unigrama '{term}' ya está asignado a '{unigramas_globales[term]}'"
                )
            vistos_uni.add(term)
            unigramas_globales[term] = nombre_aspecto

        # 2. Validar bigramas
        for term in grupos.get("bigramas", []):
            if term != term.strip().lower() or "  " in term:
                errores.append(f"[{nombre_aspecto}] Bigrama con mayúsculas o espacios extra: '{term}'")
            if not RE_BIGRAMA_VALIDO.match(term):
                errores.append(f"[{nombre_aspecto}] Bigrama fuera de formato '[a-z]{{2,}} [a-z]{{2,}}': '{term}'")
            else:
                w1, w2 = term.split(" ")
                if w1 in stopwords or w2 in stopwords:
                    errores.append(
                        f"[{nombre_aspecto}] Bigrama contiene stopword ('{w1}' o '{w2}'): '{term}'"
                    )
            if term in vistos_bi:
                errores.append(f"[{nombre_aspecto}] Bigrama duplicado en el mismo aspecto: '{term}'")
            if term in bigramas_globales:
                errores.append(
                    f"[{nombre_aspecto}] Bigrama '{term}' ya está asignado a '{bigramas_globales[term]}'"
                )
            vistos_bi.add(term)
            bigramas_globales[term] = nombre_aspecto

        aspectos_limpios[nombre_aspecto] = {
            "unigramas": sorted(vistos_uni),
            "bigramas": sorted(vistos_bi),
        }

    return aspectos_limpios, errores


def actualizar_checksums(dir_recursos: Path) -> dict[str, str]:
    """Recalcula y escribe checksums_recursos.sha256 para los 3 recursos congelados."""
    archivos_obligatorios = [
        dir_recursos / "stopwords_en.txt",
        dir_recursos / "lexicon_sentimiento.json",
        dir_recursos / "aspectos_electronics.json",
    ]
    for fp in archivos_obligatorios:
        if not fp.exists():
            raise FileNotFoundError(f"Falta el recurso obligatorio para sellar: {fp}")

    hashes: dict[str, str] = {}
    ruta_checksums = dir_recursos / "checksums_recursos.sha256"
    with open(ruta_checksums, "w", encoding="utf-8", newline="\n") as cf:
        for fp in archivos_obligatorios:
            digest = calcular_sha256(fp)
            hashes[fp.name] = digest
            cf.write(f"{digest}  {fp.name}\n")
    return hashes


def main() -> None:
    dir_recursos = Path("recursos")
    ruta_sw = dir_recursos / "stopwords_en.txt"

    print("[1/3] Cargando stopwords y ejecutando validaciones automáticas...")
    stopwords = cargar_stopwords(ruta_sw)
    aspectos_validados, errores = validar_aspectos(ASPECTOS_ELECTRONICS, stopwords)

    if errores:
        print("\nERROR: El diccionario de aspectos NO pasó las validaciones:", file=sys.stderr)
        for err in errores:
            print(f"  - {err}", file=sys.stderr)
        sys.exit(1)

    print("      Validación anti-stopwords       : OK (0 conflictos)")
    print("      Validación formato/minúsculas   : OK (0 errores)")
    print("      Validación de unicidad          : OK (0 duplicados)")

    print("\n[2/3] Congelando recursos/aspectos_electronics.json...")
    ruta_aspectos = dir_recursos / "aspectos_electronics.json"
    with open(ruta_aspectos, "w", encoding="utf-8", newline="\n") as f:
        json.dump(aspectos_validados, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print("[3/3] Actualizando recursos/checksums_recursos.sha256 y reporte de auditoría...")
    hashes = actualizar_checksums(dir_recursos)

    resumen_aspectos = {}
    total_uni = 0
    total_bi = 0
    print("\nResumen del diccionario congelado:")
    print(f"  {'Aspecto':<15} {'Unigramas':>10} {'Bigramas':>10} {'Total':>10}")
    print("  " + "-" * 48)
    for asp, grupos in aspectos_validados.items():
        nu = len(grupos["unigramas"])
        nb = len(grupos["bigramas"])
        total_uni += nu
        total_bi += nb
        resumen_aspectos[asp] = {"unigramas": nu, "bigramas": nb, "total": nu + nb}
        print(f"  {asp:<15} {nu:>10} {nb:>10} {nu + nb:>10}")
    print("  " + "-" * 48)
    print(f"  {'TOTAL':<15} {total_uni:>10} {total_bi:>10} {total_uni + total_bi:>10}")

    reporte = {
        "creado_utc": datetime.now(timezone.utc).isoformat(),
        "archivo": ruta_aspectos.name,
        "categoria": "Electronics",
        "total_aspectos": len(aspectos_validados),
        "total_unigramas": total_uni,
        "total_bigramas": total_bi,
        "total_terminos": total_uni + total_bi,
        "validaciones": {
            "sin_stopwords": True,
            "formato_minusculas_estricto": True,
            "sin_duplicados_internos_ni_cruzados": True,
        },
        "detalle_por_aspecto": resumen_aspectos,
        "sha256_recursos_sellados": hashes,
    }
    ruta_reporte = dir_recursos / "reporte_aspectos.json"
    with open(ruta_reporte, "w", encoding="utf-8", newline="\n") as rf:
        json.dump(reporte, rf, indent=2, ensure_ascii=False)
        rf.write("\n")

    print(f"\nFase 2 sellada correctamente.")
    print(f"  Diccionario : {ruta_aspectos}")
    print(f"  Auditoría   : {ruta_reporte}")
    print(f"  Checksums   : {dir_recursos / 'checksums_recursos.sha256'}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Error al congelar aspectos: {exc}", file=sys.stderr)
        sys.exit(1)