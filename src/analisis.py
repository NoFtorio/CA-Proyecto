from collections import Counter
from datetime import datetime, timezone
import json
import re

CLASES = ("negativa", "neutral", "positiva")

# Expresiones regulares compiladas solo una vez
RE_HTML = re.compile(r"<[^>]+>")
RE_NEGACION = re.compile(r"\b(?:can't|won't|shan't|cannot|[a-z]+n't)\b")
RE_APOSTROFO = re.compile(r"'[a-z]+\b")
RE_PALABRAS = re.compile(r"[a-z]{2,}")


def crear_acumulador(nombres_aspectos: list[str]) -> dict:
    return {
        "total_resenas": 0,
        "sentimientos": {c: 0 for c in CLASES},
        "matriz_confusion": {real: {pred: 0 for pred in CLASES} for real in CLASES},
        "unigramas": Counter(),
        "bigramas": Counter(),
        "trigramas": Counter(),
        "aspectos": {
            asp: {c: 0 for c in CLASES} for asp in nombres_aspectos
        },
        "tendencias": {},  # {"YYYY-MM": {"negativa": 0, "neutral": 0, "positiva": 0}}
    }


def limpiar_texto(texto: str, stopwords: set[str]) -> list[str]:
    """Limpia una reseña y devuelve la lista de tokens útiles en minúsculas."""
    limpio = RE_HTML.sub(" ", texto)
    limpio = limpio.replace("’", "'").lower()
    limpio = RE_NEGACION.sub(" not ", limpio)
    limpio = RE_APOSTROFO.sub("", limpio)

    palabras = RE_PALABRAS.findall(limpio)
    return [p for p in palabras if p not in stopwords]


def clasificar_sentimiento(tokens: list[str], lexicon: dict[str, int]) -> str:
    """Suma los pesos enteros del lexicón y devuelve la etiqueta de sentimiento."""
    puntaje = 0
    for token in tokens:
        puntaje += lexicon.get(token, 0)

    if puntaje < 0:
        return "negativa"
    if puntaje > 0:
        return "positiva"
    return "neutral"


def etiqueta_por_estrellas(rating: float | int) -> str:
    """Convierte calificación 1..5 estrellas a clase de referencia aproximada."""
    if rating <= 2:
        return "negativa"
    if rating == 3:
        return "neutral"
    return "positiva"


def procesar_bloque(
    lineas_jsonl: list[str | bytes],
    recursos: dict,
    acumulador: dict | None = None,
) -> dict:
    """
    Recibe un bloque de líneas JSONL crudas, las analiza y actualiza el acumulador de resultados parciales.
    """
    stopwords = recursos["stopwords"]
    lexicon = recursos["lexicon"]
    aspectos = recursos["aspectos"]

    if acumulador is None:
        acumulador = crear_acumulador(list(aspectos.keys()))

    for linea in lineas_jsonl:
        if not linea or not linea.strip():
            continue

        registro = json.loads(linea)
        texto = registro.get("text", "")
        rating = registro.get("rating", 3)
        timestamp_ms = registro.get("timestamp")

        tokens = limpiar_texto(texto, stopwords)
        pred = clasificar_sentimiento(tokens, lexicon)
        real = etiqueta_por_estrellas(rating)

        # 1. Totales, sentimientos y matriz de confusión 3x3
        acumulador["total_resenas"] += 1
        acumulador["sentimientos"][pred] += 1
        acumulador["matriz_confusion"][real][pred] += 1

        # 2. Unigramas, bigramas y trigramas
        acumulador["unigramas"].update(tokens)

        n = len(tokens)
        bigramas = [f"{tokens[i]} {tokens[i + 1]}" for i in range(n - 1)]
        trigramas = [f"{tokens[i]} {tokens[i + 1]} {tokens[i + 2]}" for i in range(n - 2)]
        acumulador["bigramas"].update(bigramas)
        acumulador["trigramas"].update(trigramas)

        # 3. Detección de aspectos (isdisjoint se detiene en la primera coincidencia)
        set_uni = set(tokens)
        set_bi = set(bigramas)
        aspectos_detectados = []
        for nombre_asp, grupos in aspectos.items():
            menciona_uni = not set_uni.isdisjoint(grupos["unigramas"])
            menciona_bi = bool(set_bi) and not set_bi.isdisjoint(grupos["bigramas"])
            if menciona_uni or menciona_bi:
                acumulador["aspectos"][nombre_asp][pred] += 1
                aspectos_detectados.append(nombre_asp)

        # 4. Tendencias mensuales (sentimientos + aspectos mencionados)
        if timestamp_ms is not None:
            mes = datetime.fromtimestamp(timestamp_ms / 1000, tz=timezone.utc).strftime("%Y-%m")
            if mes not in acumulador["tendencias"]:
                acumulador["tendencias"][mes] = {
                    "negativa": 0,
                    "neutral": 0,
                    "positiva": 0,
                    "aspectos": {asp: 0 for asp in aspectos},
                }
            acumulador["tendencias"][mes][pred] += 1
            for nombre_asp in aspectos_detectados:
                acumulador["tendencias"][mes]["aspectos"][nombre_asp] += 1

    return acumulador


def combinar_resultados(base: dict, parcial: dict) -> dict:
    """
    Fase REDUCE: suma los conteos de `parcial` dentro de `base` y devuelve `base`.
    Esta función permite unir resultados de varios procesos o ranks de MPI.
    """
    base["total_resenas"] += parcial["total_resenas"]

    for c in CLASES:
        base["sentimientos"][c] += parcial["sentimientos"][c]

    for real in CLASES:
        for pred in CLASES:
            base["matriz_confusion"][real][pred] += parcial["matriz_confusion"][real][pred]

    base["unigramas"].update(parcial["unigramas"])
    base["bigramas"].update(parcial["bigramas"])
    base["trigramas"].update(parcial["trigramas"])

    for asp, conteos in parcial["aspectos"].items():
        for c in CLASES:
            base["aspectos"][asp][c] += conteos[c]

    for mes, datos_mes in parcial["tendencias"].items():
        if mes not in base["tendencias"]:
            base["tendencias"][mes] = {
                "negativa": 0,
                "neutral": 0,
                "positiva": 0,
                "aspectos": {asp: 0 for asp in base["aspectos"]},
            }
        for c in CLASES:
            base["tendencias"][mes][c] += datos_mes[c]
        for asp, conteo in datos_mes["aspectos"].items():
            base["tendencias"][mes]["aspectos"][asp] += conteo

    return base


if __name__ == "__main__":
    # Prueba unitaria + prueba de equivalencia Map-Reduce en 1,000 reseñas reales
    from src.recursos import cargar_recursos

    rec = cargar_recursos("recursos")

    # Prueba con una reseña sintética conocida
    linea_prueba = json.dumps({
        "text": "Great battery life!<br />But Bluetooth didn’t work with the screen.",
        "rating": 4,
        "timestamp": 1681516800000,  # 2023-04-15 UTC
    })
    res = procesar_bloque([linea_prueba], rec)
    assert res["total_resenas"] == 1
    assert res["bigramas"]["battery life"] == 1
    assert res["bigramas"]["not work"] == 1
    assert res["trigramas"]["great battery life"] == 1
    assert sum(res["aspectos"]["battery"].values()) == 1
    assert sum(res["aspectos"]["connectivity"].values()) == 1
    assert sum(res["aspectos"]["screen"].values()) == 1
    assert "2023-04" in res["tendencias"]
    print("[OK] Prueba sintética superada.")

    # Comprobar que procesar 1,000 reseñas juntas == procesar 500 + 500 y combinar
    with open("data/instances/I1_electronics_50k.jsonl", "r", encoding="utf-8") as f:
        primeras_mil = [next(f) for _ in range(1000)]

    completo = procesar_bloque(primeras_mil, rec)
    mitad_1 = procesar_bloque(primeras_mil[:500], rec)
    mitad_2 = procesar_bloque(primeras_mil[500:], rec)
    fusionado = combinar_resultados(mitad_1, mitad_2)

    assert completo == fusionado
    print("[OK] Equivalencia Map-Reduce exacta en 1,000 reseñas reales.")
    print("     Sentimientos:", completo["sentimientos"])
    print("     Top 5 bigramas:", completo["bigramas"].most_common(5))

    #python -m src.analisis