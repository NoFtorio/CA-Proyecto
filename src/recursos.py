import json
from pathlib import Path


def cargar_stopwords(ruta: Path) -> set[str]:
    """
    Lee el archivo de texto línea por línea y devuelve un conjunto (set)
    con cada palabra limpia ignorando líneas vacías.
    """
    stopwords: set[str] = set()

    with open(ruta, "r", encoding="utf-8") as f:
        for linea in f:
            palabra = linea.strip().lower()
            if palabra:  # Evita agregar líneas vacías
                stopwords.add(palabra)

    return stopwords


def cargar_lexicon(ruta: Path) -> dict[str, int]:
    """
    Lee lexicon_sentimiento.json y devuelve un diccionario {palabra: peso_entero}.
    """
    with open(ruta, "r", encoding="utf-8") as f:
        datos = json.load(f)

    # Si el JSON guarda metadatos y mete las palabras dentro de una clave interna
    if "lexicon" in datos and isinstance(datos["lexicon"], dict):
        datos = datos["lexicon"]
    elif "palabras" in datos and isinstance(datos["palabras"], dict):
        datos = datos["palabras"]

    lexicon: dict[str, int] = {}
    for palabra, peso in datos.items():
        clave = palabra.strip().lower()
        if clave:
            lexicon[clave] = int(peso)

    return lexicon


def cargar_aspectos(ruta: Path) -> dict[str, dict[str, set[str]]]:
    """
    Lee aspectos_electronics.json y devuelve por cada aspecto sus términos
    separados en dos conjuntos:
      - "unigramas": palabras sueltas ("battery")
      - "bigramas": frases de dos palabras ("battery life")
    """
    with open(ruta, "r", encoding="utf-8") as f:
        datos = json.load(f)

    if "aspectos" in datos and isinstance(datos["aspectos"], dict):
        datos = datos["aspectos"]

    aspectos: dict[str, dict[str, set[str]]] = {}

    for nombre, contenido in datos.items():
        unigramas: set[str] = set()
        bigramas: set[str] = set()

        # Soporta lista directa de términos o diccionario interno por aspecto
        if isinstance(contenido, list):
            terminos = contenido
        elif isinstance(contenido, dict) and "terminos" in contenido:
            terminos = contenido["terminos"]
        else:
            terminos = contenido.get("unigramas", []) + contenido.get("bigramas", [])

        for termino in terminos:
            limpio = termino.strip().lower()
            if not limpio:
                continue
            if " " in limpio:
                bigramas.add(limpio)
            else:
                unigramas.add(limpio)

        aspectos[nombre.strip().lower()] = {
            "unigramas": unigramas,
            "bigramas": bigramas,
        }

    return aspectos


def cargar_recursos(carpeta: str | Path = "recursos") -> dict:
    """
    Carga los tres recursos y los devuelve juntos
    en un diccionario con las llaves: "stopwords", "lexicon" y "aspectos".
    """
    ruta_base = Path(carpeta)
    if not ruta_base.exists():
        raise FileNotFoundError(f"No se encontró la carpeta de recursos: {ruta_base}")

    return {
        "stopwords": cargar_stopwords(ruta_base / "stopwords_en.txt"),
        "lexicon": cargar_lexicon(ruta_base / "lexicon_sentimiento.json"),
        "aspectos": cargar_aspectos(ruta_base / "aspectos_electronics.json"),
    }


if __name__ == "__main__":

    datos = cargar_recursos("recursos")
    print("Stopwords cargadas:", len(datos["stopwords"]))
    print("Palabras en lexicón:", len(datos["lexicon"]))
    print("Aspectos cargados:", list(datos["aspectos"].keys()))
    for nombre, grupos in datos["aspectos"].items():
        print(
            f"  - {nombre}: {len(grupos['unigramas'])} unigramas, "
            f"{len(grupos['bigramas'])} bigramas"
        )

    #python -m src.recursos