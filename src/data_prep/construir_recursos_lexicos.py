#!/usr/bin/env python3
"""
Fase 2 (Parte A): Descarga desde fuentes oficiales, depuración y congelamiento
de recursos léxicos inmutables en inglés:
  - recursos/stopwords_en.txt         (Base NLTK excluyendo negaciones clave)
  - recursos/lexicon_sentimiento.json (VADER unigramas alfabéticos escalados x10 a enteros)
  - recursos/reporte_recursos_lexicos.json
  - recursos/checksums_recursos.sha256
"""

import hashlib
import io
import json
import re
import sys
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

URL_NLTK_STOPWORDS = (
    "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/"
    "packages/corpora/stopwords.zip"
)
URL_VADER_LEXICON = (
    "https://raw.githubusercontent.com/cjhutto/vaderSentiment/master/"
    "vaderSentiment/vader_lexicon.txt"
)

# Negaciones que se conservan en los tokens (se sacan de stopwords)
# y se excluyen del lexicón aditivo para no penalizar frases como "no issues" / "no problem".
NEGACIONES_PROTEGIDAS = {"not", "no", "nor", "never"}

# Solo tokens alfabéticos puros ASCII de 2 o más letras
RE_UNIGRAMA_ALFABETICO = re.compile(r"^[a-z]{2,}$")


def descargar_bytes(url: str) -> bytes:
    """Descarga un recurso remoto devolviendo su contenido en bytes."""
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "CA-Proyecto-Academico/1.0"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def calcular_sha256(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        while bloque := f.read(1024 * 1024):
            h.update(bloque)
    return h.hexdigest()


def construir_stopwords(dir_recursos: Path) -> tuple[set[str], dict]:
    """Descarga stopwords/english de NLTK y congela recursos/stopwords_en.txt."""
    print("[1/3] Descargando lista oficial de stopwords (NLTK)...")
    zip_bytes = descargar_bytes(URL_NLTK_STOPWORDS)

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        contenido = zf.read("stopwords/english").decode("utf-8")

    brutas = [
        linea.strip().lower()
        for linea in contenido.splitlines()
        if linea.strip()
    ]
    conjunto_bruto = set(brutas)

    removidas_por_negacion = sorted(conjunto_bruto & NEGACIONES_PROTEGIDAS)
    ya_ausentes = sorted(NEGACIONES_PROTEGIDAS - conjunto_bruto)
    finales = sorted(conjunto_bruto - NEGACIONES_PROTEGIDAS)

    ruta_salida = dir_recursos / "stopwords_en.txt"
    with open(ruta_salida, "w", encoding="utf-8", newline="\n") as f:
        for palabra in finales:
            f.write(palabra + "\n")

    print(
        f"      Stopwords NLTK brutas: {len(conjunto_bruto)} | "
        f"Excluidas por política de negación: {removidas_por_negacion} | "
        f"Congeladas: {len(finales)}"
    )

    meta = {
        "archivo": ruta_salida.name,
        "fuente_oficial": URL_NLTK_STOPWORDS,
        "total_nltk_original": len(conjunto_bruto),
        "negaciones_protegidas_configuradas": sorted(NEGACIONES_PROTEGIDAS),
        "negaciones_removidas_de_nltk": removidas_por_negacion,
        "negaciones_ya_ausentes_en_nltk": ya_ausentes,
        "total_congeladas": len(finales),
    }
    return set(finales), meta


def construir_lexicon_vader(dir_recursos: Path, stopwords: set[str]) -> dict:
    """
    Descarga vader_lexicon.txt, conserva solo unigramas alfabéticos [a-z]{2,},
    excluye negaciones protegidas y escala los puntajes x10 a enteros exactos [-40, +40].
    """
    print("[2/3] Descargando y depurando lexicón oficial VADER...")
    texto = descargar_bytes(URL_VADER_LEXICON).decode("utf-8")

    lexicon: dict[str, int] = {}
    descartadas = {
        "no_alfabetico_o_simbolo": 0,
        "negacion_protegida": [],
        "peso_cero": 0,
        "duplicadas_minusculas": 0,
    }
    total_lineas = 0

    for linea in texto.splitlines():
        linea = linea.strip()
        if not linea:
            continue
        partes = linea.split("\t")
        if len(partes) < 2:
            continue

        total_lineas += 1
        token_bruto = partes[0].strip()
        token = token_bruto.lower()

        if not RE_UNIGRAMA_ALFABETICO.match(token):
            descartadas["no_alfabetico_o_simbolo"] += 1
            continue

        puntaje_float = float(partes[1])
        puntaje_entero = int(round(puntaje_float * 10))

        if token in NEGACIONES_PROTEGIDAS:
            descartadas["negacion_protegida"].append(
                {"token": token, "peso_vader_original": puntaje_float, "peso_x10": puntaje_entero}
            )
            continue

        if puntaje_entero == 0:
            descartadas["peso_cero"] += 1
            continue

        if token in lexicon:
            descartadas["duplicadas_minusculas"] += 1
            # Priorizar coincidencia exacta en minúsculas si existiera una variante en mayúsculas
            if token_bruto == token:
                lexicon[token] = puntaje_entero
            continue

        lexicon[token] = puntaje_entero

    # Auditoría de solapamiento con stopwords (informativo: stopwords se filtran antes del sentimiento)
    solapadas_con_stopwords = sorted(set(lexicon.keys()) & stopwords)
    for sw in solapadas_con_stopwords:
        del lexicon[sw]

    lexicon_ordenado = dict(sorted(lexicon.items()))
    ruta_salida = dir_recursos / "lexicon_sentimiento.json"
    with open(ruta_salida, "w", encoding="utf-8", newline="\n") as f:
        json.dump(lexicon_ordenado, f, indent=2, ensure_ascii=False)
        f.write("\n")

    positivos = sum(1 for v in lexicon_ordenado.values() if v > 0)
    negativos = sum(1 for v in lexicon_ordenado.values() if v < 0)
    pesos = list(lexicon_ordenado.values())

    print(
        f"      Entradas VADER brutas: {total_lineas:,} | "
        f"Congeladas: {len(lexicon_ordenado):,} "
        f"(Positivas: {positivos:,} | Negativas: {negativos:,})"
    )
    print(
        f"      Rango de pesos enteros (x10): [{min(pesos)}, {max(pesos)}] | "
        f"Negaciones excluidas: {descartadas['negacion_protegida']}"
    )
    if solapadas_con_stopwords:
        print(
            f"      Eliminadas por solaparse con stopwords ({len(solapadas_con_stopwords)}): "
            f"{solapadas_con_stopwords}"
        )

    muestra_ejemplos = {
        k: lexicon_ordenado[k]
        for k in ["excellent", "great", "good", "reliable", "bad", "poor", "broken", "terrible", "defective"]
        if k in lexicon_ordenado
    }

    return {
        "archivo": ruta_salida.name,
        "fuente_oficial": URL_VADER_LEXICON,
        "total_entradas_vader_original": total_lineas,
        "escala": "enteros_x10 (equivalente exacto a VADER original [-4.0, +4.0])",
        "rango_min": min(pesos),
        "rango_max": max(pesos),
        "total_congeladas": len(lexicon_ordenado),
        "total_positivas": positivos,
        "total_negativas": negativos,
        "descartadas": descartadas,
        "solapadas_con_stopwords_eliminadas": solapadas_con_stopwords,
        "ejemplos_verificacion": muestra_ejemplos,
    }


def main() -> None:
    dir_recursos = Path("recursos")
    dir_recursos.mkdir(parents=True, exist_ok=True)

    stopwords, meta_sw = construir_stopwords(dir_recursos)
    meta_lex = construir_lexicon_vader(dir_recursos, stopwords)

    print("[3/3] Generando reporte técnico y checksums SHA-256 en recursos/...")
    archivos_sellados = [
        dir_recursos / "stopwords_en.txt",
        dir_recursos / "lexicon_sentimiento.json",
    ]
    hashes = {}
    ruta_checksums = dir_recursos / "checksums_recursos.sha256"
    with open(ruta_checksums, "w", encoding="utf-8", newline="\n") as cf:
        for fp in archivos_sellados:
            digest = calcular_sha256(fp)
            hashes[fp.name] = digest
            cf.write(f"{digest}  {fp.name}\n")

    reporte = {
        "creado_utc": datetime.now(timezone.utc).isoformat(),
        "politica_tokenizacion": {
            "html_unescape": True,
            "eliminacion_etiquetas_html": "<[^>]+> -> espacio",
            "normalizacion_apostrofos_unicode": True,
            "regex_token": "[a-z]+(?:'[a-z]+)?",
            "contracciones_negativas_a_not": True,
            "longitud_minima_token": 2,
        },
        "stopwords": meta_sw,
        "lexicon": meta_lex,
        "sha256": hashes,
    }

    ruta_reporte = dir_recursos / "reporte_recursos_lexicos.json"
    with open(ruta_reporte, "w", encoding="utf-8", newline="\n") as rf:
        json.dump(reporte, rf, indent=2, ensure_ascii=False)
        rf.write("\n")

    print(f"\nListo. Recursos congelados en: {dir_recursos}/")
    print(f"Reporte de auditoría:          {ruta_reporte}")
    print(f"Checksums SHA-256:             {ruta_checksums}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Error al construir recursos léxicos: {exc}", file=sys.stderr)
        sys.exit(1)