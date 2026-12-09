#!/usr/bin/env python3
"""
Fase 2 (Parte B): Exploración empírica sobre I1 (50,000 reseñas) usando
los recursos congelados (stopwords + VADER).
Extrae Top-150 unigramas y bigramas, audita negaciones ("no" / "not")
y sondea cobertura real de términos candidatos para curar aspectos_electronics.json.
"""

import argparse
import html
import json
import re
import time
from collections import Counter
from pathlib import Path

try:
    import orjson

    def cargar_json_linea(linea: bytes) -> dict:
        return orjson.loads(linea)
except ImportError:
    def cargar_json_linea(linea: bytes) -> dict:
        return json.loads(linea.decode("utf-8"))


RE_ETIQUETA_HTML = re.compile(r"<[^>]+>")
RE_TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?")
TRADUCCION_APOSTROFOS = str.maketrans({"’": "'", "‘": "'", "`": "'", "´": "'"})

# Contracciones negativas estándar -> unificadas al token "not"
CONTRACCIONES_NEGATIVAS = {
    "don't": "not",
    "doesn't": "not",
    "didn't": "not",
    "won't": "not",
    "can't": "not",
    "isn't": "not",
    "aren't": "not",
    "wasn't": "not",
    "weren't": "not",
    "haven't": "not",
    "hasn't": "not",
    "hadn't": "not",
    "wouldn't": "not",
    "couldn't": "not",
    "shouldn't": "not",
    "mustn't": "not",
    "needn't": "not",
    "shan't": "not",
    "ain't": "not",
}

# Términos semilla amplios para sondear cobertura real en I1 (antes de curar y congelar)
SONDEO_ASPECTOS = {
    "battery": {
        "unigramas": ["battery", "batteries", "charger", "charging", "charge", "rechargeable", "power"],
        "bigramas": ["battery life", "fast charging", "usb charging", "power bank"],
    },
    "camera": {
        "unigramas": ["camera", "cameras", "photo", "photos", "picture", "pictures", "lens", "lenses", "video", "focus", "zoom"],
        "bigramas": ["picture quality", "image quality", "video quality", "camera quality"],
    },
    "screen": {
        "unigramas": ["screen", "screens", "display", "brightness", "resolution", "monitor", "touchscreen", "glare", "pixels"],
        "bigramas": ["screen protector", "touch screen", "screen size", "screen quality", "display quality"],
    },
    "connectivity": {
        "unigramas": ["bluetooth", "wifi", "wireless", "connection", "connect", "connected", "connectivity", "signal", "pairing", "pair", "usb", "hdmi", "cable", "cables", "cord", "adapter", "port", "ports", "router"],
        "bigramas": ["wi fi", "usb cable", "hdmi cable", "bluetooth connection", "wifi signal"],
    },
    "quality": {
        "unigramas": ["quality", "material", "materials", "durability", "durable", "sturdy", "build", "flimsy", "plastic", "solid", "heavy", "lightweight", "broken", "defective"],
        "bigramas": ["build quality", "good quality", "great quality", "poor quality", "high quality", "well made"],
    },
    "price": {
        "unigramas": ["price", "prices", "priced", "cost", "costs", "expensive", "cheap", "cheaper", "value", "worth", "money", "affordable", "deal", "budget"],
        "bigramas": ["worth money", "good price", "great price", "great value", "good value", "waste money", "price point"],
    },
    "audio_candidato": {
        "unigramas": ["sound", "audio", "volume", "bass", "headphones", "earbuds", "speaker", "speakers", "microphone", "mic", "noise", "treble", "stereo"],
        "bigramas": ["sound quality", "noise canceling", "noise cancelling", "audio quality", "ear buds"],
    },
}


def limpiar_y_tokenizar(texto: str, stopwords: frozenset[str]) -> list[str]:
    """Tubería determinista de limpieza que heredará src/nucleo/preprocesador.py."""
    texto = html.unescape(texto)
    texto = RE_ETIQUETA_HTML.sub(" ", texto)
    texto = texto.lower().translate(TRADUCCION_APOSTROFOS)

    tokens_limpios: list[str] = []
    for tok in RE_TOKEN.findall(texto):
        if "'" in tok:
            if tok in CONTRACCIONES_NEGATIVAS:
                tokens_limpios.append("not")
                continue
            if tok in stopwords:
                continue
            if tok.endswith("'s"):
                tok = tok[:-2]
            else:
                tok = tok.split("'", 1)[0]

        if len(tok) < 2 or tok in stopwords:
            continue
        tokens_limpios.append(tok)

    return tokens_limpios


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Explora Top-150 unigramas, bigramas, negaciones y aspectos en I1."
    )
    parser.add_argument(
        "--entrada",
        type=Path,
        default=Path("data/instances/I1_electronics_50k.jsonl"),
        help="Ruta a la instancia I1 (default: data/instances/I1_electronics_50k.jsonl)",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=150,
        help="Número de n-gramas a guardar en el JSON de exploración (default: 150)",
    )
    parser.add_argument(
        "--salida",
        type=Path,
        default=Path("salidas/exploracion_i1_ngramas.json"),
        help="Archivo JSON de salida con los resultados completos.",
    )
    args = parser.parse_args()

    ruta_sw = Path("recursos/stopwords_en.txt")
    ruta_lex = Path("recursos/lexicon_sentimiento.json")
    if not ruta_sw.exists() or not ruta_lex.exists():
        raise FileNotFoundError(
            "Primero ejecuta: python3 src/data_prep/construir_recursos_lexicos.py"
        )

    with open(ruta_sw, "r", encoding="utf-8") as f:
        stopwords = frozenset(line.strip() for line in f if line.strip())
    with open(ruta_lex, "r", encoding="utf-8") as f:
        lexicon: dict[str, int] = json.load(f)

    # Conjuntos rápidos para el sondeo de aspectos
    sondeo_unigramas = {
        asp: frozenset(cfg["unigramas"]) for asp, cfg in SONDEO_ASPECTOS.items()
    }
    sondeo_bigramas = {
        asp: frozenset(cfg["bigramas"]) for asp, cfg in SONDEO_ASPECTOS.items()
    }

    conteo_unigramas = Counter()
    conteo_bigramas = Counter()
    bigramas_con_not = Counter()
    bigramas_con_no = Counter()

    # Conteo de reseñas únicas por aspecto y por término candidato
    resenas_por_aspecto = Counter()
    resenas_por_termino = {asp: Counter() for asp in SONDEO_ASPECTOS}

    # Chequeo rápido del lexicón VADER
    sentimientos_pred = Counter()
    resenas_con_match_lexico = 0
    total_resenas = 0
    total_tokens = 0

    t0 = time.perf_counter()
    with open(args.entrada, "rb") as f:
        for linea in f:
            reg = cargar_json_linea(linea)
            total_resenas += 1
            tokens = limpiar_y_tokenizar(reg["text"], stopwords)
            n_tok = len(tokens)
            total_tokens += n_tok

            if n_tok == 0:
                sentimientos_pred["neutral"] += 1
                continue

            conteo_unigramas.update(tokens)

            # Bigramas consecutivos
            bigramas = [f"{tokens[i]} {tokens[i + 1]}" for i in range(n_tok - 1)]
            if bigramas:
                conteo_bigramas.update(bigramas)
                for bg in bigramas:
                    if bg.startswith("not "):
                        bigramas_con_not[bg] += 1
                    elif bg.startswith("no "):
                        bigramas_con_no[bg] += 1

            # Chequeo rápido de cobertura del lexicón
            puntaje = 0
            tuvo_match = False
            for tok in tokens:
                w = lexicon.get(tok)
                if w is not None:
                    puntaje += w
                    tuvo_match = True
            if tuvo_match:
                resenas_con_match_lexico += 1
            if puntaje > 0:
                sentimientos_pred["positiva"] += 1
            elif puntaje < 0:
                sentimientos_pred["negativa"] += 1
            else:
                sentimientos_pred["neutral"] += 1

            # Sondeo de aspectos (máximo 1 vez por reseña)
            set_uni = set(tokens)
            set_bi = set(bigramas)
            for asp in SONDEO_ASPECTOS:
                hits_u = set_uni & sondeo_unigramas[asp]
                hits_b = set_bi & sondeo_bigramas[asp]
                if hits_u or hits_b:
                    resenas_por_aspecto[asp] += 1
                    for term in hits_u:
                        resenas_por_termino[asp][term] += 1
                    for term in hits_b:
                        resenas_por_termino[asp][term] += 1

    duracion = time.perf_counter() - t0

    top_uni = conteo_unigramas.most_common(args.top_n)
    top_bi = conteo_bigramas.most_common(args.top_n)
    top_not = bigramas_con_not.most_common(25)
    top_no = bigramas_con_no.most_common(25)

    # Guardar archivo completo Top-150
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    resultado_json = {
        "archivo_analizado": str(args.entrada),
        "total_resenas": total_resenas,
        "total_tokens_limpios": total_tokens,
        "vocabulario_unico_unigramas": len(conteo_unigramas),
        "vocabulario_unico_bigramas": len(conteo_bigramas),
        "tiempo_segundos": round(duracion, 2),
        "chequeo_lexicon_vader": {
            "resenas_con_al_menos_1_match": resenas_con_match_lexico,
            "porcentaje_cobertura": round((resenas_con_match_lexico / total_resenas) * 100, 2),
            "distribucion_predicha": dict(sentimientos_pred),
        },
        "top_unigramas": top_uni,
        "top_bigramas": top_bi,
        "top_bigramas_not": top_not,
        "top_bigramas_no": top_no,
        "sondeo_aspectos": {
            asp: {
                "resenas_unicas": resenas_por_aspecto[asp],
                "porcentaje_corpus": round((resenas_por_aspecto[asp] / total_resenas) * 100, 2),
                "terminos": resenas_por_termino[asp].most_common(),
            }
            for asp in SONDEO_ASPECTOS
        },
    }
    with open(args.salida, "w", encoding="utf-8", newline="\n") as out:
        json.dump(resultado_json, out, indent=2, ensure_ascii=False)
        out.write("\n")

    # Reporte legible en consola
    print("=" * 80)
    print(f"EXPLORACIÓN EMPÍRICA DE I1 ({total_resenas:,} reseñas en {duracion:.2f} s)")
    print("=" * 80)
    print(f"  Tokens limpios totales    : {total_tokens:,} (promedio {total_tokens / total_resenas:.1f}/reseña)")
    print(f"  Unigramas únicos          : {len(conteo_unigramas):,}")
    print(f"  Bigramas únicos           : {len(conteo_bigramas):,}")
    print(
        f"  Cobertura lexicón VADER   : {resenas_con_match_lexico:,}/{total_resenas:,} "
        f"({(resenas_con_match_lexico / total_resenas) * 100:.2f}%)"
    )
    print(
        f"  Predicción preliminar I1  : "
        f"Pos={sentimientos_pred['positiva']:,} ({sentimientos_pred['positiva']/total_resenas*100:.1f}%) | "
        f"Neu={sentimientos_pred['neutral']:,} ({sentimientos_pred['neutral']/total_resenas*100:.1f}%) | "
        f"Neg={sentimientos_pred['negativa']:,} ({sentimientos_pred['negativa']/total_resenas*100:.1f}%)"
    )

    print("\n--- TOP 50 UNIGRAMAS (completo Top-150 en JSON) ---")
    for i in range(0, 50, 5):
        fila = "  ".join(f"{i+j+1:>2}. {w:<13} {c:>6,}" for j, (w, c) in enumerate(top_uni[i:i+5]))
        print(f"  {fila}")

    print("\n--- TOP 40 BIGRAMAS (completo Top-150 en JSON) ---")
    for i in range(0, 40, 2):
        fila = "   |   ".join(f"{i+j+1:>2}. {bg:<22} {c:>6,}" for j, (bg, c) in enumerate(top_bi[i:i+2]))
        print(f"  {fila}")

    print("\n--- AUDITORÍA DE NEGACIONES: TOP 15 'not ...' vs TOP 15 'no ...' ---")
    for i in range(15):
        left = f"{top_not[i][0]:<22} {top_not[i][1]:>5,}" if i < len(top_not) else ""
        right = f"{top_no[i][0]:<22} {top_no[i][1]:>5,}" if i < len(top_no) else ""
        print(f"  {i+1:>2}. {left}   |   {right}")

    print("\n--- SONDEO DE ASPECTOS CANDIDATOS (% de reseñas que mencionan cada aspecto) ---")
    for asp in SONDEO_ASPECTOS:
        cnt = resenas_por_aspecto[asp]
        pct = (cnt / total_resenas) * 100
        top_terms = ", ".join(f"{t}({c:,})" for t, c in resenas_por_termino[asp].most_common(8))
        print(f"  {asp:<16}: {cnt:>6,} ({pct:5.2f}%) -> {top_terms}")

    print(f"\nResultado completo Top-{args.top_n} guardado en: {args.salida}")


if __name__ == "__main__":
    main()