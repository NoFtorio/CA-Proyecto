#!/usr/bin/env python3
"""
Inspector exploratorio de instancias locales (.jsonl) generadas en Fase 1.
Verifica integridad, esquema, fechas, distribución de ratings y muestra ejemplos reales.
"""

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


def load_checksums(instances_dir: Path) -> dict[str, str]:
    checksum_file = instances_dir / "checksums.sha256"
    expected = {}
    if checksum_file.exists():
        with open(checksum_file, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 2:
                    expected[parts[1]] = parts[0]
    return expected


def compute_sha256(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def inspect_file(filepath: Path, expected_hash: str | None, n_samples: int, verify_hash: bool) -> None:
    size_mb = filepath.stat().st_size / (1024 * 1024)
    total = 0
    ratings = Counter()
    ref_classes = Counter()
    years = Counter()
    categories = Counter()
    unique_asins = set()
    field_types: dict[str, set[str]] = {}

    min_ts = None
    max_ts = None
    total_words = 0
    min_words = None
    max_words = 0
    samples = []

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            total += 1

            if total <= n_samples:
                samples.append(rec)

            # Tipos de campos (verificados en las primeras 1000 líneas para rapidez)
            if total <= 1000:
                for k, v in rec.items():
                    field_types.setdefault(k, set()).add(type(v).__name__)

            rating = rec["rating"]
            ratings[rating] += 1
            if rating <= 2:
                ref_classes["Negativa (1-2★)"] += 1
            elif rating == 3:
                ref_classes["Neutral  (3★)  "] += 1
            else:
                ref_classes["Positiva (4-5★)"] += 1

            ts = rec["timestamp"]
            if min_ts is None or ts < min_ts:
                min_ts = ts
            if max_ts is None or ts > max_ts:
                max_ts = ts
            year = datetime.fromtimestamp(ts // 1000, tz=timezone.utc).year
            years[year] += 1

            categories[rec["category"]] += 1
            unique_asins.add(rec["parent_asin"])

            wc = len(rec["text"].split())
            total_words += wc
            if min_words is None or wc < min_words:
                min_words = wc
            if wc > max_words:
                max_words = wc

    # Estado de integridad
    hash_status = "No verificado (usa --verify-hash)"
    if verify_hash:
        if expected_hash is None:
            hash_status = "Sin registro en checksums.sha256"
        else:
            actual = compute_sha256(filepath)
            hash_status = "OK (SHA-256 coincide)" if actual == expected_hash else "ERROR (SHA-256 distinto)"

    min_date = datetime.fromtimestamp(min_ts // 1000, tz=timezone.utc).strftime("%Y-%m-%d")
    max_date = datetime.fromtimestamp(max_ts // 1000, tz=timezone.utc).strftime("%Y-%m-%d")
    avg_words = total_words / total if total else 0

    print("=" * 78)
    print(f"ARCHIVO: {filepath.name}")
    print("=" * 78)
    print(f"  Registros totales : {total:,}")
    print(f"  Tamaño en disco   : {size_mb:.2f} MB")
    print(f"  Integridad        : {hash_status}")
    print(f"  Categorías        : {dict(categories)}")
    print(f"  Productos únicos  : {len(unique_asins):,} (parent_asin)")
    print(f"  Rango de fechas   : {min_date}  -->  {max_date} (UTC)")
    print(f"  Palabras/reseña   : min={min_words} | promedio={avg_words:.1f} | max={max_words}")

    print("\n  Esquema y tipos:")
    for k, types in field_types.items():
        print(f"    - {k:<14}: {', '.join(sorted(types))}")

    print("\n  Distribución de calificaciones (rating):")
    for star in [1, 2, 3, 4, 5]:
        cnt = ratings[star]
        pct = (cnt / total) * 100
        bar = "#" * int(pct // 2)
        print(f"    {star} estrella(s): {cnt:>10,} ({pct:5.2f}%)  {bar}")

    print("\n  Clases aproximadas de referencia:")
    for label in ["Negativa (1-2★)", "Neutral  (3★)  ", "Positiva (4-5★)"]:
        cnt = ref_classes[label]
        pct = (cnt / total) * 100
        print(f"    {label}: {cnt:>10,} ({pct:5.2f}%)")

    print("\n  Top 8 años con más reseñas:")
    for yr, cnt in years.most_common(8):
        pct = (cnt / total) * 100
        print(f"    {yr}: {cnt:>10,} ({pct:5.2f}%)")

    print(f"\n  Primeras {len(samples)} reseñas de muestra:")
    for i, s in enumerate(samples, 1):
        dt = datetime.fromtimestamp(s["timestamp"] // 1000, tz=timezone.utc).strftime("%Y-%m-%d")
        preview = s["text"][:140] + ("..." if len(s["text"]) > 140 else "")
        print(f"    [{i}] {dt} | {s['rating']}★ | ASIN: {s['parent_asin']}")
        print(f"        \"{preview}\"")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspecciona las instancias locales .jsonl.")
    parser.add_argument(
        "--dir",
        type=Path,
        default=Path("data/instances"),
        help="Carpeta que contiene las instancias (default: data/instances)",
    )
    parser.add_argument(
        "--file",
        type=Path,
        default=None,
        help="Inspeccionar un único archivo específico.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=3,
        help="Número de reseñas de ejemplo a mostrar por archivo (default: 3).",
    )
    parser.add_argument(
        "--verify-hash",
        action="store_true",
        help="Recalcular y validar SHA-256 contra checksums.sha256.",
    )
    args = parser.parse_args()

    if args.file is not None:
        expected = load_checksums(args.file.parent).get(args.file.name)
        inspect_file(args.file, expected, args.samples, args.verify_hash)
        return

    expected_map = load_checksums(args.dir)
    files = sorted(args.dir.glob("*.jsonl"))
    if not files:
        print(f"No se encontraron archivos .jsonl en {args.dir}")
        return

    for fp in files:
        inspect_file(fp, expected_map.get(fp.name), args.samples, args.verify_hash)


if __name__ == "__main__":
    main()