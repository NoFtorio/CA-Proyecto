#!/usr/bin/env python3
"""
Fase 1: Construcción local, saneamiento y muestreo determinista de instancias
I1 (50k), I2 (250k), I3 (1M) y opcionalmente I4 (5M) desde Amazon Reviews 2023 (Electronics).
"""

import argparse
import gzip
import hashlib
import io
import json
import random
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_URL = (
    "https://mcauleylab.ucsd.edu/public_datasets/data/"
    "amazon_2023/raw/review_categories/Electronics.jsonl.gz"
)

INSTANCE_SIZES = {
    "I1": ("I1_electronics_50k.jsonl", 50_000),
    "I2": ("I2_electronics_250k.jsonl", 250_000),
    "I3": ("I3_electronics_1M.jsonl", 1_000_000),
    #"I4": ("I4_electronics_5M.jsonl", 5_000_000),
}


def open_source_stream(local_file: Path | None, url: str):
    """Abre un flujo de texto línea por línea desde archivo local o URL oficial."""
    if local_file is not None:
        if not local_file.exists():
            raise FileNotFoundError(f"No se encontró el archivo local: {local_file}")
        if local_file.suffix == ".gz":
            return gzip.open(local_file, mode="rt", encoding="utf-8", errors="replace"), None
        return open(local_file, mode="r", encoding="utf-8", errors="replace"), None

    req = urllib.request.Request(
        url,
        headers={"User-Agent": "CA-Proyecto-Academico/1.0"},
    )
    resp = urllib.request.urlopen(req, timeout=60)
    if url.endswith(".gz"):
        gz_stream = gzip.GzipFile(fileobj=resp, mode="rb")
        text_stream = io.TextIOWrapper(gz_stream, encoding="utf-8", errors="replace")
        return text_stream, resp
    text_stream = io.TextIOWrapper(resp, encoding="utf-8", errors="replace")
    return text_stream, resp


def sanitize_record(raw_line: str, category: str) -> tuple[dict | None, str | None]:
    """
    Valida y proyecta únicamente los 5 campos requeridos.
    Devuelve (registro_limpio, None) o (None, motivo_descarte).
    """
    try:
        obj = json.loads(raw_line)
    except json.JSONDecodeError:
        return None, "json_error"

    text = obj.get("text")
    if not isinstance(text, str):
        return None, "empty_text"
    # Normaliza saltos de línea internos para garantizar 1 JSON por línea física
    text_clean = text.replace("\r", " ").replace("\n", " ").strip()
    if not text_clean:
        return None, "empty_text"

    rating = obj.get("rating")
    if not isinstance(rating, (int, float)) or not (1 <= rating <= 5):
        return None, "invalid_rating"

    timestamp = obj.get("timestamp")
    if not isinstance(timestamp, (int, float)) or timestamp <= 0:
        return None, "invalid_timestamp"

    parent_asin = obj.get("parent_asin") or obj.get("asin") or "UNKNOWN"

    clean = {
        "text": text_clean,
        "rating": int(round(rating)),
        "timestamp": int(timestamp),
        "parent_asin": str(parent_asin),
        "category": category,
    }
    return clean, None


def extract_master_file(
    master_path: Path,
    target_count: int,
    local_file: Path | None,
    url: str,
    category: str,
) -> dict:
    """Extrae y sanea exactamente `target_count` reseñas válidas al disco."""
    stats = {
        "raw_lines_read": 0,
        "valid_kept": 0,
        "discarded_json_error": 0,
        "discarded_empty_text": 0,
        "discarded_invalid_rating": 0,
        "discarded_invalid_timestamp": 0,
    }

    t0 = time.perf_counter()
    print(f"[1/3] Generando archivo maestro limpio: {master_path.name} ({target_count:,} reseñas)")
    print(f"      Fuente: {local_file if local_file else url}")

    text_stream, raw_resp = open_source_stream(local_file, url)
    try:
        with open(master_path, mode="w", encoding="utf-8", newline="\n") as out_f:
            for raw_line in text_stream:
                stats["raw_lines_read"] += 1
                clean, err = sanitize_record(raw_line, category)
                if err is not None:
                    stats[f"discarded_{err}"] += 1
                    continue

                out_f.write(json.dumps(clean, ensure_ascii=False) + "\n")
                stats["valid_kept"] += 1

                if stats["valid_kept"] % 50_000 == 0:
                    elapsed = time.perf_counter() - t0
                    rate = stats["valid_kept"] / elapsed
                    pct = (stats["valid_kept"] / target_count) * 100
                    print(
                        f"      Progreso: {stats['valid_kept']:,}/{target_count:,} "
                        f"({pct:5.1f}%) | {rate:,.0f} reg/s | {elapsed:.1f}s"
                    )

                if stats["valid_kept"] >= target_count:
                    break
    finally:
        text_stream.close()
        if raw_resp is not None:
            raw_resp.close()

    if stats["valid_kept"] < target_count:
        raise RuntimeError(
            f"La fuente terminó antes de alcanzar {target_count:,} registros válidos "
            f"(solo se obtuvieron {stats['valid_kept']:,})."
        )

    stats["extraction_seconds"] = round(time.perf_counter() - t0, 2)
    return stats


def build_nested_subinstances(
    master_path: Path,
    master_size: int,
    out_dir: Path,
    subinstances: list[tuple[str, str, int]],
    seed: int,
) -> None:
    """
    Genera subinstancias anidadas (I1 ⊂ I2 ⊂ I3 [⊂ I4]) con semilla fija
    en una sola pasada de lectura secuencial (bajo uso de RAM).
    """
    print(f"\n[2/3] Generando subinstancias deterministas anidadas (seed={seed})...")
    rng = random.Random(seed)

    # Ordenamos de mayor a menor para construir el anidamiento
    ordered = sorted(subinstances, key=lambda x: x[2], reverse=True)
    index_sets: dict[str, set[int]] = {}
    current_pool: list[int] | range = range(master_size)

    for key, filename, size in ordered:
        chosen = rng.sample(current_pool, size)
        chosen.sort()  # Determinismo independiente de PYTHONHASHSEED
        index_sets[key] = set(chosen)
        current_pool = chosen
        print(f"      Índices seleccionados para {key} ({filename}): {size:,}")

    t0 = time.perf_counter()
    writers = {
        key: open(out_dir / filename, mode="w", encoding="utf-8", newline="\n")
        for key, filename, _ in ordered
    }

    try:
        with open(master_path, mode="r", encoding="utf-8") as in_f:
            for idx, line in enumerate(in_f):
                for key, idx_set in index_sets.items():
                    if idx in idx_set:
                        writers[key].write(line)
    finally:
        for f in writers.values():
            f.close()

    print(f"      Subinstancias escritas en {time.perf_counter() - t0:.2f}s.")


def compute_sha256(filepath: Path) -> str:
    """Calcula el hash SHA-256 leyendo en bloques de 1 MB."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def write_checksums_and_report(
    out_dir: Path,
    generated_files: list[Path],
    extraction_stats: dict,
    seed: int,
    source_desc: str,
) -> None:
    """Genera checksums.sha256 y dataset_build_report.json para reproducibilidad."""
    print("\n[3/3] Calculando hashes SHA-256 y guardando reporte de construcción...")
    checksum_path = out_dir / "checksums.sha256"
    files_meta = {}

    with open(checksum_path, "w", encoding="utf-8", newline="\n") as cf:
        for fp in generated_files:
            digest = compute_sha256(fp)
            size_mb = round(fp.stat().st_size / (1024 * 1024), 2)
            cf.write(f"{digest}  {fp.name}\n")
            files_meta[fp.name] = {
                "size_mb": size_mb,
                "sha256": digest,
            }
            print(f"      {fp.name:<30} | {size_mb:>7.2f} MB | {digest[:16]}...")

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "category": "Electronics",
        "source": source_desc,
        "seed": seed,
        "sampling_strategy": "nested_deterministic_without_replacement",
        "extraction_stats": extraction_stats,
        "files": files_meta,
    }
    report_path = out_dir / "dataset_build_report.json"
    with open(report_path, "w", encoding="utf-8") as rf:
        json.dump(report, rf, indent=2, ensure_ascii=False)

    print(f"\nListo. Checksums guardados en: {checksum_path}")
    print(f"Reporte técnico guardado en:   {report_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Construye instancias locales deterministas (I1-I3 o I1-I4) de Electronics."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/instances"),
        help="Carpeta destino para las instancias .jsonl (default: data/instances)",
    )
    parser.add_argument(
        "--local-file",
        type=Path,
        default=None,
        help="Ruta a un Electronics.jsonl o Electronics.jsonl.gz ya descargado localmente.",
    )
    parser.add_argument(
        "--url",
        type=str,
        default=DEFAULT_URL,
        help="URL remota oficial si no se usa --local-file.",
    )
    parser.add_argument(
        "--include-i4",
        action="store_true",
        help="Generar también I4 (5,000,000 reseñas). Por defecto genera I1, I2 e I3.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semilla fija para el muestreo determinista (default: 42).",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.include_i4:
        master_key = "I4"
        sub_keys = ["I1", "I2", "I3"]
    else:
        master_key = "I3"
        sub_keys = ["I1", "I2"]

    master_name, master_size = INSTANCE_SIZES[master_key]
    master_path = args.out_dir / master_name

    extraction_stats = extract_master_file(
        master_path=master_path,
        target_count=master_size,
        local_file=args.local_file,
        url=args.url,
        category="Electronics",
    )

    subinstances = [(k, INSTANCE_SIZES[k][0], INSTANCE_SIZES[k][1]) for k in sub_keys]
    build_nested_subinstances(
        master_path=master_path,
        master_size=master_size,
        out_dir=args.out_dir,
        subinstances=subinstances,
        seed=args.seed,
    )

    all_keys = sub_keys + [master_key]
    generated_files = [args.out_dir / INSTANCE_SIZES[k][0] for k in all_keys]
    write_checksums_and_report(
        out_dir=args.out_dir,
        generated_files=generated_files,
        extraction_stats=extraction_stats,
        seed=args.seed,
        source_desc=str(args.local_file) if args.local_file else args.url,
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nOperación cancelada por el usuario.", file=sys.stderr)
        sys.exit(1)