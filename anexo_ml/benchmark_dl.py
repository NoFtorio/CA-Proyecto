import argparse
import csv
import gc
import json
import random
import statistics
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.analisis import CLASES, etiqueta_por_estrellas, limpiar_texto
from src.recursos import cargar_recursos
from src.validar import calcular_metricas_clasificador

INSTANCIAS = {
    "I1": Path("data/instances/I1_electronics_50k.jsonl"),
    "I2": Path("data/instances/I2_electronics_250k.jsonl"),
}

LABEL2ID = {"negativa": 0, "neutral": 1, "positiva": 2}
ID2LABEL = {0: "negativa", 1: "neutral", 2: "positiva"}

NEGADORES = {"not", "no", "never"}
EXTRA_NEG = {
    "returned": -18,
    "refund": -20,
    "junk": -24,
    "return": -10,
    "unusable": -22,
    "garbage": -24,
}


def fijar_semilla(semilla: int = 42) -> None:
    random.seed(semilla)
    torch.manual_seed(semilla)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(semilla)


class TextosDataset(Dataset):
    def __init__(self, textos: list[str]):
        self.textos = textos

    def __len__(self) -> int:
        return len(self.textos)

    def __getitem__(self, idx: int) -> str:
        return self.textos[idx]


def cargar_instancia_completa(ruta: Path):
    """Carga 100% de las resenas de la instancia: texto, rating original y etiqueta real."""
    t0 = time.perf_counter()
    textos: list[str] = []
    ratings: list[float] = []
    etiquetas: list[int] = []
    with open(ruta, "r", encoding="utf-8") as f:
        for linea in f:
            reg = json.loads(linea)
            txt = reg.get("text", "") or ""
            rat = float(reg.get("rating", 3))
            textos.append(txt)
            ratings.append(rat)
            etiquetas.append(LABEL2ID[etiqueta_por_estrellas(rat)])
    return textos, ratings, etiquetas, time.perf_counter() - t0


def muestra_estratificada_indices(etiquetas: list[int], n_muestra: int, semilla: int = 42) -> list[int]:
    """Selecciona n_muestra indices preservando la proporcion de clases sin depender de sklearn."""
    total = len(etiquetas)
    if n_muestra >= total:
        return list(range(total))

    rng = random.Random(semilla)
    por_clase: dict[int, list[int]] = {0: [], 1: [], 2: []}
    for i, y in enumerate(etiquetas):
        por_clase[y].append(i)

    seleccion: list[int] = []
    asignados = 0
    for c in (0, 1, 2):
        idxs = por_clase[c]
        rng.shuffle(idxs)
        if c < 2:
            k = min(round(n_muestra * len(idxs) / total), len(idxs))
            asignados += k
        else:
            k = min(n_muestra - asignados, len(idxs))
        seleccion.extend(idxs[:k])

    rng.shuffle(seleccion)
    return seleccion


def evaluar_predicciones(y_true_ids: list[int], y_pred_ids: list[int]) -> tuple[dict, dict]:
    """Construye la matriz de confusion 3x3 y calcula metricas con el modulo oficial."""
    matriz = {r: {p: 0 for p in CLASES} for r in CLASES}
    for yr, yp in zip(y_true_ids, y_pred_ids):
        matriz[ID2LABEL[yr]][ID2LABEL[yp]] += 1
    metricas = calcular_metricas_clasificador(matriz)
    return matriz, metricas


def predecir_lexico_base(textos: list[str], stopwords: set[str], lexicon: dict[str, int]) -> list[int]:
    preds = []
    for txt in textos:
        toks = limpiar_texto(txt, stopwords)
        puntaje = sum(lexicon.get(t, 0) for t in toks)
        preds.append(0 if puntaje < 0 else (2 if puntaje > 0 else 1))
    return preds


def predecir_lexico_mejorado(
    textos: list[str],
    stopwords: set[str],
    lex_ext: dict[str, int],
    u_neg: int = 0,
    u_pos: int = 0,
) -> list[int]:
    preds = []
    for txt in textos:
        toks = limpiar_texto(txt, stopwords)
        s = 0
        neg = 0
        for t in toks:
            if t in NEGADORES:
                neg = 2
                continue
            if neg > 0 and t in ("work", "works", "working"):
                s -= 20
                neg = 0
                continue
            w = lex_ext.get(t, 0)
            if w != 0:
                if neg > 0 and w > 0:
                    s -= w
                    neg = 0
                else:
                    s += w
                    if neg > 0:
                        neg -= 1
            elif neg > 0:
                neg -= 1
        preds.append(0 if s < u_neg else (2 if s > u_pos else 1))
    return preds


def sincronizar(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def liberar_memoria() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def inferir_bert_5_estrellas(
    modelo,
    tokenizer,
    textos: list[str],
    device: torch.device,
    batch_size: int = 64,
    max_length: int = 128,
) -> list[int]:
    """Ejecuta inferencia por lotes y mapea 1-5 estrellas -> 0(neg), 1(neu), 2(pos)."""
    modelo.eval()
    loader = DataLoader(TextosDataset(textos), batch_size=batch_size, shuffle=False, num_workers=0)
    preds: list[int] = []
    usar_amp = device.type == "cuda"

    with torch.inference_mode():
        for lote_textos in loader:
            enc = tokenizer(
                list(lote_textos),
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=usar_amp):
                logits = modelo(**enc).logits
            clases = logits.argmax(dim=-1).tolist()
            for c in clases:
                preds.append(0 if c <= 1 else (1 if c == 2 else 2))
    return preds


def extraer_analisis_errores(
    instancia: str,
    textos: list[str],
    ratings: list[float],
    y_true: list[int],
    preds_lex: list[int],
    preds_bert: list[int],
    max_ejemplos: int = 5,
) -> dict:
    """Calcula concordancia entre Lexico base y BERT, y extrae ejemplos reales de errores compartidos."""
    n = len(y_true)
    coinciden_pred = 0
    ambos_aciertan = 0
    ambos_fallan = 0
    solo_bert_acierta = 0
    solo_lex_acierta = 0

    ejemplos_neu_ambos_fallan: list[dict] = []
    ejemplos_neg_ambos_fallan: list[dict] = []
    ejemplos_bert_rescata: list[dict] = []

    for i in range(n):
        yt, yl, yb = y_true[i], preds_lex[i], preds_bert[i]
        if yl == yb:
            coinciden_pred += 1
        ac_l = yl == yt
        ac_b = yb == yt
        if ac_l and ac_b:
            ambos_aciertan += 1
        elif (not ac_l) and (not ac_b):
            ambos_fallan += 1
        elif ac_b and (not ac_l):
            solo_bert_acierta += 1
        else:
            solo_lex_acierta += 1

        txt = " ".join(textos[i].split())
        if not (60 <= len(txt) <= 280):
            continue

        item = {
            "indice": i,
            "rating": ratings[i],
            "real": ID2LABEL[yt],
            "pred_lexico_base": ID2LABEL[yl],
            "pred_bert": ID2LABEL[yb],
            "texto": txt,
        }
        if yt == 1 and (not ac_l) and (not ac_b) and len(ejemplos_neu_ambos_fallan) < max_ejemplos:
            ejemplos_neu_ambos_fallan.append(item)
        elif yt == 0 and (not ac_l) and (not ac_b) and len(ejemplos_neg_ambos_fallan) < max_ejemplos:
            ejemplos_neg_ambos_fallan.append(item)
        elif yt == 0 and ac_b and (not ac_l) and len(ejemplos_bert_rescata) < max_ejemplos:
            ejemplos_bert_rescata.append(item)

    return {
        "instancia": instancia,
        "total_resenas": n,
        "concordancia_predicciones_pct": round(coinciden_pred / n * 100, 2),
        "ambos_aciertan": ambos_aciertan,
        "ambos_aciertan_pct": round(ambos_aciertan / n * 100, 2),
        "ambos_fallan": ambos_fallan,
        "ambos_fallan_pct": round(ambos_fallan / n * 100, 2),
        "solo_bert_acierta": solo_bert_acierta,
        "solo_bert_acierta_pct": round(solo_bert_acierta / n * 100, 2),
        "solo_lexico_acierta": solo_lex_acierta,
        "solo_lexico_acierta_pct": round(solo_lex_acierta / n * 100, 2),
        "ejemplos_neutral_ambos_fallan": ejemplos_neu_ambos_fallan,
        "ejemplos_negativa_ambos_fallan": ejemplos_neg_ambos_fallan,
        "ejemplos_negativa_bert_rescata": ejemplos_bert_rescata,
    }


def generar_resumen(filas_crudas: list[dict], metricas_guardadas: dict, ruta_resumen: Path) -> None:
    grupos: dict[tuple[str, str], list[dict]] = {}
    for f in filas_crudas:
        grupos.setdefault((f["instancia"], f["modelo"]), []).append(f)

    columnas = [
        "instancia", "modelo", "dispositivo", "n_eval", "repeticiones",
        "carga_s", "infer_media_s", "infer_std_s",
        "throughput_res_s", "proyeccion_1M_min",
        "accuracy", "f1_macro",
        "prec_neg", "rec_neg", "f1_neg",
        "prec_neu", "rec_neu", "f1_neu",
        "prec_pos", "rec_pos", "f1_pos",
    ]
    with open(ruta_resumen, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columnas)
        writer.writeheader()
        for (inst, mod), lista in grupos.items():
            tiempos = [x["inferencia_s"] for x in lista]
            media = statistics.mean(tiempos)
            std = statistics.stdev(tiempos) if len(tiempos) > 1 else 0.0
            n_eval = lista[0]["n_eval"]
            thr = n_eval / media if media > 0 else 0.0
            proy_min = (1_000_000 / thr) / 60.0 if thr > 0 else 0.0

            met = metricas_guardadas.get(f"{inst}__{mod}", {}).get("metricas", {})
            pc = met.get("por_clase", {})
            writer.writerow({
                "instancia": inst,
                "modelo": mod,
                "dispositivo": lista[0]["dispositivo"],
                "n_eval": n_eval,
                "repeticiones": len(tiempos),
                "carga_s": round(lista[0]["carga_s"], 4),
                "infer_media_s": round(media, 4),
                "infer_std_s": round(std, 4),
                "throughput_res_s": round(thr, 1),
                "proyeccion_1M_min": round(proy_min, 2),
                "accuracy": round(met.get("accuracy", 0.0), 4),
                "f1_macro": round(met.get("f1_macro", 0.0), 4),
                "prec_neg": round(pc.get("negativa", {}).get("precision", 0.0), 4),
                "rec_neg": round(pc.get("negativa", {}).get("recall", 0.0), 4),
                "f1_neg": round(pc.get("negativa", {}).get("f1", 0.0), 4),
                "prec_neu": round(pc.get("neutral", {}).get("precision", 0.0), 4),
                "rec_neu": round(pc.get("neutral", {}).get("recall", 0.0), 4),
                "f1_neu": round(pc.get("neutral", {}).get("f1", 0.0), 4),
                "prec_pos": round(pc.get("positiva", {}).get("precision", 0.0), 4),
                "rec_pos": round(pc.get("positiva", {}).get("recall", 0.0), 4),
                "f1_pos": round(pc.get("positiva", {}).get("f1", 0.0), 4),
            })


def ejecutar_benchmark_dl(args) -> None:
    fijar_semilla(args.semilla)
    tiene_cuda = torch.cuda.is_available() and not args.forzar_cpu
    device_gpu = torch.device("cuda" if tiene_cuda else "cpu")
    nombre_gpu = torch.cuda.get_device_name(0) if tiene_cuda else "CPU"
    print(f"[INFO] Dispositivo principal DL: {device_gpu.type.upper()} ({nombre_gpu})")

    carpeta_salida = Path(args.salida)
    carpeta_salida.mkdir(parents=True, exist_ok=True)

    ruta_crudo = carpeta_salida / "benchmark_dl_crudo.csv"
    ruta_resumen = carpeta_salida / "benchmark_dl_resumen.csv"
    ruta_metricas = carpeta_salida / "metricas_dl.json"
    ruta_errores = carpeta_salida / "errores_compartidos.json"

    if args.limpiar:
        for p in (ruta_crudo, ruta_resumen, ruta_metricas, ruta_errores):
            if p.exists():
                p.unlink()
        print("[INFO] Salidas previas limpiadas (--limpiar).")

    columnas_crudo = [
        "instancia", "modelo", "dispositivo", "n_eval", "repeticion",
        "carga_s", "inferencia_s", "throughput_res_s",
    ]
    filas_crudas: list[dict] = []
    completadas: set[tuple[str, str, int]] = set()
    metricas_guardadas: dict = {}
    errores_guardados: dict = {}

    if ruta_metricas.exists():
        metricas_guardadas = json.loads(ruta_metricas.read_text(encoding="utf-8"))
    if ruta_errores.exists():
        errores_guardados = json.loads(ruta_errores.read_text(encoding="utf-8"))

    existe_previo = ruta_crudo.exists() and ruta_crudo.stat().st_size > 0
    if existe_previo:
        with open(ruta_crudo, "r", newline="", encoding="utf-8") as f_prev:
            for fila in csv.DictReader(f_prev):
                fila_limpia = {
                    "instancia": fila["instancia"],
                    "modelo": fila["modelo"],
                    "dispositivo": fila["dispositivo"],
                    "n_eval": int(fila["n_eval"]),
                    "repeticion": int(fila["repeticion"]),
                    "carga_s": float(fila["carga_s"]),
                    "inferencia_s": float(fila["inferencia_s"]),
                    "throughput_res_s": float(fila["throughput_res_s"]),
                }
                filas_crudas.append(fila_limpia)
                completadas.add((fila_limpia["instancia"], fila_limpia["modelo"], fila_limpia["repeticion"]))
        print(f"[REANUDAR] Se cargaron {len(completadas)} repeticiones previas desde {ruta_crudo}")

    t_rec0 = time.perf_counter()
    recursos = cargar_recursos("recursos")
    carga_lex_s = time.perf_counter() - t_rec0
    sw = recursos["stopwords"]
    lex = recursos["lexicon"]
    lex_ext = {**lex, **{k: v for k, v in EXTRA_NEG.items() if k not in lex}}

    modo = "a" if existe_previo else "w"
    with open(ruta_crudo, modo, newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=columnas_crudo)
        if not existe_previo:
            writer.writeheader()

        def guardar_metricas_modelo(inst: str, mod: str, y_true: list[int], y_pred: list[int]) -> None:
            matriz, met = evaluar_predicciones(y_true, y_pred)
            metricas_guardadas[f"{inst}__{mod}"] = {
                "instancia": inst,
                "modelo": mod,
                "n_eval": len(y_true),
                "matriz_confusion": matriz,
                "metricas": met,
            }
            ruta_metricas.write_text(json.dumps(metricas_guardadas, indent=2, ensure_ascii=False), encoding="utf-8")
            pc = met["por_clase"]
            print(
                f"    -> [{inst}] {mod:<22} (N={len(y_true):,}) | Acc={met['accuracy']*100:5.2f}% | "
                f"F1_Mac={met['f1_macro']:.4f} | Neg={pc['negativa']['f1']:.3f} "
                f"Neu={pc['neutral']['f1']:.3f} Pos={pc['positiva']['f1']:.3f}",
                flush=True,
            )

        def registrar_rep(
            inst: str, mod: str, disp: str, n_eval: int, rep: int, carga_s: float, infer_s: float
        ) -> None:
            thr = n_eval / infer_s if infer_s > 0 else 0.0
            fila = {
                "instancia": inst,
                "modelo": mod,
                "dispositivo": disp,
                "n_eval": n_eval,
                "repeticion": rep,
                "carga_s": round(carga_s, 4),
                "inferencia_s": round(infer_s, 4),
                "throughput_res_s": round(thr, 1),
            }
            filas_crudas.append(fila)
            completadas.add((inst, mod, rep))
            writer.writerow(fila)
            f_csv.flush()
            print(
                f"  [{inst}] {mod:<22} rep {rep} ({disp}, N={n_eval:,}) -> "
                f"infer={infer_s:6.2f}s | {thr:8.1f} res/s",
                flush=True,
            )

        for inst in args.instancias:
            ruta = INSTANCIAS[inst]
            print(f"\n================ Instancia {inst} COMPLETA ({ruta}) ================")
            textos, ratings, y_true, t_lec = cargar_instancia_completa(ruta)
            n_total = len(textos)
            print(f"  Cargadas {n_total:,} resenas (100% de {inst}) en {t_lec:.2f}s")

            # --- 1, 2, 3: Modelos lexicos sobre el 100% de la instancia ---
            preds_lex_base = None
            modelos_lex = [
                ("lexico_base", lambda: predecir_lexico_base(textos, sw, lex)),
                ("lexico_neg_dom", lambda: predecir_lexico_mejorado(textos, sw, lex_ext, 0, 0)),
                ("lexico_neg_dom_banda", lambda: predecir_lexico_mejorado(textos, sw, lex_ext, -8, 4)),
            ]
            for nombre_mod, fn_pred in modelos_lex:
                faltan = [r for r in range(1, args.repeticiones + 1) if (inst, nombre_mod, r) not in completadas]
                preds = None
                if faltan:
                    for rep in faltan:
                        t0 = time.perf_counter()
                        preds = fn_pred()
                        dt = time.perf_counter() - t0
                        registrar_rep(inst, nombre_mod, "CPU", n_total, rep, carga_lex_s, dt)
                    guardar_metricas_modelo(inst, nombre_mod, y_true, preds)
                elif nombre_mod == "lexico_base" and inst not in errores_guardados:
                    preds = fn_pred()

                if nombre_mod == "lexico_base":
                    preds_lex_base = preds

            # --- 4: BERT preentrenado en GPU sobre el 100% de la instancia ---
            nombre_gpu_mod = "dl_bert_gpu"
            faltan_gpu = [r for r in range(1, args.repeticiones + 1) if (inst, nombre_gpu_mod, r) not in completadas]
            preds_bert_gpu = None

            if faltan_gpu or (inst not in errores_guardados):
                print(f"\n  Cargando modelo preentrenado en {device_gpu.type.upper()}: {args.modelo_preentrenado}")
                sincronizar(device_gpu)
                t0 = time.perf_counter()
                tok_pre = AutoTokenizer.from_pretrained(args.modelo_preentrenado)
                mod_pre = AutoModelForSequenceClassification.from_pretrained(args.modelo_preentrenado).to(device_gpu)
                sincronizar(device_gpu)
                carga_gpu_s = time.perf_counter() - t0

                # Warmup breve
                _ = inferir_bert_5_estrellas(
                    mod_pre, tok_pre, textos[:min(64, n_total)], device_gpu,
                    batch_size=args.batch_gpu, max_length=args.max_length,
                )
                sincronizar(device_gpu)

                if faltan_gpu:
                    for rep in faltan_gpu:
                        sincronizar(device_gpu)
                        t0 = time.perf_counter()
                        preds_bert_gpu = inferir_bert_5_estrellas(
                            mod_pre, tok_pre, textos, device_gpu,
                            batch_size=args.batch_gpu, max_length=args.max_length,
                        )
                        sincronizar(device_gpu)
                        dt = time.perf_counter() - t0
                        registrar_rep(inst, nombre_gpu_mod, device_gpu.type.upper(), n_total, rep, carga_gpu_s, dt)
                    guardar_metricas_modelo(inst, nombre_gpu_mod, y_true, preds_bert_gpu)
                else:
                    preds_bert_gpu = inferir_bert_5_estrellas(
                        mod_pre, tok_pre, textos, device_gpu,
                        batch_size=args.batch_gpu, max_length=args.max_length,
                    )

                if preds_lex_base is not None and preds_bert_gpu is not None and inst not in errores_guardados:
                    analisis_err = extraer_analisis_errores(
                        inst, textos, ratings, y_true, preds_lex_base, preds_bert_gpu, max_ejemplos=5
                    )
                    errores_guardados[inst] = analisis_err
                    ruta_errores.write_text(
                        json.dumps(errores_guardados, indent=2, ensure_ascii=False), encoding="utf-8"
                    )
                    print(
                        f"    -> Concordancia Lexico vs BERT ({inst}): "
                        f"{analisis_err['concordancia_predicciones_pct']}% | "
                        f"Ambos fallan: {analisis_err['ambos_fallan_pct']}% | "
                        f"Solo BERT acierta: {analisis_err['solo_bert_acierta_pct']}%"
                    )

                del mod_pre, tok_pre
                liberar_memoria()

            # --- 5: BERT preentrenado en CPU (muestra estratificada, igualdad de hardware) ---
            nombre_cpu_mod = "dl_bert_cpu"
            faltan_cpu = [r for r in range(1, args.reps_cpu + 1) if (inst, nombre_cpu_mod, r) not in completadas]
            if args.n_cpu > 0 and faltan_cpu:
                idxs_cpu = muestra_estratificada_indices(y_true, args.n_cpu, semilla=args.semilla)
                textos_cpu = [textos[i] for i in idxs_cpu]
                y_true_cpu = [y_true[i] for i in idxs_cpu]
                n_cpu_real = len(textos_cpu)

                print(f"\n  Cargando modelo preentrenado en CPU ({n_cpu_real:,} resenas estratificadas)...")
                device_cpu = torch.device("cpu")
                t0 = time.perf_counter()
                tok_cpu = AutoTokenizer.from_pretrained(args.modelo_preentrenado)
                mod_cpu = AutoModelForSequenceClassification.from_pretrained(args.modelo_preentrenado).to(device_cpu)
                carga_cpu_s = time.perf_counter() - t0

                # Warmup breve en CPU
                _ = inferir_bert_5_estrellas(
                    mod_cpu, tok_cpu, textos_cpu[:min(16, n_cpu_real)], device_cpu,
                    batch_size=args.batch_cpu, max_length=args.max_length,
                )

                preds_cpu = None
                for rep in faltan_cpu:
                    t0 = time.perf_counter()
                    preds_cpu = inferir_bert_5_estrellas(
                        mod_cpu, tok_cpu, textos_cpu, device_cpu,
                        batch_size=args.batch_cpu, max_length=args.max_length,
                    )
                    dt = time.perf_counter() - t0
                    registrar_rep(inst, nombre_cpu_mod, "CPU", n_cpu_real, rep, carga_cpu_s, dt)

                if preds_cpu is not None:
                    guardar_metricas_modelo(inst, nombre_cpu_mod, y_true_cpu, preds_cpu)

                del mod_cpu, tok_cpu
                liberar_memoria()

            del textos, ratings, y_true, preds_lex_base, preds_bert_gpu
            liberar_memoria()

    generar_resumen(filas_crudas, metricas_guardadas, ruta_resumen)
    print("\n[OK] Benchmark comparativo DL (solo preentrenado) completado.")
    print(f"     Crudo    : {ruta_crudo}")
    print(f"     Resumen  : {ruta_resumen}")
    print(f"     Metricas : {ruta_metricas}")
    print(f"     Errores  : {ruta_errores}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Anexo comparativo justo: Lexico vs BERT preentrenado (100% I1 + referencia CPU)."
    )
    parser.add_argument("--instancias", nargs="+", default=["I1"], choices=["I1", "I2"])
    parser.add_argument("--repeticiones", type=int, default=3)
    parser.add_argument("--n-cpu", type=int, default=1000, help="Muestra estratificada para BERT en CPU (0 para omitir)")
    parser.add_argument("--reps-cpu", type=int, default=3)
    parser.add_argument("--semilla", type=int, default=42)
    parser.add_argument("--modelo-preentrenado", default="nlptown/bert-base-multilingual-uncased-sentiment")
    parser.add_argument("--batch-gpu", type=int, default=64)
    parser.add_argument("--batch-cpu", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--forzar-cpu", action="store_true")
    parser.add_argument("--limpiar", action="store_true", help="Borra resultados previos antes de iniciar")
    parser.add_argument("--salida", default="anexo_ml/salidas")
    args = parser.parse_args()

    ejecutar_benchmark_dl(args)