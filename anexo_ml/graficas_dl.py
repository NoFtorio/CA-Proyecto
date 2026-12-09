"""
Generacion de graficas del anexo comparativo (Enfoque Lexico vs. BERT preentrenado)
con el mismo estilo academico formal que src/graficas.py (DPI=240).

Uso:
    python -m anexo_ml.graficas_dl --instancia I1
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CLASES = ("negativa", "neutral", "positiva")
DPI = 240

PALETA = {
    "texto": "#0F172A",
    "subtitulo": "#475569",
    "grid": "#E2E8F0",
    "lexico_base": "#1E3A8A",          # Azul marino
    "lexico_neg_dom": "#0369A1",       # Azul acero
    "lexico_neg_dom_banda": "#0F766E", # Teal / petroleo
    "dl_bert_gpu": "#D97706",          # Ambar / terracota
    "dl_bert_cpu": "#B91C1C",          # Carmesi sobrio
}

MARCADORES = {
    "lexico_base": "o",
    "lexico_neg_dom": "s",
    "lexico_neg_dom_banda": "D",
    "dl_bert_gpu": "P",
    "dl_bert_cpu": "^",
}


def configurar_estilo() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.facecolor": "#FFFFFF",
        "figure.facecolor": "#FFFFFF",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.labelcolor": PALETA["texto"],
        "axes.titlecolor": PALETA["texto"],
        "xtick.color": PALETA["subtitulo"],
        "ytick.color": PALETA["subtitulo"],
        "text.color": PALETA["texto"],
        "grid.color": PALETA["grid"],
        "savefig.facecolor": "#FFFFFF",
        "savefig.dpi": DPI,
    })


def estilar_eje(ax, grid_axis: str = "both") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.tick_params(axis="both", which="major", labelsize=8.8, length=3.5, width=0.8)
    ax.grid(True, which="major", axis=grid_axis, linestyle="--", color=PALETA["grid"], linewidth=0.75)
    ax.grid(True, which="minor", axis="x", linestyle=":", color="#F1F5F9", linewidth=0.6)
    ax.set_axisbelow(True)


def cargar_resumen_instancia(ruta_csv: Path, instancia: str) -> dict[str, dict]:
    datos = {}
    with open(ruta_csv, "r", encoding="utf-8") as f:
        for fila in csv.DictReader(f):
            if fila["instancia"] != instancia:
                continue
            datos[fila["modelo"]] = {
                "dispositivo": fila["dispositivo"],
                "n_eval": int(fila["n_eval"]),
                "throughput": float(fila["throughput_res_s"]),
                "proy_1m": float(fila["proyeccion_1M_min"]),
                "accuracy": float(fila["accuracy"]),
                "f1_macro": float(fila["f1_macro"]),
                "f1_neg": float(fila["f1_neg"]),
                "f1_neu": float(fila["f1_neu"]),
                "f1_pos": float(fila["f1_pos"]),
            }
    return datos


def graficar_pareto(datos: dict[str, dict], instancia: str, ruta_out: Path) -> None:
    """09. Frontera de Pareto: Throughput (log) vs F1 Macro y F1 Neutral."""
    orden = [
        "dl_bert_cpu",
        "dl_bert_gpu",
        "lexico_base",
        "lexico_neg_dom",
        "lexico_neg_dom_banda",
    ]
    presentes = [m for m in orden if m in datos]
    calidad_bert_full = datos.get("dl_bert_gpu")

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.6), dpi=DPI, sharex=True)
    panel_specs = [
        ("f1_macro", "F1 Macro (promedio 3 clases)", (0.36, 0.77)),
        ("f1_neu", "F1 Clase Neutral (3 estrellas)", (-0.02, 0.48)),
    ]

    offsets_por_metrica = {
        "f1_macro": {
            "dl_bert_cpu": (10, -34),
            "dl_bert_gpu": (10, -34),
            "lexico_base": (-118, -32),
            "lexico_neg_dom": (-138, -2),
            "lexico_neg_dom_banda": (-130, 24),
        },
        "f1_neu": {
            "dl_bert_cpu": (10, -34),
            "dl_bert_gpu": (10, -34),
            "lexico_base": (-120, -32),
            "lexico_neg_dom": (-142, 4),
            "lexico_neg_dom_banda": (-130, 28),
        },
    }

    for ax, (metrica, titulo_y, ylims) in zip(axes, panel_specs):
        xs_plot = []
        offsets = offsets_por_metrica[metrica]
        for mod in presentes:
            d = datos[mod]
            x = d["throughput"]
            y = calidad_bert_full[metrica] if (mod == "dl_bert_cpu" and calidad_bert_full) else d[metrica]
            xs_plot.append(x)

            ax.scatter(
                x, y,
                s=135,
                color=PALETA[mod],
                marker=MARCADORES[mod],
                edgecolors="#0F172A",
                linewidths=0.85,
                zorder=4,
            )

            dx, dy = offsets.get(mod, (8, 8))
            if mod == "lexico_base":
                texto = f"Léxico base\n{y:.3f} | {x:,.0f} res/s"
            elif mod == "lexico_neg_dom":
                texto = f"Léxico + Neg/Dom\n{y:.3f} | {x:,.0f} res/s"
            elif mod == "lexico_neg_dom_banda":
                texto = f"Léxico + Banda\n{y:.3f} | {x:,.0f} res/s"
            elif mod == "dl_bert_gpu":
                texto = f"BERT GPU\n{y:.3f} | {x:,.0f} res/s"
            else:
                texto = f"BERT CPU*\n{y:.3f} | {x:,.1f} res/s"

            ax.annotate(
                texto,
                xy=(x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=8.1,
                color=PALETA["texto"],
                bbox=dict(boxstyle="round,pad=0.28", fc="#FFFFFF", ec="#CBD5E1", lw=0.8, alpha=0.96),
                arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.75),
                zorder=5,
            )

        if "dl_bert_cpu" in datos and "dl_bert_gpu" in datos:
            y_b = datos["dl_bert_gpu"][metrica]
            x_c, x_g = datos["dl_bert_cpu"]["throughput"], datos["dl_bert_gpu"]["throughput"]
            ax.plot([x_c, x_g], [y_b, y_b], linestyle="--", color="#94A3B8", lw=1.2, zorder=2)
            ax.text(
                np.sqrt(x_c * x_g), y_b + (ylims[1] - ylims[0]) * 0.025,
                f"GPU {x_g / x_c:.0f}× más rápido",
                ha="center", va="bottom", fontsize=7.8, color=PALETA["subtitulo"], style="italic",
            )

        estilar_eje(ax, grid_axis="both")
        ax.set_xscale("log")
        if xs_plot:
            ax.set_xlim(min(xs_plot) * 0.42, max(xs_plot) * 2.8)
        ax.set_ylim(*ylims)
        ax.set_xlabel("Rendimiento de inferencia (reseñas/s, escala logarítmica)", fontsize=9.5)
        ax.set_ylabel(titulo_y, fontsize=9.5)
        ax.set_title(titulo_y, fontsize=11, fontweight="bold", pad=8)

    fig.suptitle(
        f"Compromiso Calidad vs. Rendimiento en {instancia} — Enfoque Léxico vs. BERT preentrenado",
        fontsize=13.2, fontweight="bold", color=PALETA["texto"], y=0.975,
    )
    fig.text(
        0.5, 0.918,
        "Evaluación sobre el 100% de I1 (50,000 reseñas); *BERT CPU medido en muestra estratificada (N=1,000) para igualdad de hardware",
        ha="center", va="top", fontsize=9.2, color=PALETA["subtitulo"],
    )
    fig.tight_layout(rect=(0, 0.01, 1, 0.87))
    fig.savefig(ruta_out, dpi=DPI)
    plt.close(fig)


def graficar_matrices_lado_a_lado(metricas_json: dict, instancia: str, ruta_out: Path) -> None:
    """10. Matrices de confusion normalizadas por fila (%) lado a lado."""
    clave_lex = f"{instancia}__lexico_base"
    clave_bert = f"{instancia}__dl_bert_gpu"
    modelos_info = [
        ("Léxico base (oficial)", metricas_json[clave_lex]),
        ("BERT preentrenado (nlptown)", metricas_json[clave_bert]),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.3), dpi=DPI)
    im = None

    for ax, (titulo, bloque) in zip(axes, modelos_info):
        mat_dict = bloque["matriz_confusion"]
        met = bloque["metricas"]
        pc = met["por_clase"]

        mat = np.array([[mat_dict[r][p] for p in CLASES] for r in CLASES], dtype=float)
        tot_fila = mat.sum(axis=1, keepdims=True)
        pct = np.divide(mat, tot_fila, out=np.zeros_like(mat), where=tot_fila > 0) * 100.0

        im = ax.imshow(pct, cmap="YlGnBu", vmin=0.0, vmax=100.0, aspect="auto")

        for i in range(3):
            for j in range(3):
                vp = pct[i, j]
                va = int(mat[i, j])
                c_txt = "#FFFFFF" if vp >= 52.0 else PALETA["texto"]
                ax.text(
                    j, i, f"{vp:.1f}%\n({va:,})",
                    ha="center", va="center", color=c_txt,
                    fontsize=9.3, fontweight="bold" if i == j else "normal",
                )

        ax.set_xticks(np.arange(3))
        ax.set_yticks(np.arange(3))
        ax.set_xticklabels([c.capitalize() for c in CLASES], fontsize=9.5)
        ax.set_yticklabels([c.capitalize() for c in CLASES], fontsize=9.5)
        ax.set_xticks(np.arange(-0.5, 3, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 3, 1), minor=True)
        ax.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=2.2)
        ax.tick_params(which="minor", bottom=False, left=False)
        for sp in ax.spines.values():
            sp.set_visible(False)

        ax.set_xlabel("Predicción del modelo", fontsize=9.5)
        ax.set_ylabel("Referencia real (estrellas)", fontsize=9.5)
        ax.set_title(
            f"{titulo}\nAcc={met['accuracy']*100:.2f}% | F1 Macro={met['f1_macro']:.4f} | F1 Neu={pc['neutral']['f1']:.3f}",
            fontsize=10.2, fontweight="bold", pad=10,
        )

    fig.subplots_adjust(left=0.075, right=0.885, top=0.77, bottom=0.13, wspace=0.26)
    cbar_ax = fig.add_axes([0.905, 0.13, 0.018, 0.64])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Porcentaje por clase real (%)", fontsize=9.0)
    cbar.outline.set_visible(False)

    n_eval = modelos_info[0][1]["n_eval"]
    fig.suptitle(
        f"Matrices de confusión normalizadas por fila en {instancia} (N = {n_eval:,} reseñas)",
        fontsize=13.0, fontweight="bold", color=PALETA["texto"], y=0.965,
    )
    fig.text(
        0.5, 0.908,
        "Incluso un Transformer de 167M parámetros entrenado en reseñas solo acierta el 43.7% de la clase neutral (3 estrellas)",
        ha="center", va="top", fontsize=9.2, color=PALETA["subtitulo"],
    )
    fig.savefig(ruta_out, dpi=DPI)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Genera las 2 graficas del anexo comparativo con estilo formal.")
    parser.add_argument("--instancia", default="I1", choices=["I1", "I2"])
    parser.add_argument("--entrada", default="anexo_ml/salidas")
    parser.add_argument("--salida-figuras", default="informe/figuras")
    args = parser.parse_args()

    configurar_estilo()
    carpeta_in = Path(args.entrada)
    carpeta_out = Path(args.salida_figuras)
    carpeta_out.mkdir(parents=True, exist_ok=True)

    datos = cargar_resumen_instancia(carpeta_in / "benchmark_dl_resumen.csv", args.instancia)
    metricas = json.loads((carpeta_in / "metricas_dl.json").read_text(encoding="utf-8"))

    fig_a = carpeta_out / f"09_anexo_pareto_calidad_vs_throughput_{args.instancia}.png"
    fig_b = carpeta_out / f"10_anexo_matrices_comparativas_{args.instancia}.png"

    graficar_pareto(datos, args.instancia, fig_a)
    graficar_matrices_lado_a_lado(metricas, args.instancia, fig_b)

    print(f"[OK] Figuras del anexo generadas en {carpeta_out}/ (DPI={DPI}):")
    print(f"  - {fig_a.name}")
    print(f"  - {fig_b.name}")


if __name__ == "__main__":
    main()