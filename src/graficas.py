"""
Generacion de graficas de alta resolucion.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

PALETA = {
    "texto": "#0F172A",
    "subtitulo": "#475569",
    "ejes": "#64748B",
    "grid": "#E2E8F0",
    "secuencial": "#334155",
    "mp": "#1E3A8A",          
    "mpi": "#0F766E",         
    "ideal": "#94A3B8",
    # Fases
    "fase_io": "#64748B",     
    "fase_comp": "#0D9488",   
    "fase_merge": "#D97706",  
    # Sentimientos
    "positiva": "#15803D",   
    "neutral": "#64748B",     
    "negativa": "#B91C1C",    
    # N-gramas
    "uni": "#1E40AF",
    "bi": "#0F766E",
    "tri": "#B45309",
    # Aspectos (tendencias)
    "aspectos": ["#1E3A8A", "#0F766E", "#D97706", "#B91C1C", "#6D28D9", "#0369A1", "#475569"],
}

ETIQUETAS_INST = {
    "I1": "I1 (50k reseñas)",
    "I2": "I2 (250k reseñas)",
    "I3": "I3 (1M reseñas)",
}

CLASES = ("negativa", "neutral", "positiva")
DPI = 240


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
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#E2E8F0",
        "legend.framealpha": 0.95,
        "savefig.facecolor": "#FFFFFF",
        "savefig.dpi": DPI,
    })


def estilar_eje(ax, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.tick_params(axis="both", which="major", labelsize=8.8, length=3.5, width=0.8)
    ax.grid(True, axis=grid_axis, linestyle="--", color=PALETA["grid"], linewidth=0.75, alpha=0.9)
    ax.set_axisbelow(True)


def titulo_editorial(fig, titulo: str, subtitulo: str, y_title: float = 0.975, y_sub: float = 0.922) -> None:
    fig.suptitle(titulo, fontsize=13.5, fontweight="bold", color=PALETA["texto"], y=y_title)
    fig.text(0.5, y_sub, subtitulo, ha="center", va="top", fontsize=9.6, color=PALETA["subtitulo"])


def cargar_benchmark_resumen(ruta_csv: Path) -> list[dict]:
    filas = []
    with open(ruta_csv, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            filas.append({
                "instancia": r["instancia"],
                "estrategia": r["estrategia"],
                "trabajadores": int(r["trabajadores"]),
                "repeticiones": int(r["repeticiones"]),
                "total_media_s": float(r["total_media_s"]),
                "total_std_s": float(r["total_std_s"]),
                "lectura_media_s": float(r["lectura_media_s"]),
                "computo_media_s": float(r["computo_media_s"]),
                "comm_merge_media_s": float(r["comm_merge_media_s"]),
                "speedup": float(r["speedup"]),
                "eficiencia": float(r["eficiencia"]),
            })
    return filas


def filtrar_serie(filas: list[dict], instancia: str, estrategia: str) -> list[dict]:
    sub = [f for f in filas if f["instancia"] == instancia and f["estrategia"] == estrategia]
    sub.sort(key=lambda x: x["trabajadores"])
    return sub


# ==============================================================================
# 01. Tiempos de ejecucion (media +- desviacion estandar)
# ==============================================================================
def graficar_01_tiempos(filas: list[dict], out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.9), dpi=DPI)
    ps = [1, 2, 4, 8]

    for ax, inst in zip(axes, ("I1", "I2", "I3")):
        sec = filtrar_serie(filas, inst, "secuencial")[0]
        mp = filtrar_serie(filas, inst, "multiprocessing")
        mpi = filtrar_serie(filas, inst, "mpi")

        t_sec = sec["total_media_s"]
        ax.axhline(
            t_sec, color=PALETA["secuencial"], linestyle="--", linewidth=1.4, zorder=2,
            label="Secuencial (referencia)",
        )
        ax.text(
            8.1, t_sec, f" {t_sec:.1f}s", va="center", ha="left",
            fontsize=8.0, color=PALETA["secuencial"], fontweight="bold",
        )

        ax.errorbar(
            [r["trabajadores"] for r in mp],
            [r["total_media_s"] for r in mp],
            yerr=[r["total_std_s"] for r in mp],
            color=PALETA["mp"], marker="o", markersize=6.5, linewidth=2.1,
            capsize=3.5, elinewidth=1.1, label="Multiprocessing", zorder=4,
        )
        ax.errorbar(
            [r["trabajadores"] for r in mpi],
            [r["total_media_s"] for r in mpi],
            yerr=[r["total_std_s"] for r in mpi],
            color=PALETA["mpi"], marker="s", markersize=6.0, linewidth=2.1,
            capsize=3.5, elinewidth=1.1, label="MPI (mpi4py)", zorder=4,
        )

        mejor = min(mp + mpi, key=lambda r: r["total_media_s"])
        etq_est = "MP" if mejor["estrategia"] == "multiprocessing" else "MPI"
        ax.annotate(
            f"Mín: {mejor['total_media_s']:.2f}s\n({etq_est} p={mejor['trabajadores']})",
            xy=(mejor["trabajadores"], mejor["total_media_s"]),
            xytext=(-52, -32) if mejor["trabajadores"] == 8 else (-40, -34),
            textcoords="offset points",
            fontsize=7.9,
            color=PALETA["texto"],
            bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1", lw=0.8),
            arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.8),
        )

        estilar_eje(ax, grid_axis="both")
        ax.set_xticks(ps)
        ax.set_xlim(0.5, 8.95)
        ymax = max(r["total_media_s"] + r["total_std_s"] for r in mp + mpi + [sec]) * 1.12
        ax.set_ylim(0, ymax)
        ax.set_title(ETIQUETAS_INST[inst], fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel("Procesos / Ranks (p)", fontsize=9.5)
        if inst == "I1":
            ax.set_ylabel("Tiempo total promedio (s)", fontsize=9.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.875), ncol=3, fontsize=9.2)
    titulo_editorial(
        fig,
        "Tiempo total de ejecución por estrategia y nivel de paralelismo",
        "Promedio ± desviación estándar sobre 3 repeticiones por configuración (81 ejecuciones oficiales)",
        y_title=0.975, y_sub=0.918,
    )
    fig.tight_layout(rect=(0, 0.01, 1, 0.82))
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


# ==============================================================================
# 02. Speedup global (MP vs MPI vs Ideal)
# ==============================================================================
def graficar_02_speedup(filas: list[dict], out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.9), dpi=DPI, sharey=True)
    ps = [1, 2, 4, 8]

    for ax, inst in zip(axes, ("I1", "I2", "I3")):
        mp = filtrar_serie(filas, inst, "multiprocessing")
        mpi = filtrar_serie(filas, inst, "mpi")

        ax.plot(ps, ps, linestyle="--", color=PALETA["ideal"], linewidth=1.4, label="Ideal (S = p)", zorder=2)
        ax.axhline(1.0, linestyle=":", color="#CBD5E1", linewidth=1.1, zorder=1)

        ax.plot(
            [r["trabajadores"] for r in mp], [r["speedup"] for r in mp],
            color=PALETA["mp"], marker="o", markersize=6.5, linewidth=2.2,
            label="Multiprocessing", zorder=4,
        )
        ax.plot(
            [r["trabajadores"] for r in mpi], [r["speedup"] for r in mpi],
            color=PALETA["mpi"], marker="s", markersize=6.0, linewidth=2.2,
            label="MPI (mpi4py)", zorder=4,
        )

        s_mp8 = mp[-1]["speedup"]
        s_mpi8 = mpi[-1]["speedup"]
        dy_mp = 8 if s_mp8 >= s_mpi8 else -14
        dy_mpi = -14 if s_mp8 >= s_mpi8 else 8
        ax.annotate(f"{s_mp8:.2f}×", xy=(8, s_mp8), xytext=(-4, dy_mp), textcoords="offset points",
                    ha="center", fontsize=8.3, fontweight="bold", color=PALETA["mp"])
        ax.annotate(f"{s_mpi8:.2f}×", xy=(8, s_mpi8), xytext=(-4, dy_mpi), textcoords="offset points",
                    ha="center", fontsize=8.3, fontweight="bold", color=PALETA["mpi"])

        estilar_eje(ax, grid_axis="both")
        ax.set_xticks(ps)
        ax.set_xlim(0.6, 8.5)
        ax.set_ylim(0, 8.5)
        ax.set_title(ETIQUETAS_INST[inst], fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel("Procesos / Ranks (p)", fontsize=9.5)
        if inst == "I1":
            ax.set_ylabel("Speedup real (T_sec / T_p)", fontsize=9.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.875), ncol=3, fontsize=9.2)
    titulo_editorial(
        fig,
        "Aceleración (Speedup) total frente al escalamiento lineal ideal",
        "Comparativa de escalabilidad fuerte entre Multiprocessing y MPI en I1, I2 e I3",
        y_title=0.975, y_sub=0.918,
    )
    fig.tight_layout(rect=(0, 0.01, 1, 0.82))
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


# ==============================================================================
# 02b. NUEVA: Speedup desglosado por modelo (Total vs Computo puro + Comm/Merge)
# ==============================================================================
def graficar_02b_speedup_desglosado(filas: list[dict], out: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15.2, 8.4), dpi=DPI, sharex=True)
    ps = [1, 2, 4, 8]
    modelos = [
        ("multiprocessing", "Multiprocessing", PALETA["mp"]),
        ("mpi", "MPI (mpi4py)", PALETA["mpi"]),
    ]

    for fila_idx, (est, nombre_est, color_comp) in enumerate(modelos):
        for col_idx, inst in enumerate(("I1", "I2", "I3")):
            ax = axes[fila_idx, col_idx]
            sec = filtrar_serie(filas, inst, "secuencial")[0]
            serie = filtrar_serie(filas, inst, est)

            xs = [r["trabajadores"] for r in serie]
            s_tot = [r["speedup"] for r in serie]
            s_comp = [sec["computo_media_s"] / r["computo_media_s"] for r in serie]
            pct_merge = [(r["comm_merge_media_s"] / r["total_media_s"]) * 100.0 for r in serie]
            seg_merge = [r["comm_merge_media_s"] for r in serie]

            # Eje secundario derecho: % del tiempo total consumido por Comm + Merge
            ax2 = ax.twinx()
            ax2.bar(
                xs, pct_merge, width=0.55, color=PALETA["fase_merge"], alpha=0.22,
                edgecolor=PALETA["fase_merge"], linewidth=0.8, zorder=1,
            )
            ax2.set_ylim(0, 105)
            ax2.spines["top"].set_visible(False)
            ax2.spines["left"].set_visible(False)
            ax2.spines["right"].set_color("#D97706")
            ax2.tick_params(axis="y", colors="#B45309", labelsize=8.0, length=3)
            if col_idx == 2:
                ax2.set_ylabel("% tiempo en Comm + Merge", fontsize=8.8, color="#B45309")
            else:
                ax2.set_yticklabels([])

            ax.set_zorder(ax2.get_zorder() + 1)
            ax.patch.set_visible(False)

            ax.plot(ps, ps, linestyle="--", color=PALETA["ideal"], linewidth=1.3, zorder=2)
            ax.fill_between(xs, s_tot, s_comp, color="#FEF3C7", alpha=0.55, zorder=2)
            ax.plot(xs, s_comp, color=color_comp, marker="o", markersize=6.2, linewidth=2.2, zorder=4)
            ax.plot(xs, s_tot, color=PALETA["negativa"], marker="s", markersize=5.8, linewidth=2.1, zorder=5)

            for idx_pt in (2, 3):  # p=4 y p=8
                p_val = xs[idx_pt]
                ax.annotate(
                    f"{s_comp[idx_pt]:.2f}×",
                    xy=(p_val, s_comp[idx_pt]),
                    xytext=(-14 if p_val == 8 else -4, 7),
                    textcoords="offset points",
                    ha="center", fontsize=8.0, fontweight="bold", color=color_comp,
                )
                ax.annotate(
                    f"{s_tot[idx_pt]:.2f}×",
                    xy=(p_val, s_tot[idx_pt]),
                    xytext=(-10 if p_val == 8 else 0, -14),
                    textcoords="offset points",
                    ha="center", fontsize=8.0, fontweight="bold", color=PALETA["negativa"],
                )

            ax2.text(
                8.0, pct_merge[-1] + 2.5,
                f"Merge:\n{pct_merge[-1]:.0f}% ({seg_merge[-1]:.1f}s)",
                ha="center", va="bottom", fontsize=7.4, color="#92400E", fontweight="bold",
            )

            estilar_eje(ax, grid_axis="y")
            ax.set_xticks(ps)
            ax.set_xlim(0.4, 8.85)
            ax.set_ylim(0, 8.6)

            if fila_idx == 0:
                ax.set_title(ETIQUETAS_INST[inst], fontsize=11, fontweight="bold", pad=8)
            if fila_idx == 1:
                ax.set_xlabel("Procesos / Ranks (p)", fontsize=9.5)
            if col_idx == 0:
                ax.set_ylabel(f"{nombre_est}\nSpeedup (×)", fontsize=9.5, fontweight="bold")

    legend_elems = [
        Line2D([0], [0], color=PALETA["ideal"], ls="--", lw=1.4, label="Speedup ideal (S = p)"),
        Line2D([0], [0], color=PALETA["mp"], marker="o", lw=2.2, label="Speedup cómputo puro — MP"),
        Line2D([0], [0], color=PALETA["mpi"], marker="o", lw=2.2, label="Speedup cómputo puro — MPI"),
        Line2D([0], [0], color=PALETA["negativa"], marker="s", lw=2.1, label="Speedup tiempo completo (total)"),
        Patch(facecolor=PALETA["fase_merge"], edgecolor=PALETA["fase_merge"], alpha=0.28,
              label="% del tiempo total en Comm + Merge (eje der.)"),
    ]
    fig.legend(handles=legend_elems, loc="upper center", bbox_to_anchor=(0.5, 0.905), ncol=3, fontsize=8.8)

    titulo_editorial(
        fig,
        "Desglose del Speedup por modelo: Cómputo paralelo vs. Tiempo completo e impacto del Merge",
        "El cómputo puro escala hasta 5.1×–6.0×, pero la comunicación y fusión serial (hasta 72% del tiempo) acotan el speedup total (Ley de Amdahl)",
        y_title=0.982, y_sub=0.942,
    )
    fig.tight_layout(rect=(0, 0.01, 1, 0.845))
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


# ==============================================================================
# 03. Eficiencia paralela (E_p = S_p / p)
# ==============================================================================
def graficar_03_eficiencia(filas: list[dict], out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.9), dpi=DPI, sharey=True)
    ps = [1, 2, 4, 8]

    for ax, inst in zip(axes, ("I1", "I2", "I3")):
        mp = filtrar_serie(filas, inst, "multiprocessing")
        mpi = filtrar_serie(filas, inst, "mpi")

        ax.axhline(1.0, linestyle="--", color=PALETA["ideal"], linewidth=1.4, label="Ideal (E = 1.0)", zorder=2)

        xs_mp = [r["trabajadores"] for r in mp]
        ys_mp = [r["eficiencia"] for r in mp]
        xs_mpi = [r["trabajadores"] for r in mpi]
        ys_mpi = [r["eficiencia"] for r in mpi]

        ax.plot(xs_mp, ys_mp, color=PALETA["mp"], marker="o", markersize=6.5, linewidth=2.2, label="Multiprocessing", zorder=4)
        ax.plot(xs_mpi, ys_mpi, color=PALETA["mpi"], marker="s", markersize=6.0, linewidth=2.2, label="MPI (mpi4py)", zorder=4)
        ax.fill_between(xs_mp, ys_mp, 0, color=PALETA["mp"], alpha=0.05, zorder=1)

        for idx_pt in (0, 3):
            v_mp, v_mpi = ys_mp[idx_pt], ys_mpi[idx_pt]
            p_val = xs_mp[idx_pt]
            ax.annotate(
                f"{v_mp*100:.0f}%", xy=(p_val, v_mp),
                xytext=(0, 8 if v_mp >= v_mpi else -14), textcoords="offset points",
                ha="center", fontsize=8.0, fontweight="bold", color=PALETA["mp"],
            )
            ax.annotate(
                f"{v_mpi*100:.0f}%", xy=(p_val, v_mpi),
                xytext=(0, -14 if v_mp >= v_mpi else 8), textcoords="offset points",
                ha="center", fontsize=8.0, fontweight="bold", color=PALETA["mpi"],
            )

        estilar_eje(ax, grid_axis="both")
        ax.set_xticks(ps)
        ax.set_xlim(0.5, 8.6)
        ax.set_ylim(0, 1.12)
        ax.set_title(ETIQUETAS_INST[inst], fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel("Procesos / Ranks (p)", fontsize=9.5)
        if inst == "I1":
            ax.set_ylabel("Eficiencia paralela (E_p = S_p / p)", fontsize=9.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.875), ncol=3, fontsize=9.2)
    titulo_editorial(
        fig,
        "Eficiencia paralela al incrementar el número de trabajadores",
        "Aprovechamiento efectivo por proceso/rank en escalabilidad fuerte (I1, I2 e I3)",
        y_title=0.975, y_sub=0.918,
    )
    fig.tight_layout(rect=(0, 0.01, 1, 0.82))
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


# ==============================================================================
# 04. Desglose de tiempo por fase en las 3 instancias (I1, I2 e I3)
# ==============================================================================
def graficar_04_desglose_fases(filas: list[dict], out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.4), dpi=DPI)
    orden_cfg = [
        ("secuencial", 1, "Sec\n(1)"),
        ("multiprocessing", 1, "MP\n(1)"),
        ("multiprocessing", 2, "MP\n(2)"),
        ("multiprocessing", 4, "MP\n(4)"),
        ("multiprocessing", 8, "MP\n(8)"),
        ("mpi", 1, "MPI\n(1)"),
        ("mpi", 2, "MPI\n(2)"),
        ("mpi", 4, "MPI\n(4)"),
        ("mpi", 8, "MPI\n(8)"),
    ]

    for ax, inst in zip(axes, ("I1", "I2", "I3")):
        mapa = {(r["estrategia"], r["trabajadores"]): r for r in filas if r["instancia"] == inst}
        xs = np.arange(len(orden_cfg))
        io_v = np.array([mapa[(e, p)]["lectura_media_s"] for e, p, _ in orden_cfg])
        comp_v = np.array([mapa[(e, p)]["computo_media_s"] for e, p, _ in orden_cfg])
        merge_v = np.array([mapa[(e, p)]["comm_merge_media_s"] for e, p, _ in orden_cfg])
        tot_v = io_v + comp_v + merge_v

        ax.bar(xs, io_v, width=0.68, color=PALETA["fase_io"], label="Lectura disco (I/O)", zorder=3)
        ax.bar(xs, comp_v, bottom=io_v, width=0.68, color=PALETA["fase_comp"], label="Cómputo (CPU)", zorder=3)
        ax.bar(xs, merge_v, bottom=io_v + comp_v, width=0.68, color=PALETA["fase_merge"], label="Comunicación + Merge", zorder=3)

        ax.axvline(0.5, color="#CBD5E1", linestyle=":", linewidth=1.0, zorder=2)
        ax.axvline(4.5, color="#CBD5E1", linestyle=":", linewidth=1.0, zorder=2)

        for i, total in enumerate(tot_v):
            ax.text(
                i, total + (tot_v.max() * 0.018), f"{total:.1f}s",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=PALETA["texto"],
            )
            if merge_v[i] > tot_v.max() * 0.14:
                pct = (merge_v[i] / total) * 100.0
                ax.text(
                    i, io_v[i] + comp_v[i] + merge_v[i] * 0.5, f"{pct:.0f}%",
                    ha="center", va="center", fontsize=7.2, color="#FFFFFF", fontweight="bold", zorder=4,
                )

        estilar_eje(ax, grid_axis="y")
        ax.set_xticks(xs)
        ax.set_xticklabels([lbl for _, _, lbl in orden_cfg], fontsize=8.0)
        ax.set_ylim(0, tot_v.max() * 1.15)
        ax.set_title(ETIQUETAS_INST[inst], fontsize=11, fontweight="bold", pad=8)
        if inst == "I1":
            ax.set_ylabel("Tiempo promedio (s)", fontsize=9.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.88), ncol=3, fontsize=9.3)
    titulo_editorial(
        fig,
        "Desglose de tiempo por fase en las tres instancias (I1, I2 e I3)",
        "Distribución de I/O, cómputo paralelo y comunicación + fusión (el porcentaje interno indica el peso de Comm + Merge)",
        y_title=0.975, y_sub=0.922,
    )
    fig.tight_layout(rect=(0, 0.01, 1, 0.83))
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


# ==============================================================================
# Adaptadores flexibles para analisis_I3.json
# ==============================================================================
def _extraer_matriz(analisis: dict) -> dict:
    for k in ("matriz_confusion", "confusion_matrix"):
        if k in analisis:
            return analisis[k]
    if "clasificador" in analisis and "matriz_confusion" in analisis["clasificador"]:
        return analisis["clasificador"]["matriz_confusion"]
    raise KeyError(f"No se encontro 'matriz_confusion'. Claves disponibles: {list(analisis.keys())}")


def _extraer_metricas(analisis: dict) -> dict:
    for k in ("metricas_clasificador", "metricas"):
        if k in analisis:
            return analisis[k]
    raise KeyError(f"No se encontro 'metricas_clasificador'. Claves disponibles: {list(analisis.keys())}")


def _normalizar_lista_pares(obj) -> list[tuple[str, int]]:
    if isinstance(obj, dict):
        return sorted(((str(k), int(v)) for k, v in obj.items()), key=lambda x: x[1], reverse=True)
    if isinstance(obj, list):
        out = []
        for item in obj:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                out.append((str(item[0]), int(item[1])))
            elif isinstance(item, dict):
                t = item.get("termino") or item.get("ngrama") or item.get("palabra") or item.get("term")
                c = item.get("frecuencia") or item.get("conteo") or item.get("count") or item.get("freq")
                out.append((str(t), int(c)))
        return out
    return []


def _extraer_ngramas(analisis: dict) -> tuple[list, list, list]:
    cont = analisis.get("top_ngramas") or analisis.get("ngramas") or analisis
    uni = cont.get("unigramas") or cont.get("top_unigramas") or cont.get("1gramas") or []
    bi = cont.get("bigramas") or cont.get("top_bigramas") or cont.get("2gramas") or []
    tri = cont.get("trigramas") or cont.get("top_trigramas") or cont.get("3gramas") or []
    return (
        _normalizar_lista_pares(uni)[:15],
        _normalizar_lista_pares(bi)[:15],
        _normalizar_lista_pares(tri)[:15],
    )


def _extraer_aspectos(analisis: dict) -> dict[str, dict[str, int]]:
    bruto = analisis.get("aspectos") or analisis.get("polaridad_aspectos") or {}
    res = {}
    for asp, val in bruto.items():
        if not isinstance(val, dict):
            continue
        sub = val.get("sentimientos", val)
        pos = int(sub.get("positiva", 0))
        neu = int(sub.get("neutral", 0))
        neg = int(sub.get("negativa", 0))
        res[asp] = {"positiva": pos, "neutral": neu, "negativa": neg, "total": pos + neu + neg}
    return res


def _extraer_tendencias_anuales(analisis: dict) -> tuple[list[int], dict[str, list[float]], dict[str, list[int]]]:
    fuente = (
        analisis.get("tendencias_anuales")
        or analisis.get("tendencias", {}).get("anual")
        or analisis.get("tendencias", {}).get("por_anio")
        or analisis.get("por_anio")
        or analisis.get("series_anuales")
    )
    if fuente is None:
        raise KeyError(f"No se encontraron tendencias anuales. Claves: {list(analisis.keys())}")

    if "sentimientos" in fuente and isinstance(fuente["sentimientos"], dict):
        sent_map = fuente["sentimientos"]
        asp_map = fuente.get("aspectos", {})
        anios = sorted(int(a) for a in sent_map.keys())
        props = {c: [] for c in CLASES}
        todos_asp = set()
        for a in anios:
            d = sent_map[str(a)] if str(a) in sent_map else sent_map[a]
            tot = sum(d.get(c, 0) for c in CLASES) or 1
            for c in CLASES:
                props[c].append(d.get(c, 0) / tot * 100.0)
            da = asp_map.get(str(a), asp_map.get(a, {}))
            todos_asp.update(da.keys())
        asp_series = {asp: [] for asp in sorted(todos_asp)}
        for a in anios:
            da = asp_map.get(str(a), asp_map.get(a, {}))
            for asp in asp_series:
                v = da.get(asp, 0)
                asp_series[asp].append(sum(v.values()) if isinstance(v, dict) else int(v))
        return anios, props, asp_series

    anios = sorted(int(a) for a in fuente.keys() if str(a).isdigit())
    props = {c: [] for c in CLASES}
    todos_asp = set()
    for a in anios:
        bloque = fuente[str(a)] if str(a) in fuente else fuente[a]
        s_dict = bloque.get("sentimientos", bloque)
        tot = sum(s_dict.get(c, 0) for c in CLASES) or 1
        for c in CLASES:
            props[c].append(s_dict.get(c, 0) / tot * 100.0)
        da = bloque.get("aspectos", {})
        if isinstance(da, dict):
            todos_asp.update(da.keys())

    asp_series = {asp: [] for asp in sorted(todos_asp)}
    for a in anios:
        bloque = fuente[str(a)] if str(a) in fuente else fuente[a]
        da = bloque.get("aspectos", {})
        for asp in asp_series:
            v = da.get(asp, 0)
            asp_series[asp].append(sum(v.values()) if isinstance(v, dict) else int(v))
    return anios, props, asp_series


# ==============================================================================
# 05. Distribucion de sentimientos y Matriz de confusion (I3)
# ==============================================================================
def graficar_05_sentimientos_matriz(analisis: dict, out: Path) -> None:
    mat_dict = _extraer_matriz(analisis)
    met = _extraer_metricas(analisis)
    mat = np.array([[mat_dict[r][p] for p in CLASES] for r in CLASES], dtype=int)
    tot_pred = mat.sum(axis=0)
    total = int(mat.sum())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=DPI, gridspec_kw={"width_ratios": [1.0, 1.15]})

    colores_clases = [PALETA["negativa"], PALETA["neutral"], PALETA["positiva"]]
    xs = np.arange(3)
    bars = ax1.bar(xs, tot_pred, width=0.58, color=colores_clases, edgecolor="#1E293B", linewidth=0.7, zorder=3)
    for b, val in zip(bars, tot_pred):
        pct = val / total * 100.0
        ax1.text(
            b.get_x() + b.get_width() / 2.0, val + total * 0.018,
            f"{val:,}\n({pct:.1f}%)", ha="center", va="bottom",
            fontsize=8.8, fontweight="bold", color=PALETA["texto"],
        )
    estilar_eje(ax1, grid_axis="y")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([c.capitalize() for c in CLASES], fontsize=9.8)
    ax1.set_ylim(0, tot_pred.max() * 1.19)
    ax1.set_ylabel("Cantidad de reseñas", fontsize=9.5)
    ax1.set_title("Distribución predicha (enfoque léxico)", fontsize=11, fontweight="bold", pad=10)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))

    tot_fila = mat.sum(axis=1, keepdims=True)
    pct_mat = np.divide(mat, tot_fila, out=np.zeros_like(mat, dtype=float), where=tot_fila > 0) * 100.0
    im = ax2.imshow(pct_mat, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")

    for i in range(3):
        for j in range(3):
            vp = pct_mat[i, j]
            va = mat[i, j]
            c_txt = "#FFFFFF" if vp >= 52 else PALETA["texto"]
            ax2.text(
                j, i, f"{vp:.1f}%\n({va:,})",
                ha="center", va="center", color=c_txt,
                fontsize=9.2, fontweight="bold" if i == j else "normal",
            )

    ax2.set_xticks(np.arange(3))
    ax2.set_yticks(np.arange(3))
    ax2.set_xticklabels([c.capitalize() for c in CLASES], fontsize=9.5)
    ax2.set_yticklabels([c.capitalize() for c in CLASES], fontsize=9.5)
    ax2.set_xticks(np.arange(-0.5, 3, 1), minor=True)
    ax2.set_yticks(np.arange(-0.5, 3, 1), minor=True)
    ax2.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=2.2)
    ax2.tick_params(which="minor", bottom=False, left=False)
    for sp in ax2.spines.values():
        sp.set_visible(False)

    ax2.set_xlabel("Predicción del clasificador léxico", fontsize=9.5)
    ax2.set_ylabel("Referencia real (estrellas)", fontsize=9.5)
    ax2.set_title(
        f"Matriz de confusión (% por clase real) | Acc={met['accuracy']*100:.2f}% | F1 Macro={met['f1_macro']:.4f}",
        fontsize=10.3, fontweight="bold", pad=10,
    )

    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("Porcentaje por clase real (%)", fontsize=8.8)
    cbar.outline.set_visible(False)

    titulo_editorial(
        fig,
        f"Análisis de sentimientos y evaluación del clasificador en I3 ({total:,} reseñas)",
        "Distribución de polaridad predicha y matriz de confusión normalizada frente a la calificación por estrellas",
        y_title=0.975, y_sub=0.918,
    )
    fig.tight_layout(rect=(0, 0.01, 1, 0.87))
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


# ==============================================================================
# 06. Top 15 Unigramas, Bigramas y Trigramas (I3)
# ==============================================================================
def graficar_06_ngramas(analisis: dict, out: Path) -> None:
    uni, bi, tri = _extraer_ngramas(analisis)
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.8), dpi=DPI)
    paneles = [
        ("Top 15 Unigramas", uni, PALETA["uni"]),
        ("Top 15 Bigramas", bi, PALETA["bi"]),
        ("Top 15 Trigramas", tri, PALETA["tri"]),
    ]

    for ax, (titulo, pares, color) in zip(axes, paneles):
        pares_ord = list(reversed(pares))
        terms = [p[0] for p in pares_ord]
        freqs = [p[1] for p in pares_ord]
        ys = np.arange(len(terms))

        ax.barh(ys, freqs, height=0.72, color=color, alpha=0.88, edgecolor="none", zorder=3)
        max_f = max(freqs) if freqs else 1
        for y, f in zip(ys, freqs):
            ax.text(
                f + max_f * 0.018, y, f"{f:,}",
                va="center", ha="left", fontsize=7.6, color=PALETA["subtitulo"],
            )

        estilar_eje(ax, grid_axis="x")
        ax.set_yticks(ys)
        ax.set_yticklabels(terms, fontsize=8.8)
        ax.set_xlim(0, max_f * 1.24)
        ax.set_xlabel("Frecuencia absoluta", fontsize=9.2)
        ax.set_title(titulo, fontsize=11, fontweight="bold", pad=8)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x/1000)}k" if x >= 1000 else f"{int(x)}"))

    titulo_editorial(
        fig,
        "Términos y expresiones más frecuentes en I3 (1,000,000 de reseñas)",
        "Prevalencia de negaciones ('not', 'not work', 'would not recommend') y expresiones técnicas del dominio Electronics",
        y_title=0.978, y_sub=0.922,
    )
    fig.tight_layout(rect=(0, 0.01, 1, 0.875))
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


# ==============================================================================
# 07. Menciones y polaridad por aspecto (I3)
# ==============================================================================
def graficar_07_aspectos(analisis: dict, out: Path) -> None:
    aspectos = _extraer_aspectos(analisis)
    orden = sorted(aspectos.items(), key=lambda kv: kv[1]["total"])
    nombres = [k.capitalize() for k, _ in orden]
    pos = np.array([v["positiva"] for _, v in orden])
    neu = np.array([v["neutral"] for _, v in orden])
    neg = np.array([v["negativa"] for _, v in orden])
    tot = pos + neu + neg

    fig, ax = plt.subplots(figsize=(11.6, 5.4), dpi=DPI)
    ys = np.arange(len(nombres))

    ax.barh(ys, pos, height=0.62, color=PALETA["positiva"], label="Positiva", zorder=3)
    ax.barh(ys, neu, left=pos, height=0.62, color=PALETA["neutral"], label="Neutral", zorder=3)
    ax.barh(ys, neg, left=pos + neu, height=0.62, color=PALETA["negativa"], label="Negativa", zorder=3)

    max_t = tot.max() if len(tot) else 1
    for i, (t, ng) in enumerate(zip(tot, neg)):
        pct_neg = (ng / t * 100.0) if t else 0.0
        ax.text(
            t + max_t * 0.015, i, f"{t:,}  ({pct_neg:.1f}% neg)",
            va="center", ha="left", fontsize=8.8, fontweight="bold", color=PALETA["texto"],
        )

    estilar_eje(ax, grid_axis="x")
    ax.set_yticks(ys)
    ax.set_yticklabels(nombres, fontsize=9.8, fontweight="bold")
    ax.set_xlim(0, max_t * 1.28)
    ax.set_xlabel("Menciones totales en reseñas", fontsize=9.5)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.legend(loc="lower right", ncol=3, fontsize=9.2)

    titulo_editorial(
        fig,
        "Volumen de menciones y distribución de polaridad por aspecto en I3",
        "Conectividad, precio y calidad concentran el mayor volumen; batería (12.2%) y conectividad (11.3%) lideran la tasa negativa",
        y_title=0.972, y_sub=0.912,
    )
    fig.tight_layout(rect=(0, 0.01, 1, 0.86))
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


# ==============================================================================
# 08. Evolucion anual de sentimientos y aspectos (I3)
# ==============================================================================
def graficar_08_tendencias(analisis: dict, out: Path) -> None:
    anios, props, asp_series = _extraer_tendencias_anuales(analisis)
    top5_asp = sorted(asp_series.keys(), key=lambda a: sum(asp_series[a]), reverse=True)[:5]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.2, 7.2), dpi=DPI, sharex=True)

    for clase, label in (("positiva", "Positiva"), ("negativa", "Negativa"), ("neutral", "Neutral")):
        ax1.plot(
            anios, props[clase], color=PALETA[clase], marker="o", markersize=4.8,
            linewidth=2.1, label=label, zorder=4,
        )
    estilar_eje(ax1, grid_axis="both")
    ax1.set_ylabel("Proporción anual (%)", fontsize=9.5)
    ax1.set_ylim(0, 96)
    ax1.set_title("Evolución porcentual de polaridad por año", fontsize=10.8, fontweight="bold", loc="left", pad=6)
    ax1.legend(loc="center right", ncol=3, fontsize=8.8)

    for idx, asp in enumerate(top5_asp):
        ax2.plot(
            anios, asp_series[asp], color=PALETA["aspectos"][idx], marker="o", markersize=4.6,
            linewidth=2.0, label=asp.capitalize(), zorder=4,
        )
    if anios and anios[-1] == 2023:
        ax2.axvspan(2022.65, 2023.35, color="#FEF3C7", alpha=0.5, zorder=1)
        ax2.text(
            2022.55, max(max(asp_series[a]) for a in top5_asp) * 0.86,
            "Corte parcial\n2023*", ha="right", va="top",
            fontsize=8.0, color="#92400E", style="italic",
        )

    estilar_eje(ax2, grid_axis="both")
    ax2.set_ylabel("Menciones por año", fontsize=9.5)
    ax2.set_xlabel("Año de publicación de la reseña", fontsize=9.5)
    ax2.set_xticks(anios)
    ax2.set_xticklabels([str(a) for a in anios], rotation=35, ha="right", fontsize=8.5)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax2.set_title("Volumen anual de menciones de los 5 aspectos principales", fontsize=10.8, fontweight="bold", loc="left", pad=6)
    ax2.legend(loc="upper left", ncol=3, fontsize=8.8)

    titulo_editorial(
        fig,
        "Tendencias temporales de sentimientos y aspectos en I3 (1M reseñas)",
        "Serie histórica anual 2006–2023 (*la caída de volumen en 2023 corresponde al corte parcial de recolección del dataset)",
        y_title=0.978, y_sub=0.935,
    )
    fig.tight_layout(rect=(0, 0.01, 1, 0.90))
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


# ==============================================================================
# Punto de entrada
# ==============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Regenera todas las graficas oficiales con estilo academico formal.")
    parser.add_argument("--salidas", default="salidas")
    parser.add_argument("--figuras", default="informe/figuras")
    args = parser.parse_args()

    configurar_estilo()
    dir_sal = Path(args.salidas)
    dir_fig = Path(args.figuras)
    dir_fig.mkdir(parents=True, exist_ok=True)

    filas = cargar_benchmark_resumen(dir_sal / "benchmark_resumen.csv")
    analisis_i3 = json.loads((dir_sal / "analisis_I3.json").read_text(encoding="utf-8"))

    graficar_01_tiempos(filas, dir_fig / "01_tiempos_ejecucion.png")
    graficar_02_speedup(filas, dir_fig / "02_speedup.png")
    graficar_02b_speedup_desglosado(filas, dir_fig / "02b_speedup_desglosado_modelos.png")
    graficar_03_eficiencia(filas, dir_fig / "03_eficiencia.png")
    graficar_04_desglose_fases(filas, dir_fig / "04_desglose_fases_I1_I2_I3.png")
    graficar_05_sentimientos_matriz(analisis_i3, dir_fig / "05_sentimientos_matriz_I3.png")
    graficar_06_ngramas(analisis_i3, dir_fig / "06_top_ngramas_I3.png")
    graficar_07_aspectos(analisis_i3, dir_fig / "07_aspectos_polaridad_I3.png")
    graficar_08_tendencias(analisis_i3, dir_fig / "08_tendencias_anuales_I3.png")

    print(f"[OK] 9 figuras oficiales generadas en {dir_fig}/ (DPI={DPI}):")
    for nombre in (
        "01_tiempos_ejecucion.png",
        "02_speedup.png",
        "02b_speedup_desglosado_modelos.png",
        "03_eficiencia.png",
        "04_desglose_fases_I1_I2_I3.png",
        "05_sentimientos_matriz_I3.png",
        "06_top_ngramas_I3.png",
        "07_aspectos_polaridad_I3.png",
        "08_tendencias_anuales_I3.png",
    ):
        print(f"  - {nombre}")


if __name__ == "__main__":
    main()