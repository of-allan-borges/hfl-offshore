"""Generate reproducible high-resolution comparison plots for HFL vs. Traditional FL.

Produces three 300-dpi PNG figures in `plots/`:
  1. `01_hfl_clusters_vs_global.png`
  2. `02_fl_vs_hfl_desempenho.png`
  3. `03_fl_vs_hfl_comunicacao_satelite.png`
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_BASELINE_DIR = Path(
    r"C:\Users\Allan\Documents\Flower\offshore\fl-offshore\results"
)
DEFAULT_HFL_DIR = Path("results")
DEFAULT_OUTPUT_DIR = Path("plots")

HFL_GLOBAL_PATTERN = re.compile(
    r"^global_metrics_(?P<base>.+)_C(?P<clusters>\d+)_K(?P<k2>\d+)_ef(?P<ef>\d+)\.csv$"
)


def configure_style() -> None:
    """Apply clean, publication-ready matplotlib styling."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#FAFAFA",
            "axes.edgecolor": "#CCCCCC",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#E0E0E0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.8,
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "legend.fontsize": 9.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def discover_matching_scenario(
    hfl_dir: Path,
    baseline_dir: Path,
    scenario: str | None = None,
) -> tuple[str, str]:
    """Find an HFL run tag and its matching Traditional FL baseline tag.

    If `scenario` is omitted, selects the matched HFL scenario with the largest
    number of `total_edge_round` (preferring full 100-round runs over quick tests).
    """
    candidates: list[tuple[int, str, str]] = []

    for path in sorted(hfl_dir.glob("global_metrics_*_C*_K*_ef*.csv")):
        match = HFL_GLOBAL_PATTERN.match(path.name)
        if not match:
            continue
        base_tag = match.group("base")
        hfl_tag = path.name.removeprefix("global_metrics_").removesuffix(".csv")

        if scenario is not None and hfl_tag != scenario and base_tag != scenario:
            continue

        hfl_cluster = hfl_dir / f"cluster_metrics_{hfl_tag}.csv"
        fl_global = baseline_dir / f"global_metrics_{base_tag}.csv"
        fl_train = baseline_dir / f"train_metrics_{base_tag}.csv"

        if not (hfl_cluster.exists() and fl_global.exists() and fl_train.exists()):
            continue

        df_g = pd.read_csv(path)
        max_edge_round = int(df_g["total_edge_round"].max()) if not df_g.empty else 0
        candidates.append((max_edge_round, hfl_tag, base_tag))

    if not candidates:
        raise FileNotFoundError(
            f"No matching HFL/baseline pair found between '{hfl_dir}' and "
            f"'{baseline_dir}' (scenario={scenario!r})."
        )

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    _, hfl_tag, base_tag = candidates[0]
    return hfl_tag, base_tag


def compute_communication_totals(
    fl_train: pd.DataFrame,
    hfl_global: pd.DataFrame,
    num_supernodes: int = 55,
) -> dict[str, float]:
    """Compute cumulative satellite and edge communication bytes for FL vs. HFL.

    Note: In Traditional FL `train_metrics`, Flower's `aggregate_metricrecords`
    records the weighted average payload per responding client (~48 B/client).
    Total Traditional FL satellite traffic over all rounds is therefore:
      - Download (Cloud -> sampled FPSOs): sum(comm_download_bytes) * n_sampled
      - Upload (surviving FPSOs -> Cloud): sum(comm_upload_bytes) * n_sampled * (1 - failure_rate)
    In HFL `global_metrics`, exact per-cycle totals are logged directly.
    """
    fraction = float(fl_train["fraction"].iloc[0])
    failure_rate = float(fl_train["failure_rate"].iloc[0])
    n_sampled = max(2, int(num_supernodes * fraction))

    fl_sat_download = float(fl_train["comm_download_bytes"].sum()) * n_sampled
    fl_sat_upload = (
        float(fl_train["comm_upload_bytes"].sum()) * n_sampled * (1.0 - failure_rate)
    )
    fl_sat_total = fl_sat_download + fl_sat_upload

    hfl_sat_download = float(hfl_global["comm_satellite_download_bytes"].sum())
    hfl_sat_upload = float(hfl_global["comm_satellite_upload_bytes"].sum())
    hfl_sat_total = hfl_sat_download + hfl_sat_upload

    hfl_edge_download = float(hfl_global["comm_edge_download_bytes_total"].sum())
    hfl_edge_upload = float(hfl_global["comm_edge_upload_bytes_total"].sum())
    hfl_edge_total = hfl_edge_download + hfl_edge_upload

    sat_savings_bytes = fl_sat_total - hfl_sat_total
    sat_savings_pct = (
        (sat_savings_bytes / fl_sat_total) * 100.0 if fl_sat_total > 0 else 0.0
    )

    return {
        "fl_n_sampled": float(n_sampled),
        "fl_failure_rate": failure_rate,
        "fl_sat_download_bytes": fl_sat_download,
        "fl_sat_upload_bytes": fl_sat_upload,
        "fl_sat_total_bytes": fl_sat_total,
        "hfl_sat_download_bytes": hfl_sat_download,
        "hfl_sat_upload_bytes": hfl_sat_upload,
        "hfl_sat_total_bytes": hfl_sat_total,
        "hfl_edge_download_bytes": hfl_edge_download,
        "hfl_edge_upload_bytes": hfl_edge_upload,
        "hfl_edge_total_bytes": hfl_edge_total,
        "sat_savings_bytes": sat_savings_bytes,
        "sat_savings_pct": sat_savings_pct,
    }


def build_subtitle(hfl_global: pd.DataFrame) -> str:
    """Build a concise Portuguese metadata subtitle from HFL factors."""
    row = hfl_global.iloc[-1]
    iid_str = "IID" if int(row["iid"]) == 1 else "Não-IID"
    bal_str = (
        "Desbalanceado"
        if str(row["dataset_balance_type"]).lower() == "imbalanced"
        else "Balanceado"
    )
    return (
        f"{row['fl_algo']} | AI4I 2020 ({bal_str}, {iid_str}) | "
        f"fração={float(row['fraction']):.2f} | falha satélite={int(round(float(row['failure_rate']) * 100))}% | "
        f"C={int(row['num_clusters'])} clusters, k₂={int(row['edge_rounds'])}, "
        f"seed={int(row['seed'])}"
    )


def plot_hfl_clusters_vs_global(
    hfl_cluster: pd.DataFrame,
    hfl_global: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot 1: Evolution of the 5 Cluster Leaders vs. Cloud Global model."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.0), sharex=True)

    metrics = [
        ("cluster_logloss", "global_logloss", "Log Loss", "Log Loss (menor é melhor)"),
        ("cluster_roc_auc", "global_roc_auc", "ROC-AUC", "ROC-AUC (maior é melhor)"),
        (
            "cluster_recall_bin",
            "global_recall_bin",
            "Recall (Sensibilidade)",
            "Recall / Sensibilidade (maior é melhor)",
        ),
    ]

    cluster_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#17becf"]
    cluster_ids = sorted(hfl_cluster["cluster_id"].unique())
    sync_rounds = hfl_global["total_edge_round"].values

    for ax, (c_col, g_col, title, ylabel) in zip(axes, metrics):
        for r in sync_rounds[1:]:
            ax.axvline(r, color="#DCDCDC", linestyle=":", linewidth=0.7, zorder=1)

        for idx, cid in enumerate(cluster_ids):
            sub = hfl_cluster[hfl_cluster["cluster_id"] == cid].sort_values(
                "total_edge_round"
            )
            ax.plot(
                sub["total_edge_round"],
                sub[c_col],
                color=cluster_colors[idx % len(cluster_colors)],
                alpha=0.52,
                linewidth=1.35,
                label=f"Líder Cluster {cid}",
                zorder=2,
            )

        g_sorted = hfl_global.sort_values("total_edge_round")
        ax.plot(
            g_sorted["total_edge_round"],
            g_sorted[g_col],
            color="#111111",
            linewidth=2.5,
            marker="o",
            markersize=4.2,
            markerfacecolor="#D62728",
            markeredgecolor="#111111",
            markeredgewidth=0.7,
            label="Nuvem Global (HFL)",
            zorder=4,
        )

        ax.set_title(title)
        ax.set_xlabel("Rodada de Borda Acumulada")
        ax.set_ylabel(ylabel)
        ax.set_xlim(0, int(g_sorted["total_edge_round"].max()) + 2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=6,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        bbox_to_anchor=(0.5, -0.04),
    )

    fig.suptitle(
        "HFL — Evolução dos 5 Líderes de Cluster vs. Modelo Global na Nuvem",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.text(
        0.5,
        0.955,
        build_subtitle(hfl_global),
        ha="center",
        fontsize=10,
        color="#444444",
    )

    plt.tight_layout(rect=[0, 0.05, 1, 0.93])
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_fl_vs_hfl_performance(
    fl_global: pd.DataFrame,
    hfl_global: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot 2: Direct comparison of Traditional FL vs. HFL across 100 equivalent rounds."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), sharex=True)

    fl_sorted = fl_global.sort_values("round")
    hfl_sorted = hfl_global.sort_values("total_edge_round")

    panels = [
        ("global_logloss", "Log Loss", "Log Loss (menor é melhor)", False),
        ("global_roc_auc", "ROC-AUC", "ROC-AUC (maior é melhor)", True),
        (
            "global_recall_bin",
            "Recall (Sensibilidade)",
            "Recall — Classe Falha (maior é melhor)",
            True,
        ),
        (
            "global_f1_bin",
            "F1-Score (Classe Falha)",
            "F1-Score — Classe Falha (maior é melhor)",
            True,
        ),
    ]

    fl_color = "#1F77B4"
    hfl_color = "#D62728"

    max_x = int(max(fl_sorted["round"].max(), hfl_sorted["total_edge_round"].max()))

    for ax, (col, title, ylabel, higher_better) in zip(axes.flat, panels):
        ax.plot(
            fl_sorted["round"],
            fl_sorted[col],
            color=fl_color,
            linewidth=2.0,
            alpha=0.88,
            label="FL Tradicional (artigo)",
            zorder=2,
        )
        ax.plot(
            hfl_sorted["total_edge_round"],
            hfl_sorted[col],
            color=hfl_color,
            linewidth=2.4,
            marker="o",
            markersize=4.8,
            label="HFL (3 camadas)",
            zorder=3,
        )

        # Annotate final values cleanly with non-overlapping vertical offsets
        fl_x = float(fl_sorted["round"].iloc[-1])
        fl_y = float(fl_sorted[col].iloc[-1])
        hfl_x = float(hfl_sorted["total_edge_round"].iloc[-1])
        hfl_y = float(hfl_sorted[col].iloc[-1])

        if hfl_y >= fl_y:
            hfl_dy, fl_dy = 14, -20
        else:
            hfl_dy, fl_dy = -20, 14

        ax.annotate(
            f"FL: {fl_y:.4f}",
            xy=(fl_x, fl_y),
            xytext=(-72, fl_dy),
            textcoords="offset points",
            fontsize=9.2,
            fontweight="bold",
            color=fl_color,
            bbox=dict(
                boxstyle="round,pad=0.25",
                facecolor="white",
                edgecolor=fl_color,
                alpha=0.92,
            ),
            arrowprops=dict(arrowstyle="->", color=fl_color, lw=1.0),
            zorder=5,
        )
        ax.annotate(
            f"HFL: {hfl_y:.4f}",
            xy=(hfl_x, hfl_y),
            xytext=(-78, hfl_dy),
            textcoords="offset points",
            fontsize=9.2,
            fontweight="bold",
            color=hfl_color,
            bbox=dict(
                boxstyle="round,pad=0.25",
                facecolor="white",
                edgecolor=hfl_color,
                alpha=0.92,
            ),
            arrowprops=dict(arrowstyle="->", color=hfl_color, lw=1.0),
            zorder=5,
        )

        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xlim(0, max_x + 4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for ax in axes[1, :]:
        ax.set_xlabel("Rodadas Equivalentes (FL: rodada global | HFL: rodada de borda acumulada)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        bbox_to_anchor=(0.5, -0.01),
    )

    fig.suptitle(
        "Comparação de Desempenho: FL Tradicional vs. HFL (100 Rodadas Equivalentes)",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    fig.text(
        0.5,
        0.955,
        build_subtitle(hfl_global),
        ha="center",
        fontsize=10,
        color="#444444",
    )

    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_satellite_communication(
    comm: dict[str, float],
    hfl_global: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot 3: Stacked bar chart comparing Satellite vs. Local Edge traffic."""
    fig, ax = plt.subplots(figsize=(11.5, 6.0))

    categories = [
        "FL Tradicional\n(Enlace Satélite:\nFPSOs ↔ Nuvem)",
        "HFL\n(Enlace Satélite:\nLíderes ↔ Nuvem)",
        "HFL\n(Rede Local de Borda:\nFPSOs ↔ Líderes)",
    ]

    downloads_kb = np.array(
        [
            comm["fl_sat_download_bytes"],
            comm["hfl_sat_download_bytes"],
            comm["hfl_edge_download_bytes"],
        ]
    ) / 1024.0
    uploads_kb = np.array(
        [
            comm["fl_sat_upload_bytes"],
            comm["hfl_sat_upload_bytes"],
            comm["hfl_edge_upload_bytes"],
        ]
    ) / 1024.0
    totals_kb = downloads_kb + uploads_kb
    totals_bytes = [
        comm["fl_sat_total_bytes"],
        comm["hfl_sat_total_bytes"],
        comm["hfl_edge_total_bytes"],
    ]

    x = np.arange(len(categories))
    width = 0.52

    # Distinct palettes: blue/red tones for satellite vs. green/teal for local edge
    dl_colors = ["#1F4E79", "#B22222", "#2E7D32"]
    ul_colors = ["#5B9BD5", "#F08080", "#81C784"]

    bars_dl = ax.bar(
        x,
        downloads_kb,
        width=width,
        color=dl_colors,
        edgecolor="#222222",
        linewidth=0.8,
        zorder=3,
    )
    bars_ul = ax.bar(
        x,
        uploads_kb,
        width=width,
        bottom=downloads_kb,
        color=ul_colors,
        edgecolor="#222222",
        linewidth=0.8,
        hatch="//",
        zorder=3,
    )

    # Custom clean legend explaining Download vs. Upload and Satellite vs. Edge
    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor="#1F4E79", edgecolor="#222222", label="FL — Download Satélite"),
        Patch(
            facecolor="#5B9BD5",
            edgecolor="#222222",
            hatch="//",
            label="FL — Upload Satélite",
        ),
        Patch(facecolor="#B22222", edgecolor="#222222", label="HFL — Download Satélite"),
        Patch(
            facecolor="#F08080",
            edgecolor="#222222",
            hatch="//",
            label="HFL — Upload Satélite",
        ),
        Patch(
            facecolor="#2E7D32",
            edgecolor="#222222",
            label="HFL — Download Borda (local)",
        ),
        Patch(
            facecolor="#81C784",
            edgecolor="#222222",
            hatch="//",
            label="HFL — Upload Borda (local)",
        ),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        fontsize=9.0,
    )

    y_max = max(totals_kb) * 1.24
    ax.set_ylim(0, y_max)

    # Value labels above each bar
    for xi, kb, b_val in zip(x, totals_kb, totals_bytes):
        ax.text(
            xi,
            kb + y_max * 0.02,
            f"{kb:.1f} KB\n({int(round(b_val)):,} B)".replace(",", "."),
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="#222222",
        )

    # Highlight exact satellite traffic savings between bar 0 and bar 1
    savings_pct = comm["sat_savings_pct"]
    savings_kb = comm["sat_savings_bytes"] / 1024.0
    arrow_y = totals_kb[0] * 0.72
    ax.annotate(
        f"Economia no satélite:\n-{savings_pct:.2f}%\n(-{savings_kb:.1f} KB)",
        xy=(1.0, totals_kb[1] + y_max * 0.14),
        xytext=(0.55, arrow_y),
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color="#8B0000",
        bbox=dict(
            boxstyle="round,pad=0.4",
            facecolor="#FFF3F3",
            edgecolor="#B22222",
            linewidth=1.3,
        ),
        arrowprops=dict(
            arrowstyle="->,head_width=0.35,head_length=0.5",
            color="#B22222",
            lw=1.8,
            connectionstyle="arc3,rad=-0.18",
        ),
        zorder=5,
    )

    # Visual separator between Satellite bars and Local Edge bar
    ax.axvline(1.5, color="#888888", linestyle="--", linewidth=1.1, zorder=2)

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=10, fontweight="bold")
    ax.set_ylabel("Volume Acumulado de Dados Trafegados (KB)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Comunicação Acumulada em 100 Rodadas: Enlace Satélite vs. Rede Local de Borda",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.925,
        build_subtitle(hfl_global),
        ha="center",
        fontsize=9.8,
        color="#444444",
    )
    fig.text(
        0.5,
        -0.06,
        (
            f"Nota: FL Tradicional contabiliza {int(comm['fl_n_sampled'])} FPSOs amostrados/rodada "
            f"(download satélite) e taxa de sucesso de {int(round((1 - comm['fl_failure_rate']) * 100))}% "
            f"no upload satélite; HFL utiliza as somas exatas registradas por ciclo global."
        ),
        ha="center",
        fontsize=8.5,
        color="#555555",
    )

    plt.tight_layout(rect=[0, 0.06, 1, 0.90])
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Gera gráficos comparativos (300 dpi) entre FL Tradicional e HFL."
    )
    parser.add_argument(
        "--baseline-dir",
        type=Path,
        default=DEFAULT_BASELINE_DIR,
        help="Diretório com os CSVs do FL Tradicional.",
    )
    parser.add_argument(
        "--hfl-dir",
        type=Path,
        default=DEFAULT_HFL_DIR,
        help="Diretório com os CSVs gerados pelo HFL.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Diretório de saída dos gráficos PNG.",
    )
    parser.add_argument(
        "--scenario",
        type=str,
        default=None,
        help="Tag específica do cenário (ex.: FedAvg_imbalanced_39_30_1_428956419_C5_K5_ef0).",
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=1,
        help="Índice numérico inicial dos arquivos PNG (padrão: 1 -> 01, 02, 03).",
    )
    parser.add_argument(
        "--file-prefix",
        type=str,
        default="",
        help="Prefixo opcional após o índice (ex.: 'non_iid_' -> 04_non_iid_...).",
    )
    parser.add_argument(
        "--num-supernodes",
        type=int,
        default=55,
        help="Número total de FPSOs/SuperNodes na federação (padrão: 55).",
    )
    args = parser.parse_args()

    configure_style()
    hfl_tag, base_tag = discover_matching_scenario(
        hfl_dir=args.hfl_dir,
        baseline_dir=args.baseline_dir,
        scenario=args.scenario,
    )

    hfl_global = pd.read_csv(args.hfl_dir / f"global_metrics_{hfl_tag}.csv")
    hfl_cluster = pd.read_csv(args.hfl_dir / f"cluster_metrics_{hfl_tag}.csv")
    fl_global = pd.read_csv(args.baseline_dir / f"global_metrics_{base_tag}.csv")
    fl_train = pd.read_csv(args.baseline_dir / f"train_metrics_{base_tag}.csv")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    idx = args.start_index
    pref = args.file_prefix
    p1 = args.output_dir / f"{idx:02d}_{pref}hfl_clusters_vs_global.png"
    p2 = args.output_dir / f"{idx + 1:02d}_{pref}fl_vs_hfl_desempenho.png"
    p3 = args.output_dir / f"{idx + 2:02d}_{pref}fl_vs_hfl_comunicacao_satelite.png"

    comm = compute_communication_totals(
        fl_train=fl_train,
        hfl_global=hfl_global,
        num_supernodes=args.num_supernodes,
    )

    plot_hfl_clusters_vs_global(hfl_cluster, hfl_global, p1)
    plot_fl_vs_hfl_performance(fl_global, hfl_global, p2)
    plot_satellite_communication(comm, hfl_global, p3)

    fl_last = fl_global.sort_values("round").iloc[-1]
    hfl_last = hfl_global.sort_values("total_edge_round").iloc[-1]

    print(f"Baseline FL : global_metrics_{base_tag}.csv")
    print(f"HFL         : global_metrics_{hfl_tag}.csv")
    print(f"Saved plots : {p1}, {p2}, {p3}")
    print("\n--- Final Comparison (Round 100) ---")
    for label, col in [
        ("Log Loss", "global_logloss"),
        ("ROC-AUC", "global_roc_auc"),
        ("Recall", "global_recall_bin"),
        ("F1-Score", "global_f1_bin"),
        ("Accuracy", "global_accuracy"),
        ("Balanced Acc", "global_balanced_accuracy"),
        ("PR-AUC", "global_pr_auc"),
    ]:
        print(f"  {label:14s} | FL: {fl_last[col]:.6f} | HFL: {hfl_last[col]:.6f}")
    print("\n--- Cumulative Communication (100 rounds) ---")
    print(
        f"  FL  Satellite : {comm['fl_sat_total_bytes']:.0f} B "
        f"(DL: {comm['fl_sat_download_bytes']:.0f} B, UL: {comm['fl_sat_upload_bytes']:.0f} B)"
    )
    print(
        f"  HFL Satellite : {comm['hfl_sat_total_bytes']:.0f} B "
        f"(DL: {comm['hfl_sat_download_bytes']:.0f} B, UL: {comm['hfl_sat_upload_bytes']:.0f} B)"
    )
    print(
        f"  HFL Edge Local: {comm['hfl_edge_total_bytes']:.0f} B "
        f"(DL: {comm['hfl_edge_download_bytes']:.0f} B, UL: {comm['hfl_edge_upload_bytes']:.0f} B)"
    )
    print(
        f"  Satellite Savings: {comm['sat_savings_bytes']:.0f} B ({comm['sat_savings_pct']:.2f}%)"
    )


if __name__ == "__main__":
    main()
