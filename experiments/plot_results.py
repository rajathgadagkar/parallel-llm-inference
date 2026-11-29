"""Generate evaluation plots from results/benchmark_summary.csv and recovery_results.csv."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent


def plot_throughput_vs_concurrency(df: pd.DataFrame, out_dir: Path) -> None:
    sub = df[(df["split_layer"].isin([0, 3]))].copy()
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for exp, grp in sub.groupby("experiment"):
        grp = grp.sort_values("concurrency")
        ax.plot(grp["concurrency"], grp["aggregate_tokens_per_sec"], marker="o", linewidth=2, label=exp)
    ax.set_title("Aggregate Generation Throughput vs. Concurrency")
    ax.set_xlabel("Concurrent Requests")
    ax.set_ylabel("Aggregate Throughput (tokens/sec)")
    ax.set_xticks(sorted(sub["concurrency"].unique()))
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "throughput_vs_concurrency.png", dpi=180)
    plt.close(fig)


def plot_latency_vs_concurrency(df: pd.DataFrame, out_dir: Path) -> None:
    sub = df[(df["split_layer"].isin([0, 3]))].copy()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for exp, grp in sub.groupby("experiment"):
        grp = grp.sort_values("concurrency")
        axes[0].plot(grp["concurrency"], grp["p50_tpot_ms"], marker="o", linewidth=2, label=exp)
        axes[1].plot(grp["concurrency"], grp["p95_tpot_ms"], marker="s", linewidth=2, label=exp)

    axes[0].set_title("Median (p50) Token Latency")
    axes[1].set_title("Tail (p95) Token Latency")
    for ax in axes:
        ax.set_xlabel("Concurrent Requests")
        ax.set_xticks(sorted(sub["concurrency"].unique()))
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Time Per Output Token (ms)")
    fig.tight_layout()
    fig.savefig(out_dir / "latency_p50_p95_vs_concurrency.png", dpi=180)
    plt.close(fig)


def plot_communication_bytes(df: pd.DataFrame, out_dir: Path) -> None:
    sub = df[df["experiment"].isin(["E3_grpc_coordinator", "E3_grpc_worker"]) & (df["split_layer"] == 3)]
    if sub.empty:
        return
    c_val = int(sub["concurrency"].min())
    sub = sub[sub["concurrency"] == c_val].sort_values("selection_mode")

    labels = [
        "Mode A (Coordinator Logits)" if m == "coordinator" else "Mode B (Worker Argmax)"
        for m in sub["selection_mode"]
    ]
    act_kb = sub["total_activation_bytes"].values / 1024.0
    ctrl_kb = sub["total_rpc_control_bytes"].values / 1024.0
    logits_kb = sub["total_logits_bytes"].values / 1024.0

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(labels, act_kb, label="Activation Payload (KiB)")
    ax.bar(labels, ctrl_kb, bottom=act_kb, label="RPC Control Overhead (KiB)")
    ax.bar(labels, logits_kb, bottom=act_kb + ctrl_kb, label="Returned Logits Payload (KiB)")
    ax.set_title(f"Transferred Bytes Breakdown: Mode A vs. Mode B (Concurrency={c_val})")
    ax.set_ylabel("Total Transferred Data (KiB)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "communication_bytes_mode_a_vs_b.png", dpi=180)
    plt.close(fig)


def plot_stage_balance(df: pd.DataFrame, out_dir: Path) -> None:
    sub = df[(df["experiment"] == "E3_grpc_worker") & (df["concurrency"] == 2)].sort_values("split_layer")
    if len(sub) < 2:
        return
    labels = [f"{int(s)}+{6 - int(s)}" for s in sub["split_layer"]]
    x = range(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar([i - width / 2 for i in x], sub["mean_stage1_compute_ms"], width=width, label="Worker 1 (Stage 1)")
    ax.bar([i + width / 2 for i in x], sub["mean_stage2_compute_ms"], width=width, label="Worker 2 (Stage 2)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_title("Stage Compute Balance Across Layer Partitions (Concurrency=2)")
    ax.set_xlabel("Layer Partition (Worker 1 + Worker 2)")
    ax.set_ylabel("Mean Stage Compute Time per Step (ms)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "stage_balance_by_split.png", dpi=180)
    plt.close(fig)


def plot_recovery(rec_csv: Path, out_dir: Path) -> None:
    if not rec_csv.exists():
        return
    rdf = pd.read_csv(rec_csv)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.bar(rdf["scenario"], rdf["total_time_s"], color=["#2563eb", "#dc2626"])
    for idx, row in rdf.iterrows():
        ax.text(
            idx,
            row["total_time_s"] + 0.05,
            f"{row['total_time_s']:.2f}s\n(retries={row['retry_count']})",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_title("End-to-End Request Latency: Normal vs. Live Worker 2 SIGKILL Recovery")
    ax.set_ylabel("Total Request Latency (s)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_dir / "recovery_overhead.png", dpi=180)
    plt.close(fig)


def plot_loopback_vs_two_node(df_local: pd.DataFrame, e4_csv: Path, out_dir: Path) -> None:
    if not e4_csv.exists():
        return
    df_e4 = pd.read_csv(e4_csv)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    for mode, label in [("coordinator", "Mode A (Logits)"), ("worker", "Mode B (Worker Argmax)")]:
        e3 = df_local[
            (df_local["experiment"] == f"E3_grpc_{mode}") & (df_local["split_layer"] == 3)
        ].sort_values("concurrency")
        e4 = df_e4[df_e4["experiment"] == f"E4_rce_{mode}"].sort_values("concurrency")
        if not e3.empty:
            axes[0].plot(e3["concurrency"], e3["aggregate_tokens_per_sec"], marker="o", linestyle="--", label=f"E3 Loopback {label}")
            axes[1].plot(e3["concurrency"], e3["p50_tpot_ms"], marker="o", linestyle="--", label=f"E3 Loopback {label}")
        if not e4.empty:
            axes[0].plot(e4["concurrency"], e4["aggregate_tokens_per_sec"], marker="s", linewidth=2, label=f"E4 Two-Node {label}")
            axes[1].plot(e4["concurrency"], e4["p50_tpot_ms"], marker="s", linewidth=2, label=f"E4 Two-Node {label}")

    axes[0].set_title("Throughput: Loopback (E3) vs. Two-Node RCE (E4)")
    axes[0].set_ylabel("Aggregate Throughput (tokens/sec)")
    axes[1].set_title("Median Token Latency: Loopback (E3) vs. Two-Node RCE (E4)")
    axes[1].set_ylabel("p50 TPOT (ms)")
    for ax in axes:
        ax.set_xlabel("Concurrent Requests")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "loopback_vs_two_node.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Parallel LLM Inference benchmark results")
    parser.add_argument("--results-dir", type=str, default="results")
    args = parser.parse_args()

    results_dir = REPO_ROOT / args.results_dir
    summary_csv = results_dir / "benchmark_summary.csv"
    if not summary_csv.exists():
        raise FileNotFoundError(
            f"{summary_csv} not found. Run experiments/run_benchmark.py first."
        )

    out_dir = results_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(summary_csv)
    plot_throughput_vs_concurrency(df, out_dir)
    plot_latency_vs_concurrency(df, out_dir)
    plot_communication_bytes(df, out_dir)
    plot_stage_balance(df, out_dir)
    plot_recovery(results_dir / "recovery_results.csv", out_dir)
    plot_loopback_vs_two_node(df, results_dir / "e4_two_node_summary.csv", out_dir)
    print(f"Saved plots to {out_dir}")


if __name__ == "__main__":
    main()
