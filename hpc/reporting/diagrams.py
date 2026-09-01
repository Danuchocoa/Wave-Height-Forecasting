#!/usr/bin/env python3
"""
diagrams.py — Python-generated architecture diagrams (networkx + matplotlib;
no Mermaid). Registers under the "diagrams" category: pipeline stage DAG with
critical path, data-flow diagram, and reporting-module dependency graph.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_core import figure   # noqa: E402

NODE_STYLE = dict(node_size=2600, node_color="#dbe7f3", edgecolors="#1f77b4",
                  linewidths=1.4, font_size=9)
CRIT_STYLE = dict(node_size=2600, node_color="#fde0dd", edgecolors="#d62728",
                  linewidths=2.0, font_size=9)


def _draw_dag(ctx, edges, critical, pos=None, title=""):
    G = nx.DiGraph()
    G.add_edges_from(edges)
    if pos is None:
        try:
            pos = nx.nx_agraph.graphviz_layout(G, prog="dot")
        except Exception:
            pos = nx.spring_layout(G, seed=42, k=0.9)
    nodes = list(G.nodes)
    crit_set = set(critical)
    regular = [n for n in nodes if n not in crit_set]
    crit_n = [n for n in nodes if n in crit_set]
    if regular:
        nx.draw_networkx_nodes(G, pos, nodelist=regular, ax=ctx.ax, **NODE_STYLE)
    if crit_n:
        nx.draw_networkx_nodes(G, pos, nodelist=crit_n, ax=ctx.ax, **CRIT_STYLE)
    nx.draw_networkx_edges(G, pos, ax=ctx.ax, arrows=True, arrowsize=14,
                           edge_color="#555", width=1.2)
    labels = {n: n.replace("_", "\n") for n in nodes}
    nx.draw_networkx_labels(G, pos, labels=labels, font_size=8, ax=ctx.ax)
    ctx.ax.axis("off")
    ctx.ax.set_title(title)
    if crit_n:
        ctx.ax.text(0.02, 0.02, "red = critical path", transform=ctx.ax.transAxes,
                    fontsize=8, color="#d62728")


@figure("diagrams", "pipeline_stage_dag",
        "Pipeline stage DAG with the critical path highlighted.")
def pipeline_dag(ctx):
    edges = [
        ("raw CSV", "QC filter"), ("QC filter", "mooring clustering"),
        ("mooring clustering", "dedup"), ("dedup", "gap imputation"),
        ("gap imputation", "feature engineering"), ("feature engineering", "scaling"),
        ("scaling", "contiguous windows"), ("contiguous windows", "train/val/test split"),
        ("train/val/test split", "FPT"), ("train/val/test split", "GBR"),
        ("train/val/test split", "Llama QLoRA"),
        ("FPT", "physics correction"), ("GBR", "physics correction"),
        ("Llama QLoRA", "physics correction"),
        ("physics correction", "results.json"), ("results.json", "predictions"),
    ]
    critical = ["feature engineering", "contiguous windows", "train/val/test split",
                "physics correction", "results.json"]
    _draw_dag(ctx, edges, critical, title="Pipeline stage DAG (critical path in red)")


@figure("diagrams", "dataflow_diagram",
        "End-to-end data flow: raw IMOS CSVs to report artifacts.")
def dataflow(ctx):
    edges = [
        ("raw IMOS CSVs", "merge_and_report.py"),
        ("merge_and_report.py", "merged_wave_data.csv"),
        ("merged_wave_data.csv", "export_for_hpc.py"),
        ("export_for_hpc.py", "cleaned_data_merged.csv"),
        ("cleaned_data_merged.csv", "upload_data.*"),
        ("upload_data.*", "Bunya /scratch"),
        ("Bunya /scratch", "sbatch run_job.slurm"),
        ("sbatch run_job.slurm", "run_pipeline.py"),
        ("run_pipeline.py", "checkpoints/"),
        ("run_pipeline.py", "results.json + predictions"),
        ("results.json + predictions", "rsync to ./results"),
        ("rsync to ./results", "reporting system"),
        ("reporting system", "reports/ (PNG + .tex)"),
    ]
    _draw_dag(ctx, edges, [], title="End-to-end data flow")


@figure("diagrams", "reporting_dependencies",
        "Dependency graph of the reporting module itself.")
def reporting_deps(ctx):
    edges = [
        ("generate_report.py", "report_core.py"),
        ("generate_report.py", "data_access.py"),
        ("generate_report.py", "latex_gen.py"),
        ("report_core.py", "pgf_writer.py"),
        ("report_core.py", "plots/01..09"),
        ("plots/01..09", "data_access.py"),
        ("data_access.py", "run_pipeline.py"),
        ("data_access.py", "profiler.py"),
        ("latex_gen.py", "report_core.py"),
    ]
    _draw_dag(ctx, edges, [], title="Reporting-module dependency graph")
