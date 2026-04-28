"""
Generate HTML results report from all experiment runs.

Usage:
    uv run src/report.py
    uv run src/report.py --exp-dir data/experiments --output reports/index.html
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import os


# Architecture summaries keyed by exp_id
ARCH_SUMMARIES: dict[str, dict] = {
    "01": {
        "user": "user_id → Embedding(32) → Flatten → Dense(64) → Dense(32) → L2-norm",
        "item": "movie_id → Embedding(32) → Dense(64) → Dense(32) → L2-norm",
        "notes": "Pure collaborative filtering baseline — no content features.",
    },
    "02": {
        "user": "user_id → Embedding(32) → Flatten → Dense(64) → Dense(32) → L2-norm",
        "item": "[movie_id → Embedding(32)] + [genres (20-d multi-hot) → Dense(16) → BN] → concat → MLP → L2-norm",
        "notes": "Adds genre multi-hot features to the item tower.",
    },
    "03": {
        "user": "[user_id → Embedding(32)] + [hist_ids → Embedding(32) → MaskedMeanPool → Dense(32) → BN] → concat → Dense(64) → Dense(32) → L2-norm",
        "item": "movie_id → Embedding(32) → Dense(64) → Dense(32) → L2-norm",
        "notes": "Introduces watch-history mean-pool into the user tower.",
    },
    "04": {
        "user": "[user_id → Embedding(32)] + [hist_ids → Embedding(32) → TransformerEncoder(2 layers, 4 heads, ff=64) → masked mean] → concat → Dense(64) → Dense(32) → L2-norm",
        "item": "movie_id → Embedding(32) → Dense(64) → Dense(32) → L2-norm",
        "notes": "Replaces mean-pool with self-attention over history. Underperformed vs exp03 — dataset too small to benefit.",
    },
    "05": {
        "user": "[user_id → Embedding(32)] + [hist text_embs(384) → masked mean → Dense(64) → BN] → concat → Dense(64) → Dense(32) → L2-norm",
        "item": "text_emb(384) → Dense(64) → BN → Dense(32) → L2-norm",
        "notes": "Both towers use sentence-transformer text embeddings (all-MiniLM-L6-v2, 384-d). User history pool uses the actual text embeddings of watched items. No ID bridge — towers failed to align.",
    },
    "06": {
        "user": "[user_id → Embedding(32)] + [hist_ids → Embedding(32) → MaskedMeanPool → Dense(32) → BN] → concat → Dense(64) → Dense(32) → L2-norm",
        "item": "text_emb(384) → Dense(64) → BN → Dense(32) → L2-norm",
        "notes": "Known failure. User tower is ID-based; item tower is purely text-based. No shared parameter space → contrastive loss cannot align the two towers.",
    },
    "07": {
        "user": "[user_id → Embedding(32)] + [hist_ids → Embedding(32) → MaskedMeanPool → Dense(32) → BN] → concat → Dense(64) → Dense(32) → L2-norm",
        "item": "[text_emb(384) → Dense(64) → BN] + [movie_id → Embedding(32)] → concat(96) → Dense(64) → Dense(32) → L2-norm",
        "notes": "ID Bridge fix for exp06: adds a movie_id embedding to the item tower, creating a shared ID space between the two towers. Best overall model.",
    },
    "08": {
        "user": "[user_id → Embedding(32)] + [hist_ids → shared_item_emb(32) → MaskedMeanPool → Dense(32) → BN] → concat → Dense(64) → Dense(32) → L2-norm",
        "item": "[text_emb(384) → Dense(64) → BN] + [movie_id → shared_item_emb(32)] → concat(96) → Dense(64) → Dense(32) → L2-norm",
        "notes": "Ties hist_item_emb and item_id_emb into a single shared Embedding layer. Also uses LR=5e-4, epochs=50, patience=10. Regression vs exp07 — shared embedding created conflicting gradients between towers.",
    },
    "09": {
        "user": "[user_id → Embedding(32)] + [hist_ids → Embedding(32) → MaskedMeanPool → Dense(32) → BN] → concat → Dense(64) → Dense(32) → L2-norm",
        "item": "[text_emb(384) → Dense(384, sigmoid) SE-gate ⊙ text_emb → Dense(64) → BN] + [movie_id → Embedding(32)] → concat(96) → Dense(64) → Dense(32) → L2-norm",
        "notes": "Light-SE Block (IntTower) on item text branch. A sigmoid gate learns per-dimension importance weights for the 384-d sentence-transformer embedding before projection. User tower identical to exp07.",
    },
}


def collect_runs(experiments_dir: str) -> list[dict]:
    """
    Walk data/experiments/{exp_id}/{timestamp}/ trees.
    Merge config.json + metrics.json + training_log.csv summary into one flat dict.
    Returns list sorted by exp_id, then timestamp.
    """
    runs = []
    if not os.path.isdir(experiments_dir):
        return runs

    for exp_folder in sorted(os.listdir(experiments_dir)):
        exp_dir = os.path.join(experiments_dir, exp_folder)
        if not os.path.isdir(exp_dir):
            continue

        for ts_folder in sorted(os.listdir(exp_dir)):
            run_dir = os.path.join(exp_dir, ts_folder)
            if not os.path.isdir(run_dir):
                continue

            config_path = os.path.join(run_dir, "config.json")
            metrics_path = os.path.join(run_dir, "metrics.json")
            log_path = os.path.join(run_dir, "training_log.csv")
            curves_path = os.path.join(run_dir, "training_curves.png")
            arch_user_path = os.path.join(run_dir, "architecture_user.png")
            arch_item_path = os.path.join(run_dir, "architecture_item.png")

            if not os.path.exists(config_path) or not os.path.exists(metrics_path):
                continue

            with open(config_path) as f:
                config = json.load(f)
            with open(metrics_path) as f:
                metrics = json.load(f)

            # Extract training summary from log
            epochs_ran = 0
            best_val_loss = None
            if os.path.exists(log_path):
                with open(log_path) as f:
                    rows = list(csv.DictReader(f))
                epochs_ran = len(rows)
                val_losses = [float(r["val_loss"]) for r in rows if "val_loss" in r]
                best_val_loss = min(val_losses) if val_losses else None

            row = {
                "exp_id": config.get("exp_id", exp_folder),
                "name": config.get("name", exp_folder),
                "timestamp": ts_folder,
                "run_dir": run_dir,
                "curves_path": curves_path if os.path.exists(curves_path) else None,
                "arch_user_path": arch_user_path if os.path.exists(arch_user_path) else None,
                "arch_item_path": arch_item_path if os.path.exists(arch_item_path) else None,
                "epochs_ran": epochs_ran,
                "best_val_loss": best_val_loss,
                **{k: v for k, v in metrics.items()},
                "git_commit": config.get("git_commit", ""),
            }
            runs.append(row)

    return sorted(runs, key=lambda r: (r["exp_id"], r["timestamp"]))


def _fmt(val, decimals=4) -> str:
    if val is None or val != val:  # None or NaN
        return "—"
    return f"{val:.{decimals}f}"


def _bar_svg(value: float, max_val: float, width: int = 80, height: int = 16,
             color: str = "#4a90d9") -> str:
    if max_val <= 0:
        bar_width = 0
    else:
        bar_width = max(1, int(width * value / max_val))
    return (
        f'<svg width="{width}" height="{height}" style="vertical-align:middle">'
        f'<rect width="{bar_width}" height="{height}" fill="{color}" rx="2"/>'
        f'</svg>'
    )


def generate_report(runs: list[dict], output_path: str, experiments_dir: str) -> None:
    """Generate reports/index.html and reports/results.csv."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Write results.csv
    csv_path = os.path.join(os.path.dirname(output_path), "results.csv")
    metric_cols = ["Recall@5", "Recall@10", "Recall@20", "NDCG@5", "NDCG@10", "NDCG@20"]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "exp_id", "name", "timestamp", "epochs_ran", "best_val_loss",
            *metric_cols, "git_commit",
        ])
        writer.writeheader()
        for run in runs:
            writer.writerow({col: run.get(col, "") for col in writer.fieldnames})

    if not runs:
        html = "<html><body><h1>No experiment runs found.</h1></body></html>"
        with open(output_path, "w") as f:
            f.write(html)
        print(f"Report written to {output_path} (no runs found)")
        return

    # Find best value per metric column for highlighting
    best: dict[str, float] = {}
    for col in metric_cols:
        vals = [r[col] for r in runs if isinstance(r.get(col), float)]
        if vals:
            best[col] = max(vals)

    # Bar chart max values
    bar_max: dict[str, float] = {col: best.get(col, 1.0) or 1.0 for col in metric_cols}

    # Build table rows
    table_rows = []
    for run in runs:
        cells = [
            f"<td>{run['exp_id']}</td>",
            f"<td>{run['name']}</td>",
            f"<td style='font-size:11px'>{run['timestamp']}</td>",
        ]
        for col in metric_cols:
            val = run.get(col)
            is_best = isinstance(val, float) and best.get(col) and abs(val - best[col]) < 1e-9
            color = "#4a90d9" if "Recall" in col else "#e07b39"
            bar = _bar_svg(val or 0, bar_max[col], color=color)
            cell_style = ' style="background:#e8f5e9;font-weight:bold"' if is_best else ""
            cells.append(f"<td{cell_style}>{_fmt(val)} {bar}</td>")
        cells.append(f"<td>{run['epochs_ran']}</td>")
        cells.append(f"<td>{_fmt(run.get('best_val_loss'), 4)}</td>")
        table_rows.append("<tr>" + "".join(cells) + "</tr>")

    table_html = "\n".join(table_rows)

    # Build per-run detail sections
    detail_html_parts = []
    for run in runs:
        header = (f"<h3>exp{run['exp_id']} — {run['name']} "
                  f"<span style='font-weight:normal;font-size:13px'>({run['timestamp']})</span></h3>")

        # Architecture summary card
        arch = ARCH_SUMMARIES.get(run["exp_id"])
        if arch:
            rows = "".join(
                f"<tr><td>{label}</td><td><code>{value}</code></td></tr>"
                for label, value in [("User tower", arch["user"]), ("Item tower", arch["item"])]
            )
            notes_html = f"<p class='arch-notes'>{arch['notes']}</p>" if arch.get("notes") else ""
            arch_card = (f"<div class='arch-card'>"
                         f"<table>{rows}</table>"
                         f"{notes_html}</div>")
        else:
            arch_card = ""

        imgs = []
        if run.get("curves_path"):
            rel = os.path.relpath(run["curves_path"], os.path.dirname(output_path))
            imgs.append(f"<div><p style='margin:4px 0;font-size:12px;color:#666'>Training curves</p>"
                        f"<img src='{rel}' style='max-width:100%' alt='training curves'/></div>")
        arch_row = []
        for key, label in [("arch_user_path", "User tower"), ("arch_item_path", "Item tower")]:
            if run.get(key):
                rel = os.path.relpath(run[key], os.path.dirname(output_path))
                arch_row.append(
                    f"<div style='flex:1;min-width:0'>"
                    f"<p style='margin:4px 0;font-size:12px;color:#666'>{label} architecture</p>"
                    f"<img src='{rel}' style='max-width:100%' alt='{label}'/></div>"
                )
        if arch_row:
            imgs.append(f"<div style='display:flex;gap:16px;align-items:flex-start'>"
                        + "".join(arch_row) + "</div>")
        if arch_card or imgs:
            detail_html_parts.append(
                f"<div style='margin-bottom:32px'>{header}{arch_card}" + "\n".join(imgs) + "</div>"
            )

    curves_html = "\n".join(detail_html_parts) or "<p>No artifacts found.</p>"

    generated_at = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Two-Tower Experiment Results</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
         margin: 0; padding: 24px; color: #333; background: #fafafa; }}
  h1 {{ color: #1a1a2e; }}
  h2 {{ color: #16213e; border-bottom: 2px solid #4a90d9; padding-bottom: 6px; }}
  table {{ border-collapse: collapse; width: 100%; background: #fff;
           box-shadow: 0 1px 4px rgba(0,0,0,.1); margin-bottom: 32px; }}
  th {{ background: #1a1a2e; color: #fff; padding: 10px 12px; text-align: left;
        font-size: 13px; white-space: nowrap; }}
  td {{ padding: 8px 12px; border-bottom: 1px solid #eee; font-size: 13px;
        white-space: nowrap; }}
  tr:hover td {{ background: #f0f7ff; }}
  .meta {{ color: #888; font-size: 13px; margin-bottom: 24px; }}
  .legend {{ font-size: 12px; color: #666; margin-bottom: 16px; }}
  .legend span {{ display:inline-block; width:14px; height:14px;
                  vertical-align:middle; margin-right:4px; border-radius:2px; }}
  .arch-card {{ background:#fff; border:1px solid #e0e0e0; border-radius:6px;
                padding:14px 16px; margin-bottom:16px; font-size:13px;
                box-shadow:0 1px 3px rgba(0,0,0,.07); }}
  .arch-card table {{ box-shadow:none; margin-bottom:0; }}
  .arch-card td {{ padding:4px 8px; border-bottom:none; white-space:normal; }}
  .arch-card td:first-child {{ font-weight:600; color:#1a1a2e; width:80px;
                               vertical-align:top; padding-top:5px; }}
  .arch-card code {{ background:#f4f4f4; border-radius:3px; padding:2px 5px;
                     font-size:12px; font-family:monospace; }}
  .arch-notes {{ color:#666; font-style:italic; margin-top:8px; font-size:12px; }}
</style>
</head>
<body>
<h1>Two-Tower Recommendation — Experiment Results</h1>
<p class="meta">Generated: {generated_at} &nbsp;|&nbsp; {len(runs)} run(s) found</p>

<h2>Results Summary</h2>
<p class="legend">
  <span style="background:#4a90d9"></span>Recall &nbsp;
  <span style="background:#e07b39"></span>NDCG &nbsp;
  <span style="background:#e8f5e9;border:1px solid #a5d6a7"></span>Best value per metric
</p>
<table>
  <thead>
    <tr>
      <th>Exp</th><th>Name</th><th>Timestamp</th>
      <th>Recall@5</th><th>Recall@10</th><th>Recall@20</th>
      <th>NDCG@5</th><th>NDCG@10</th><th>NDCG@20</th>
      <th>Epochs</th><th>Val Loss</th>
    </tr>
  </thead>
  <tbody>
{table_html}
  </tbody>
</table>

<h2>Training Curves</h2>
{curves_html}

</body>
</html>"""

    with open(output_path, "w") as f:
        f.write(html)

    print(f"Report written to {output_path}")
    print(f"CSV written to {csv_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate HTML experiment report.")
    parser.add_argument("--exp-dir", default="output/experiments",
                        help="Directory containing experiment runs (default: output/experiments).")
    parser.add_argument("--output", default="output/reports/index.html",
                        help="Output HTML path (default: output/reports/index.html).")
    args = parser.parse_args()

    runs = collect_runs(args.exp_dir)
    print(f"Found {len(runs)} run(s) in {args.exp_dir}")
    generate_report(runs, args.output, args.exp_dir)


if __name__ == "__main__":
    main()
