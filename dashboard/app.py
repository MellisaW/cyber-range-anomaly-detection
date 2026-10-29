from pathlib import Path
import json

import pandas as pd
from flask import Flask, render_template_string

app = Flask(__name__)
ROOT = Path(__file__).resolve().parents[1]


def read_csv(relative_path):
    path = ROOT / relative_path
    if not path.exists():
        return None
    return pd.read_csv(path)


def read_json(relative_path):
    path = ROOT / relative_path
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def as_bool(value):
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


def is_attack(label):
    return str(label).strip().lower() not in {
        "benign", "normal", "0", "false", ""
    }


def calculate_metrics(df, label_col, prediction_col):
    if df is None or df.empty:
        return None

    actual = df[label_col].map(is_attack)
    predicted = df[prediction_col].map(as_bool)

    tp = int((actual & predicted).sum())
    tn = int((~actual & ~predicted).sum())
    fp = int((~actual & predicted).sum())
    fn = int((actual & ~predicted).sum())

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )
    fpr = fp / (fp + tn) if fp + tn else 0
    accuracy = (tp + tn) / len(df) if len(df) else 0

    return {
        "records": len(df),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "accuracy": accuracy,
    }


def pct(value):
    return f"{value * 100:.2f}%"


def load_phase4():
    data = read_csv("data/processed/hybrid_phase4_results.csv")
    if data is None:
        return None, []

    model_columns = [
        ("Isolation Forest", "if_pred"),
        ("Autoencoder", "ae_pred"),
        ("Hybrid consensus (AND)", "and_pred"),
        ("Hybrid detection (OR)", "or_pred"),
    ]

    rows = []
    for name, prediction_col in model_columns:
        metrics = calculate_metrics(data, "label", prediction_col)
        if metrics:
            rows.append({
                "name": name,
                "records": metrics["records"],
                "tp": metrics["tp"],
                "tn": metrics["tn"],
                "fp": metrics["fp"],
                "fn": metrics["fn"],
                "precision": pct(metrics["precision"]),
                "recall": pct(metrics["recall"]),
                "f1": f"{metrics['f1']:.4f}",
                "fpr": pct(metrics["fpr"]),
                "accuracy": pct(metrics["accuracy"]),
            })

    return data, rows


"""
def load_scenario_summary():
    df = read_csv("data/processed/phase6_consolidated_summary.csv")
    return df.to_dict(orient="records") if df is not None else []
"""



def load_scenario_summary():
    scenarios_dir = ROOT / "data/processed/scenarios"
    if not scenarios_dir.exists():
        return []

    summary = []
    for filepath in sorted(scenarios_dir.glob("*_predictions.csv")):
        scenario_name = filepath.name.replace("_predictions.csv", "")
        df = pd.read_csv(filepath)
        if df.empty:
            continue

        flows = len(df)
        if_flagged = int(df["if_pred"].map(as_bool).sum())
        ae_flagged = int(df["ae_pred"].map(as_bool).sum())
        and_flagged = int(df["hybrid_and_pred"].map(as_bool).sum())
        or_flagged = int(df["hybrid_or_pred"].map(as_bool).sum())

        summary.append({
            "scenario": scenario_name,
            "flows": flows,
            "if_flagged": if_flagged,
            "if_flag_rate_pct": f"{(if_flagged / flows) * 100:.2f}",
            "ae_flagged": ae_flagged,
            "ae_flag_rate_pct": f"{(ae_flagged / flows) * 100:.2f}",
            "hybrid_and_flagged": and_flagged,
            "hybrid_and_flag_rate_pct": f"{(and_flagged / flows) * 100:.2f}",
            "hybrid_or_flagged": or_flagged,
            "hybrid_or_flag_rate_pct": f"{(or_flagged / flows) * 100:.2f}",
            "interpretation": f"Evaluated scenario ({flows} records)",
        })

    return summary







def load_phase7():
    df = read_csv(
        "data/processed/phase7_lateral_movement/"
        "ssh_remote_access_predictions.csv"
    )
    if df is None or df.empty:
        return None

    row = df.iloc[0].to_dict()
    for key in ("if_pred", "ae_pred", "hybrid_and_pred", "hybrid_or_pred"):
        row[key] = as_bool(row.get(key, False))
    return row


def load_unsw():
    metrics = read_json(
        "data/processed/unsw_nb15/unsw_nb15_benchmark_metrics.json"
    )
    categories = read_csv(
        "data/processed/unsw_nb15/unsw_nb15_attack_category_metrics.csv"
    )
    return metrics, (
        categories.to_dict(orient="records")
        if categories is not None else []
    )


TEMPLATE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cyber Range | Anomaly Detection Dashboard</title>
<style>
:root {
  color-scheme: dark;
  --bg: #101722; --panel: #192433; --line: #314154;
  --text: #edf2f7; --muted: #aab8c8; --accent: #68b5ff;
}
* { box-sizing: border-box; }
body {
  margin: 0; background: var(--bg); color: var(--text);
  font: 15px/1.55 system-ui, sans-serif;
}
header { padding: 28px 5%; background: #172537; border-bottom: 1px solid var(--line); }
header h1 { margin: 0 0 6px; font-size: clamp(23px, 4vw, 32px); }
header p { color: var(--muted); margin: 0; }
main { max-width: 1400px; padding: 24px 5% 50px; margin: auto; }
section { margin: 28px 0; }
h2 { font-size: 21px; margin: 0 0 14px; }
h3 { font-size: 16px; margin: 0 0 12px; }
.note { color: var(--muted); font-size: 13px; margin: 0 0 14px; }
.cards { display: grid; grid-template-columns: repeat(auto-fit,minmax(180px,1fr)); gap: 12px; }
.card, .panel { background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 17px; }
.card .label { color: var(--muted); font-size: 13px; }
.card .value { font-size: 25px; font-weight: 700; margin-top: 5px; }
.table-wrap { overflow-x: auto; border: 1px solid var(--line); border-radius: 9px; }
table { border-collapse: collapse; width: 100%; min-width: 700px; background: var(--panel); }
th, td { text-align: left; padding: 10px 12px; border-bottom: 1px solid var(--line); }
th { background: #223247; color: #dcecff; font-size: 13px; }
td { font-size: 13px; }
tr:last-child td { border-bottom: 0; }
.pill { display: inline-block; border: 1px solid var(--line); border-radius: 20px; padding: 2px 9px; font-size: 12px; }
.yes { color: #9ae6b4; } .no { color: #f6adad; }
.columns { display: grid; grid-template-columns: repeat(auto-fit,minmax(280px,1fr)); gap: 14px; }
footer { color: var(--muted); font-size: 12px; border-top: 1px solid var(--line); padding-top: 18px; margin-top: 35px; }
</style>
</head>
<body>
<header>
  <h1>Cyber Range Anomaly Detection</h1>
  <p>Autoencoder · Isolation Forest · Consensus fusion · Benchmark evaluation</p>
</header>
<main>
<section>
  <h2>Phase 4 — Core detector evaluation</h2>
  <p class="note">Metrics are calculated from the saved Phase 4 results. Attack records are positive cases; benign records are negative cases.</p>
  {% if phase4_rows %}
  <div class="table-wrap"><table>
    <thead><tr>
      <th>Detector</th><th>Records</th><th>TP</th><th>TN</th><th>FP</th><th>FN</th>
      <th>Precision</th><th>Recall</th><th>F1</th><th>FPR</th><th>Accuracy</th>
    </tr></thead>
    <tbody>
    {% for r in phase4_rows %}
      <tr>
        <td>{{ r.name }}</td><td>{{ r.records }}</td><td>{{ r.tp }}</td>
        <td>{{ r.tn }}</td><td>{{ r.fp }}</td><td>{{ r.fn }}</td>
        <td>{{ r.precision }}</td><td>{{ r.recall }}</td><td>{{ r.f1 }}</td>
        <td>{{ r.fpr }}</td><td>{{ r.accuracy }}</td>
      </tr>
    {% endfor %}
    </tbody>
  </table></div>
  {% else %}<p>Phase 4 results file not found.</p>{% endif %}
</section>

<section>
  <h2>Phase 6 — Scenario evaluation</h2>
  <p class="note">Flag counts and rates are shown as recorded in the consolidated scenario summary. Scenario ground-truth limitations remain relevant when interpreting these rates.</p>
  {% if scenarios %}
  <div class="table-wrap"><table>
    <thead><tr><th>Scenario</th><th>Flows</th><th>IF flagged</th><th>AE flagged</th><th>Hybrid AND</th><th>Hybrid OR</th><th>Interpretation</th></tr></thead>
    <tbody>{% for r in scenarios %}
      <tr>
        <td>{{ r.scenario }}</td><td>{{ r.flows }}</td>
        <td>{{ r.if_flagged }} ({{ r.if_flag_rate_pct }}%)</td>
        <td>{{ r.ae_flagged }} ({{ r.ae_flag_rate_pct }}%)</td>
        <td>{{ r.hybrid_and_flagged }} ({{ r.hybrid_and_flag_rate_pct }}%)</td>
        <td>{{ r.hybrid_or_flagged }} ({{ r.hybrid_or_flag_rate_pct }}%)</td>
        <td>{{ r.interpretation }}</td>
      </tr>
    {% endfor %}</tbody>
  </table></div>
  {% else %}<p>Phase 6 summary file not found.</p>{% endif %}
</section>

<section>
  <h2>Phase 7 — Controlled SSH remote-access test</h2>
  {% if phase7 %}
  <div class="cards">
    <div class="card"><div class="label">Destination port</div><div class="value">{{ phase7.destination_port }}</div></div>
    <div class="card"><div class="label">Isolation Forest</div><div class="value {{ 'yes' if phase7.if_pred else 'no' }}">{{ 'Flagged' if phase7.if_pred else 'Not flagged' }}</div></div>
    <div class="card"><div class="label">Autoencoder</div><div class="value {{ 'yes' if phase7.ae_pred else 'no' }}">{{ 'Flagged' if phase7.ae_pred else 'Not flagged' }}</div></div>
    <div class="card"><div class="label">Hybrid AND</div><div class="value {{ 'yes' if phase7.hybrid_and_pred else 'no' }}">{{ 'Flagged' if phase7.hybrid_and_pred else 'Not flagged' }}</div></div>
  </div>
  <p class="note">This is one observed SSH remote-access flow, not a general estimate of lateral-movement detection performance.</p>
  {% else %}<p>Phase 7 prediction file not found.</p>{% endif %}
</section>

<section>
  <h2>Phase 8 — UNSW-NB15 benchmark</h2>
  <p class="note">This is a separate model trained on UNSW-NB15's native features. Its results are not directly interchangeable with the cyber-range detector results above.</p>
  {% if unsw %}
  <div class="cards">
    <div class="card"><div class="label">Test records</div><div class="value">{{ "{:,}".format(unsw.test_records) }}</div></div>
    <div class="card"><div class="label">Precision</div><div class="value">{{ "%.2f"|format(unsw.precision * 100) }}%</div></div>
    <div class="card"><div class="label">Detection rate / recall</div><div class="value">{{ "%.2f"|format(unsw.recall_detection_rate * 100) }}%</div></div>
    <div class="card"><div class="label">False-positive rate</div><div class="value">{{ "%.2f"|format(unsw.false_positive_rate * 100) }}%</div></div>
    <div class="card"><div class="label">F1-score</div><div class="value">{{ "%.4f"|format(unsw.f1) }}</div></div>
    <div class="card"><div class="label">ROC-AUC</div><div class="value">{{ "%.4f"|format(unsw.roc_auc) }}</div></div>
  </div>
  <h3 style="margin-top:20px">Detection by attack category</h3>
  {% if categories %}
  <div class="table-wrap"><table>
    <thead><tr><th>Category</th><th>Metric</th><th>Records</th><th>Detected / flagged</th><th>Rate</th></tr></thead>
    <tbody>{% for r in categories %}
      <tr><td>{{ r.attack_category }}</td><td>{{ r.metric.replace('_', ' ') }}</td>
      <td>{{ r.records }}</td><td>{{ r.detected_or_flagged }}</td><td>{{ "%.2f"|format(r.rate_percent) }}%</td></tr>
    {% endfor %}</tbody>
  </table></div>
  {% endif %}
  {% else %}<p>UNSW-NB15 benchmark metrics file not found.</p>{% endif %}
</section>

<footer>
  Read-only results dashboard. Source files are loaded from the project data directory.
  Model training and threshold selection are not performed by this application.
</footer>
</main>
</body>
</html>
"""


@app.route("/")
def index():
    _, phase4_rows = load_phase4()
    return render_template_string(
        TEMPLATE,
        phase4_rows=phase4_rows,
        scenarios=load_scenario_summary(),
        phase7=load_phase7(),
        unsw=load_unsw()[0],
        categories=load_unsw()[1],
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
