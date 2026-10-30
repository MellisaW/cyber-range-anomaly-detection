from pathlib import Path
import json
import math

import pandas as pd
from flask import Flask, jsonify, render_template_string

app = Flask(__name__)
ROOT = Path(__file__).resolve().parents[1] if Path(__file__).parent.name == "dashboard" else Path(__file__).resolve().parent


# ---------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------
def read_csv(relative_path):
    path = ROOT / relative_path
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except (pd.errors.ParserError, UnicodeDecodeError, OSError) as exc:
        app.logger.warning("Could not read CSV %s: %s", path, exc)
        return None


def read_json(relative_path):
    path = ROOT / relative_path
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        app.logger.warning("Could not read JSON %s: %s", path, exc)
        return None


def as_bool(value):
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    if isinstance(value, (int, float)):
        return value != 0
    return str(value).strip().lower() in {"true", "1", "yes", "attack", "anomaly", "flagged"}


def is_attack(label):
    return str(label).strip().lower() not in {"benign", "normal", "0", "false", "none", "nan", ""}


def pct(value):
    return f"{value * 100:.2f}%"


def fmt_number(value, digits=5):
    try:
        number = float(value)
        return f"{number:.{digits}f}" if math.isfinite(number) else "—"
    except (TypeError, ValueError):
        return "—"


def calculate_metrics(df, label_col, prediction_col):
    if df is None or df.empty or label_col not in df.columns or prediction_col not in df.columns:
        return None
    actual = df[label_col].map(is_attack)
    predicted = df[prediction_col].map(as_bool)
    tp = int((actual & predicted).sum())
    tn = int((~actual & ~predicted).sum())
    fp = int((~actual & predicted).sum())
    fn = int((actual & ~predicted).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    accuracy = (tp + tn) / len(df)
    return {"records": len(df), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "precision": precision, "recall": recall, "f1": f1, "fpr": fpr, "accuracy": accuracy}


# ---------------------------------------------------------------------
# Saved-result loaders. These functions never train or alter models.
# ---------------------------------------------------------------------
def load_phase4():
    df = read_csv("data/processed/hybrid_phase4_results.csv")
    if df is None or df.empty:
        return [], None
    columns = [
        ("Isolation Forest", "if_pred"),
        ("Autoencoder", "ae_pred"),
        ("Hybrid consensus (AND)", "and_pred"),
        ("Hybrid detection (OR)", "or_pred"),
    ]
    rows = []
    for name, col in columns:
        metrics = calculate_metrics(df, "label", col)
        if metrics:
            rows.append({
                "name": name, **metrics,
                "precision_pct": pct(metrics["precision"]),
                "recall_pct": pct(metrics["recall"]),
                "fpr_pct": pct(metrics["fpr"]),
                "accuracy_pct": pct(metrics["accuracy"]),
                "f1_text": f'{metrics["f1"]:.4f}',
            })
    return rows, {"records": len(df), "source": "hybrid_phase4_results.csv"}


def load_scenarios():
    folder = ROOT / "data/processed/scenarios"
    paths = list(folder.glob("*_predictions.csv")) if folder.exists() else []
    port_scan = ROOT / "data/processed/port_scan_01_predictions.csv"
    if port_scan.exists():
        paths.append(port_scan)

    summary, seen = [], set()
    for path in sorted(paths, key=lambda p: p.name.lower()):
        if path.resolve() in seen:
            continue
        seen.add(path.resolve())
        try:
            df = pd.read_csv(path)
        except (pd.errors.ParserError, UnicodeDecodeError, OSError):
            continue
        if df.empty:
            continue
        name = path.name.replace("_predictions.csv", "")
        pred_cols = {
            "if": "if_pred", "ae": "ae_pred",
            "and": "hybrid_and_pred" if "hybrid_and_pred" in df.columns else "and_pred",
            "or": "hybrid_or_pred" if "hybrid_or_pred" in df.columns else "or_pred",
        }
        values = {}
        for model, col in pred_cols.items():
            values[model] = int(df[col].map(as_bool).sum()) if col in df.columns else None
        n = len(df)
        summary.append({
            "scenario": name.replace("_", " "), "flows": n,
            "if_flagged": values["if"], "ae_flagged": values["ae"],
            "and_flagged": values["and"], "or_flagged": values["or"],
            "if_rate": pct(values["if"] / n) if values["if"] is not None else "—",
            "ae_rate": pct(values["ae"] / n) if values["ae"] is not None else "—",
            "and_rate": pct(values["and"] / n) if values["and"] is not None else "—",
            "or_rate": pct(values["or"] / n) if values["or"] is not None else "—",
            "source": str(path.relative_to(ROOT)),
            "is_port_scan": "port_scan" in name.lower(),
        })
    return summary


def load_port_scan():
    df = read_csv("data/processed/port_scan_01_predictions.csv")
    if df is None or df.empty:
        return {"records": 0, "rows": [], "stats": None}

    pred_cols = ["if_pred", "ae_pred", "hybrid_and_pred", "hybrid_or_pred"]
    for col in pred_cols:
        if col in df.columns:
            df[col] = df[col].map(as_bool)

    port_col = "id.resp_p" if "id.resp_p" in df.columns else None
    stats = {
        "records": len(df),
        "if_flagged": int(df["if_pred"].sum()) if "if_pred" in df else 0,
        "ae_flagged": int(df["ae_pred"].sum()) if "ae_pred" in df else 0,
        "and_flagged": int(df["hybrid_and_pred"].sum()) if "hybrid_and_pred" in df else 0,
        "or_flagged": int(df["hybrid_or_pred"].sum()) if "hybrid_or_pred" in df else 0,
        "unique_ports": int(df[port_col].nunique()) if port_col else 0,
    }

    # Initial display: every unflagged record plus a representative flagged sample.
    hybrid = df["hybrid_and_pred"] if "hybrid_and_pred" in df else pd.Series(False, index=df.index)
    view = pd.concat([df.loc[~hybrid].head(10), df.loc[hybrid].head(40)]).drop_duplicates().sort_index()
    rows = []
    for _, row in view.iterrows():
        item = {}
        for col in ["id.resp_p", "if_score", "if_pred", "ae_error", "ae_pred", "hybrid_and_pred"]:
            if col not in df.columns:
                continue
            value = row[col]
            if col.endswith("_pred"):
                item[col] = as_bool(value)
            elif col == "id.resp_p":
                item[col] = int(value) if pd.notna(value) else "—"
            elif col in {"if_score", "ae_error"}:
                item[col] = fmt_number(value, 6)
            else:
                item[col] = str(value)
        rows.append(item)
    return {"records": len(df), "rows": rows, "stats": stats}


def load_phase7():
    df = read_csv("data/processed/phase7_lateral_movement/ssh_remote_access_predictions.csv")
    if df is None or df.empty:
        return None
    row = df.iloc[0].to_dict()
    for key in ("if_pred", "ae_pred", "hybrid_and_pred", "hybrid_or_pred"):
        row[key] = as_bool(row.get(key, False))
    return row


def load_unsw():
    metrics = read_json("data/processed/unsw_nb15/unsw_nb15_benchmark_metrics.json")
    categories = read_csv("data/processed/unsw_nb15/unsw_nb15_attack_category_metrics.csv")
    return metrics, categories.to_dict(orient="records") if categories is not None else []


def dashboard_data():
    phase4_rows, phase4_meta = load_phase4()
    scenarios = load_scenarios()
    port_scan = load_port_scan()
    unsw_metrics, unsw_categories = load_unsw()
    return {
        "phase4_rows": phase4_rows, "phase4_meta": phase4_meta,
        "scenarios": scenarios, "port_scan": port_scan,
        "phase7": load_phase7(), "unsw_metrics": unsw_metrics,
        "unsw_categories": unsw_categories,
        "summary": {
            "phase4_records": phase4_meta["records"] if phase4_meta else 0,
            "scenario_count": len(scenarios),
            "port_scan_records": port_scan["records"],
            "port_scan_flagged": port_scan["stats"]["and_flagged"] if port_scan["stats"] else 0,
        },
    }


TEMPLATE = r'''<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="theme-color" content="#0b1220"><title>NIDS | Cyber Range </title>
<style>
:root{--bg:#0b1220;--side:#0e1728;--panel:#111e31;--line:#263852;--text:#edf4ff;--muted:#91a4bd;--blue:#58a6ff;--cyan:#51d5df;--green:#3dd598;--amber:#f6bd60;--red:#ff6b7a;--purple:#b6a0ff}
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.5 Inter,system-ui,-apple-system,"Segoe UI",sans-serif}a{color:inherit;text-decoration:none}
.app{display:grid;grid-template-columns:230px minmax(0,1fr);min-height:100vh}.sidebar{position:sticky;top:0;height:100vh;background:var(--side);border-right:1px solid var(--line);padding:23px 15px;display:flex;flex-direction:column;gap:26px}
.brand{display:flex;align-items:center;gap:11px;padding:0 9px}.brand-mark{width:37px;height:37px;border-radius:11px;background:linear-gradient(145deg,#2478d4,#36c8d2);display:grid;place-items:center;font-size:22px;font-weight:900}.brand-name{font-size:15px;font-weight:800;letter-spacing:.8px}.brand-sub{font-size:10px;color:var(--muted);letter-spacing:1.5px;text-transform:uppercase}.nav-label{font-size:10px;letter-spacing:1.5px;color:#637995;font-weight:800;padding:0 12px;margin-bottom:8px}nav{display:grid;gap:5px}nav a{padding:10px 12px;border-radius:9px;color:#a7b8ce;display:flex;gap:11px;align-items:center;font-size:13px}nav a:hover,nav a.active{background:#172b45;color:white}nav a.active{box-shadow:inset 3px 0 var(--cyan)}.nav-icon{width:20px;text-align:center;color:var(--cyan);font-size:16px}
.side-status{margin-top:auto;border:1px solid var(--line);background:#101f32;border-radius:11px;padding:13px}.status-title{display:flex;align-items:center;gap:8px;font-size:12px;font-weight:700}.dot{display:inline-block;width:7px;height:7px;border-radius:50%;background:var(--green);box-shadow:0 0 10px #3dd59888}.side-status p{margin:7px 0 0;color:var(--muted);font-size:11px}
main{min-width:0;padding:27px clamp(16px,3vw,42px) 35px}.topbar{display:flex;justify-content:space-between;align-items:center;gap:18px;margin-bottom:25px}.eyebrow{color:var(--cyan);font-size:10px;letter-spacing:2px;text-transform:uppercase;font-weight:800}h1{font-size:clamp(24px,3vw,32px);line-height:1.2;margin:4px 0 7px;letter-spacing:-.7px}.subtitle{margin:0;color:var(--muted);font-size:13px}.top-actions{display:flex;gap:8px;flex-wrap:wrap}.tag{border:1px solid var(--line);background:#111e31;color:#b9c9dc;padding:7px 10px;border-radius:8px;font-size:10px;white-space:nowrap}.tag.live{color:var(--green);border-color:#27664f;background:#102a29}
.kpis{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:13px}.kpi,.panel{border:1px solid var(--line);border-radius:13px;background:linear-gradient(150deg,var(--panel),#0f1a2b);box-shadow:0 12px 30px #0002}.kpi{padding:16px 17px;min-width:0}.kpi-head{display:flex;justify-content:space-between;align-items:center;gap:10px;color:var(--muted);font-size:10px;letter-spacing:.4px}.kpi-icon{width:29px;height:29px;border-radius:8px;display:grid;place-items:center;background:#1c3551;color:var(--blue);font-size:16px}.kpi-value{font-size:27px;font-weight:800;letter-spacing:-.7px;margin:9px 0 3px;font-variant-numeric:tabular-nums}.kpi-foot{font-size:10px;color:var(--muted)}
.section{margin:28px 0 0;scroll-margin-top:18px}.section-head{display:flex;justify-content:space-between;align-items:end;gap:14px;margin-bottom:13px}.section-title{margin:0;font-size:16px}.section-desc{color:var(--muted);font-size:11px;margin:4px 0 0}.grid-2{display:grid;grid-template-columns:minmax(0,1.2fr) minmax(280px,.8fr);gap:14px}.panel{padding:17px;min-width:0}.panel-head{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:14px}.panel-title{font-size:13px;font-weight:750;margin:0}.panel-sub{color:var(--muted);font-size:10px;margin-top:3px}.legend{display:flex;gap:12px;flex-wrap:wrap;color:var(--muted);font-size:10px}.legend span{display:flex;align-items:center;gap:5px}.legend i{width:7px;height:7px;border-radius:50%;display:inline-block}.metric-list{display:grid;gap:14px}.metric-row{display:grid;grid-template-columns:135px minmax(45px,1fr) 55px;gap:10px;align-items:center;font-size:11px}.metric-name{color:#cbd8e8}.track{height:8px;background:#1f3046;border-radius:10px;overflow:hidden}.bar{height:100%;border-radius:10px;background:var(--bar,var(--blue))}.metric-value{text-align:right;color:#e7f0fb;font-variant-numeric:tabular-nums;font-size:11px}.insight{background:#102b36;border:1px solid #20505a;padding:12px;border-radius:10px;color:#b9e8ec;font-size:11px;margin-top:15px}
.table-wrap{overflow:auto;border:1px solid var(--line);border-radius:10px}table{width:100%;border-collapse:collapse;min-width:680px}th,td{padding:10px 12px;border-bottom:1px solid #22324a;text-align:left;white-space:nowrap}th{font-size:10px;text-transform:uppercase;letter-spacing:.7px;color:#8299b5;background:#14243a;font-weight:800}td{font-size:11px;color:#d8e4f2}tbody tr:hover{background:#16263b}tbody tr:last-child td{border-bottom:0}.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-variant-numeric:tabular-nums}.pill{display:inline-flex;align-items:center;border-radius:20px;padding:3px 8px;font-size:9px;font-weight:800;border:1px solid transparent}.danger{color:#ff9ca6;background:#381f30;border-color:#673247}.safe{color:#8be8c0;background:#12352f;border-color:#235b4d}.warn{color:#ffd58b;background:#382d1e;border-color:#68502b}.muted{color:var(--muted)}.red{color:var(--red)}.green{color:var(--green)}.cyan{color:var(--cyan)}.blue{color:var(--blue)}.amber{color:var(--amber)}
.model-cards{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}.model-card{background:#101d2f;border:1px solid var(--line);border-radius:11px;padding:14px}.model-name{font-size:10px;color:#aabbd0;letter-spacing:.5px}.model-number{font-size:23px;font-weight:800;margin:7px 0 2px}.model-caption{font-size:10px;color:var(--muted)}.searchbar{display:flex;align-items:center;gap:9px;flex-wrap:wrap;margin-bottom:12px}.searchbar input{background:#0c1727;border:1px solid var(--line);color:var(--text);padding:9px 11px;border-radius:8px;min-width:190px;outline:none}.searchbar input:focus{border-color:var(--blue)}.searchbar .hint{font-size:10px;color:var(--muted);margin-left:auto}.empty{padding:24px;text-align:center;color:var(--muted);font-size:12px}.disclaimer{font-size:10px;color:#8498b2;line-height:1.6;margin-top:10px}.footer{border-top:1px solid var(--line);margin-top:35px;padding-top:15px;color:#7186a2;font-size:10px;display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap}
@media(max-width:1050px){.app{grid-template-columns:190px minmax(0,1fr)}.kpis{grid-template-columns:repeat(2,minmax(0,1fr))}.grid-2{grid-template-columns:1fr}}@media(max-width:680px){.app{display:block}.sidebar{position:relative;height:auto;padding:14px;gap:14px}.sidebar nav{grid-template-columns:repeat(2,minmax(0,1fr))}.nav-label,.side-status{display:none}main{padding:19px 12px}.topbar{align-items:flex-start;flex-direction:column}.kpis{gap:9px}.kpi{padding:12px}.kpi-value{font-size:22px}.model-cards{grid-template-columns:1fr}.metric-row{grid-template-columns:105px minmax(35px,1fr) 50px}.section-head{align-items:flex-start;flex-direction:column}.searchbar .hint{margin-left:0}}
</style></head><body><div class="app">
<aside class="sidebar"><a class="brand" href="#overview"><div class="brand-mark">⌁</div><div><div class="brand-name">NIDS</div><div class="brand-sub">Cyber Range</div></div></a>
<div><div class="nav-label">WORKSPACE</div><nav>
<a class="active" href="#overview"><span class="nav-icon">◈</span>Overview</a><a href="#detectors"><span class="nav-icon">⌁</span>Detector analysis</a><a href="#scenarios"><span class="nav-icon">◎</span>Scenarios</a><a href="#portscan"><span class="nav-icon">⌕</span>Port scan lab</a><a href="#ssh"><span class="nav-icon">⛨</span>Remote access</a><a href="#benchmark"><span class="nav-icon">▦</span>Benchmark</a>
</nav></div><div class="side-status"><div class="status-title"><span class="dot"></span>Dashboard online</div><p>Local saved-result view<br>Model artifacts are not modified.</p></div></aside>
<main><header class="topbar" id="overview"><div><div class="eyebrow">Security monitoring / project workspace</div><h1>Cyber Range Anomaly Detection</h1><p class="subtitle">Autoencoder · Isolation Forest · Consensus fusion · Benchmark evaluation</p></div><div class="top-actions"><span class="tag live"><span class="dot" style="width:6px;height:6px;margin-right:5px"></span>Local data view</span><span class="tag">Read-only analytics</span></div></header>
<section class="kpis"><article class="kpi"><div class="kpi-head">PHASE 4 EVALUATION <span class="kpi-icon">▤</span></div><div class="kpi-value">{{ "{:,}".format(summary.phase4_records) }}</div><div class="kpi-foot">Saved evaluation records</div></article><article class="kpi"><div class="kpi-head">SCENARIOS LOADED <span class="kpi-icon cyan">◎</span></div><div class="kpi-value">{{ summary.scenario_count }}</div><div class="kpi-foot">Prediction files discovered</div></article><article class="kpi"><div class="kpi-head">PORT-SCAN RECORDS <span class="kpi-icon green">⌕</span></div><div class="kpi-value">{{ "{:,}".format(summary.port_scan_records) }}</div><div class="kpi-foot">Zeek connection records scored</div></article><article class="kpi"><div class="kpi-head">HYBRID PORT-SCAN ALERTS <span class="kpi-icon red">⚑</span></div><div class="kpi-value">{{ "{:,}".format(summary.port_scan_flagged) }}</div><div class="kpi-foot">Hybrid AND flagged records</div></article></section>

<section class="section" id="detectors"><div class="section-head"><div><h2 class="section-title">Phase 4 · Core detector evaluation</h2><p class="section-desc">Metrics are calculated from saved Phase 4 labels and predictions.</p></div><span class="tag">hybrid_phase4_results.csv</span></div>
{% if phase4_rows %}<div class="grid-2"><div class="panel"><div class="panel-head"><div><h3 class="panel-title">Model performance comparison</h3><div class="panel-sub">Recall and false-positive rate</div></div></div><div class="legend"><span><i style="background:var(--cyan)"></i>Recall</span><span><i style="background:var(--red)"></i>False-positive rate</span></div><div class="metric-list" style="margin-top:18px">{% for r in phase4_rows %}<div><div class="metric-row"><span class="metric-name">{{ r.name }}</span><div class="track"><div class="bar" style="--bar:var(--cyan);width:{{ (r.recall*100)|round(2) }}%"></div></div><span class="metric-value">{{ r.recall_pct }}</span></div><div class="metric-row" style="margin-top:7px"><span class="metric-name muted">False-positive rate</span><div class="track"><div class="bar" style="--bar:var(--red);width:{{ (r.fpr*100)|round(2) }}%"></div></div><span class="metric-value">{{ r.fpr_pct }}</span></div></div>{% endfor %}</div><div class="insight">A lower false-positive rate alone does not establish better overall detection; interpret results in the context of the dataset and test design.</div></div>
<div class="panel"><div class="panel-head"><div><h3 class="panel-title">Confusion-matrix snapshot</h3><div class="panel-sub">Counts for each saved detector result</div></div></div><div class="table-wrap"><table style="min-width:0"><thead><tr><th>Detector</th><th>TP</th><th>TN</th><th>FP</th><th>FN</th></tr></thead><tbody>{% for r in phase4_rows %}<tr><td>{{ r.name }}</td><td class="green">{{ r.tp }}</td><td>{{ r.tn }}</td><td class="red">{{ r.fp }}</td><td class="amber">{{ r.fn }}</td></tr>{% endfor %}</tbody></table></div><p class="disclaimer">The detailed table includes precision, recall, F1, FPR, and accuracy for the same dataset.</p></div></div>
<div class="panel" style="margin-top:14px"><div class="panel-head"><div><h3 class="panel-title">Detailed detector metrics</h3><div class="panel-sub">{{ phase4_meta.records }} saved records</div></div></div><div class="table-wrap"><table><thead><tr><th>Detector</th><th>Records</th><th>TP</th><th>TN</th><th>FP</th><th>FN</th><th>Precision</th><th>Recall</th><th>F1</th><th>FPR</th><th>Accuracy</th></tr></thead><tbody>{% for r in phase4_rows %}<tr><td>{{ r.name }}</td><td>{{ r.records }}</td><td>{{ r.tp }}</td><td>{{ r.tn }}</td><td class="red">{{ r.fp }}</td><td class="amber">{{ r.fn }}</td><td>{{ r.precision_pct }}</td><td>{{ r.recall_pct }}</td><td>{{ r.f1_text }}</td><td>{{ r.fpr_pct }}</td><td>{{ r.accuracy_pct }}</td></tr>{% endfor %}</tbody></table></div></div>{% else %}<div class="panel empty">Phase 4 results are missing or do not contain the expected columns.</div>{% endif %}</section>

<section class="section" id="scenarios"><div class="section-head"><div><h2 class="section-title">Scenario monitoring</h2><p class="section-desc">Flag counts and rates are shown per prediction file. A flag rate is not accuracy unless ground truth is available.</p></div></div><div class="panel">{% if scenarios %}<div class="table-wrap"><table><thead><tr><th>Scenario</th><th>Flows</th><th>IF flagged</th><th>AE flagged</th><th>Hybrid AND</th><th>Hybrid OR</th><th>Source file</th></tr></thead><tbody>{% for r in scenarios %}<tr><td>{{ r.scenario }} {% if r.is_port_scan %}<span class="pill warn">CURRENT DEMO</span>{% endif %}</td><td class="mono">{{ r.flows }}</td><td>{{ r.if_flagged if r.if_flagged is not none else "—" }} <span class="muted">({{ r.if_rate }})</span></td><td>{{ r.ae_flagged if r.ae_flagged is not none else "—" }} <span class="muted">({{ r.ae_rate }})</span></td><td class="red">{{ r.and_flagged if r.and_flagged is not none else "—" }} <span class="muted">({{ r.and_rate }})</span></td><td>{{ r.or_flagged if r.or_flagged is not none else "—" }} <span class="muted">({{ r.or_rate }})</span></td><td class="mono">{{ r.source }}</td></tr>{% endfor %}</tbody></table></div>{% else %}<div class="empty">No scenario prediction files were found.</div>{% endif %}</div></section>

<section class="section" id="portscan"><div class="section-head"><div><h2 class="section-title">Live demo evidence · Controlled port scan</h2><p class="section-desc">Saved model predictions from the 1,000-record Zeek capture. This dashboard does not initiate scans or rerun models.</p></div><span class="tag">Scenario-level output</span></div>
{% if port_scan.stats %}<div class="model-cards"><div class="model-card"><div class="model-name">ISOLATION FOREST</div><div class="model-number blue">{{ port_scan.stats.if_flagged }}<span class="muted" style="font-size:12px"> / {{ port_scan.records }}</span></div><div class="model-caption">{{ "%.1f"|format(100*port_scan.stats.if_flagged/port_scan.records) }}% flagged</div></div><div class="model-card"><div class="model-name">AUTOENCODER</div><div class="model-number cyan">{{ port_scan.stats.ae_flagged }}<span class="muted" style="font-size:12px"> / {{ port_scan.records }}</span></div><div class="model-caption">{{ "%.1f"|format(100*port_scan.stats.ae_flagged/port_scan.records) }}% flagged</div></div><div class="model-card"><div class="model-name">HYBRID CONSENSUS · AND</div><div class="model-number red">{{ port_scan.stats.and_flagged }}<span class="muted" style="font-size:12px"> / {{ port_scan.records }}</span></div><div class="model-caption">{{ "%.1f"|format(100*port_scan.stats.and_flagged/port_scan.records) }}% flagged</div></div></div>
<div class="panel" style="margin-top:14px"><div class="panel-head"><div><h3 class="panel-title">Connection-level predictions</h3><div class="panel-sub">Search the displayed sample by destination port, score, or decision.</div></div></div><div class="searchbar"><input id="portSearch" type="search" placeholder="Search displayed rows…" oninput="filterTable('portSearch','portTable')"><span class="tag">IF threshold: -0.02493966</span><span class="tag">AE threshold: 0.03580568</span><span class="hint">Saved predictions · read-only</span></div>
{% if port_scan.rows %}<div class="table-wrap"><table id="portTable" style="min-width:760px"><thead><tr><th>Destination port</th><th>IF score</th><th>IF decision</th><th>AE error</th><th>AE decision</th><th>Hybrid AND</th></tr></thead><tbody>{% for r in port_scan.rows %}<tr><td class="mono">{{ r.get('id.resp_p','—') }}</td><td class="mono">{{ r.get('if_score','—') }}</td><td>{% if r.get('if_pred',false) %}<span class="pill danger">FLAGGED</span>{% else %}<span class="pill safe">NORMAL</span>{% endif %}</td><td class="mono">{{ r.get('ae_error','—') }}</td><td>{% if r.get('ae_pred',false) %}<span class="pill danger">FLAGGED</span>{% else %}<span class="pill safe">NORMAL</span>{% endif %}</td><td>{% if r.get('hybrid_and_pred',false) %}<span class="pill danger">ANOMALY</span>{% else %}<span class="pill safe">NOT FLAGGED</span>{% endif %}</td></tr>{% endfor %}</tbody></table></div>{% else %}<div class="empty">Prediction file is present, but expected score or decision columns are missing.</div>{% endif %}
<p class="disclaimer">The file contains {{ port_scan.records }} scored records; the initial table shows all unflagged records plus a sample of flagged records. IF and AE decisions agreed on this run, so AND and OR fusion produced the same result. The 99.7% flag rate is not a general accuracy score or false-positive rate.</p></div>{% else %}<div class="panel empty">Port-scan predictions are not available. Expected: data/processed/port_scan_01_predictions.csv</div>{% endif %}</section>

<section class="section" id="ssh"><div class="section-head"><div><h2 class="section-title">Phase 7 · Controlled remote-access test</h2><p class="section-desc">Single saved SSH remote-access record, if available.</p></div></div>{% if phase7 %}<div class="panel"><div class="model-cards"><div class="model-card"><div class="model-name">ISOLATION FOREST</div><div class="model-number {{ 'red' if phase7.get('if_pred') else 'green' }}">{{ "FLAGGED" if phase7.get('if_pred') else "NOT FLAGGED" }}</div><div class="model-caption">Saved IF decision</div></div><div class="model-card"><div class="model-name">AUTOENCODER</div><div class="model-number {{ 'red' if phase7.get('ae_pred') else 'green' }}">{{ "FLAGGED" if phase7.get('ae_pred') else "NOT FLAGGED" }}</div><div class="model-caption">Saved AE decision</div></div><div class="model-card"><div class="model-name">HYBRID AND</div><div class="model-number {{ 'red' if phase7.get('hybrid_and_pred') else 'green' }}">{{ "FLAGGED" if phase7.get('hybrid_and_pred') else "NOT FLAGGED" }}</div><div class="model-caption">Consensus decision</div></div></div><p class="disclaimer">This controlled record is illustrative and is not a statistically representative evaluation set.</p></div>{% else %}<div class="panel empty">Phase 7 SSH prediction file not found.</div>{% endif %}</section>

<section class="section" id="benchmark"><div class="section-head"><div><h2 class="section-title">Phase 8 · UNSW-NB15 benchmark</h2><p class="section-desc">External benchmark results remain separate from simulated cyber-range results.</p></div></div>{% if unsw_metrics %}<div class="panel"><div class="panel-head"><div><h3 class="panel-title">Saved benchmark metrics</h3><div class="panel-sub">Loaded from the benchmark JSON file</div></div></div><div class="table-wrap"><table style="min-width:400px"><thead><tr><th>Metric</th><th>Value</th></tr></thead><tbody>{% for key,value in unsw_metrics.items() %}<tr><td>{{ key|replace('_',' ')|title }}</td><td class="mono">{{ value }}</td></tr>{% endfor %}</tbody></table></div></div>{% else %}<div class="panel empty">UNSW-NB15 benchmark metrics JSON not found.</div>{% endif %}{% if unsw_categories %}<div class="panel" style="margin-top:14px"><div class="panel-head"><div><h3 class="panel-title">Attack-category breakdown</h3><div class="panel-sub">Saved per-category benchmark output</div></div></div><div class="table-wrap"><table><thead><tr>{% for key in unsw_categories[0].keys() %}<th>{{ key|replace('_',' ')|title }}</th>{% endfor %}</tr></thead><tbody>{% for row in unsw_categories %}<tr>{% for value in row.values() %}<td>{{ value }}</td>{% endfor %}</tr>{% endfor %}</tbody></table></div></div>{% endif %}</section>
<footer class="footer"><span>SENTINEL · Cyber Range Anomaly Detection</span><span>Flask · Local CSV/JSON sources · Read-only dashboard</span></footer>
</main></div><script>function filterTable(inputId,tableId){const input=document.getElementById(inputId),table=document.getElementById(tableId);if(!input||!table)return;const q=input.value.toLowerCase();table.querySelectorAll('tbody tr').forEach(row=>row.style.display=row.innerText.toLowerCase().includes(q)?'':'none');}</script></body></html>'''


@app.route("/")
def index():
    return render_template_string(TEMPLATE, **dashboard_data())


@app.route("/health")
def health():
    data = dashboard_data()
    return jsonify({
        "status": "ok",
        "phase4_records": data["summary"]["phase4_records"],
        "scenario_count": data["summary"]["scenario_count"],
        "port_scan_records": data["summary"]["port_scan_records"],
    })


if __name__ == "__main__":
    # Local-only demo server. Keep the project isolated during the demonstration.
    app.run(host="127.0.0.1", port=5000, debug=True)
