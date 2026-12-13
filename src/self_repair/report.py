"""Offline study report. Only generated labels and numeric data enter the markup."""

import json
from pathlib import Path
from statistics import mean, pstdev

from .study import METHODS

HEADER = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Self-Repair | Verification report</title>
<style>
*{box-sizing:border-box} body{background:#f5f5ef;color:#173832;margin:5vw auto;
width:min(1100px,92vw);font:16px/1.5 system-ui}
h1{font:normal clamp(38px,6vw,76px)/1.05 Georgia;margin:.3em 0;letter-spacing:-.04em}
h2{margin-top:2em}small,summary,b,th{font:600 13px/1.6 monospace}
small{color:#006654;letter-spacing:.09em}p{max-width:75ch}
section{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap}
td,th{text-align:right;padding:12px;border-bottom:1px solid #ccd8d0;font-variant-numeric:tabular-nums}
th:first-child,td:first-child{text-align:left}th{background:#173832;color:white}
details{background:white;margin:6px 0;padding:14px}summary{cursor:pointer}
summary:hover{color:#007562}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:6px}
span{padding:8px;font:12px monospace;display:flex;justify-content:space-between;align-items:center}
a{color:#006654}svg{width:100px;vertical-align:middle}
</style><body><small>SELF-REPAIR &nbsp; / &nbsp; EXPERIMENT 01</small>
<h1>Does repair survive<br>unseen damage?</h1>"""


def curve(runs):
    histories = [r["history"] for r in runs]
    best = [0.0] * len(runs)
    points = []
    for i, rows in enumerate(zip(*histories)):
        best = [max(b, r["score"]) for b, r in zip(best, rows)]
        points.append(
            f"{100 * i / (len(histories[0]) - 1):.2f},{31 - 30 * mean(best):.2f}"
        )
    return f'<svg viewBox="0 0 100 32" aria-label="Mean best training score"><polyline fill="none" stroke="#00856a" stroke-width="2" points="{" ".join(points)}"/></svg>'


def render(report):
    c = report["config"]
    runs = report["runs"]
    steps = runs[0]["search_steps"] + runs[0]["verification_steps"]
    out = [
        HEADER,
        f"""<p>{c["tessellation"]} · {c["repeats"]} paired repeats ·
    {c["budget"]} rules screened and {c["finalists"]} verified per method per repeat ·
    {steps:,} grid updates per run including verification.</p>
    <h2>Held-out recovery</h2>
    <p>Each finalist must match the reference for the last five steps.
    Invalid trials count as misses. The spread is the standard deviation across repeat means.
    Curves show best training score averaged across repeats on a 0–1 scale.</p>
    <section><table><tr><th>Method</th><th>Training</th><th>Recovery ± SD</th>
    <th>Mean worst</th><th>Coverage</th><th>Confirmed</th><th>Search time</th></tr>""",
    ]
    for method in METHODS:
        group = [r for r in runs if r["method"] == method]
        items = [v for r in group for v in r["verified"]]
        rates = [mean(v["recovery"] for v in r["verified"]) for r in group]
        out.append(f"""<tr><td>{method}</td><td>{curve(group)}</td>
            <td>{mean(rates):.1%} ± {pstdev(rates):.1%}</td>
            <td>{mean(v["worst"] for v in items):.1%}</td>
            <td>{mean(v["coverage"] for v in items):.1%}</td>
            <td>{sum(v["confirmed"] for v in items)} / {len(items)}</td>
            <td>{mean(r["search_seconds"] for r in group):.2f} s</td></tr>""")
    out.append("""</table></section><p>Confirmation requires ≥80% overall and ≥50% in every condition.
    Counts include repeated selections. Search time excludes verification.</p>
    <h2>Inspect finalists</h2><p>Expand a rule to see all 24 conditions, weakest first.
    Each percentage covers four unseen seeds. <a href="study.json">Open raw trajectories</a></p>""")
    for r in runs:
        for rank, v in enumerate(r["verified"], 1):
            out.append(f"""<details><summary>Run {r["repeat"] + 1} · {r["method"]} #{rank} &nbsp;
                {v["rule"]} &nbsp; / &nbsp; {v["recovery"]:.1%} recovered · {v["worst"]:.0%} worst</summary>
                <p>Training score {v["train_score"]:.3f} → verification score {v["score"]:.3f}
                · {v["coverage"]:.1%} valid</p><div class="grid">""")
            for label, rate in sorted(
                v["conditions"].items(), key=lambda item: item[1]
            ):
                color = (
                    "#fce2d2" if rate < 0.5 else "#ddf2e9" if rate < 1 else "#a6e0c9"
                )
                out.append(
                    f'<span style="background:{color}">{label}<b>{rate:.0%}</b></span>'
                )
            out.append("</div></details>")
    return "".join(out) + "</body></html>"


def save_study(report: dict, directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "study.json").write_text(
        json.dumps(report, allow_nan=False), encoding="utf-8"
    )
    (directory / "index.html").write_text(render(report), encoding="utf-8")
