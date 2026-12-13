"""Standalone arena results with episode traces and forecast diagnostics."""

from pathlib import Path
import json
from statistics import mean

from .arena import ARMS
from .report import HEADER


def render_arena(report):
    c = report["config"]
    runs = report["runs"]
    steps = runs[0]["search_steps"] + runs[0]["verification_steps"]
    out = [
        HEADER.split("<small>")[0],
        f"""<small>SELF-REPAIR &nbsp; / &nbsp; ARENA</small>
    <h1>Learning to repair<br>under pressure</h1>
    <p>{c["tessellation"]} · {c["repeats"]} paired repeats · {c["episodes"]} episodes ×
    {c["depth"]} edits · {steps:,} exact grid updates per run</p>
    <h2>Unseen conditions</h2><p>Each run selects one rule using fixed training challenges.
    Recovery requires exact agreement for the final five steps. Invalid trials count as misses.
    Figures are means across repeats.</p>
    <section><table><tr><th>Designer</th><th>Recovery</th><th>Worst condition</th>
    <th>Valid trials</th><th>Residual quality</th></tr>""",
    ]
    for arm in ARMS:
        items = [r["verified"] for r in runs if r["arm"] == arm]
        out.append(
            f"<tr><td>{arm}</td>"
            + "".join(
                f"<td>{mean(v[k] for v in items):.2%}</td>"
                for k in ("recovery", "worst", "coverage", "quality")
            )
            + "</tr>"
        )
    out.append("""</table></section><h2>Can the model forecast damage?</h2>
    <p>Mean absolute errors across all rollout steps on valid verification trials.
    Each pair compares learned dynamics with holding the initial value constant.
    Lower is better. Expand a run below for its attack history.</p>
    <section><table><tr><th>Run</th><th>Training transitions</th><th>Valid trials</th>
    <th>Cell disagreement</th><th>Density gap</th></tr>""")
    for r in runs:
        a = r["audit"]
        if a:
            out.append(f"""<tr><td>{r["repeat"] + 1} · {r["arm"]}</td>
                <td>{r["transitions"]:,}</td><td>{a["valid_trials"]}</td>""")
            for i in range(2):
                out.append(
                    f"<td>{a['mae'][i]:.3f} / {a['persistence_mae'][i]:.3f}</td>"
                )
            out.append("</tr>")
    out.append("""</table></section><p>Runs without a trained model or valid test trials are omitted.</p>
    <h2>Rule edits and damage</h2><p>Each row follows one edit. The attack probability is recorded before
    the challenge. Return includes future rewards within the episode, except for the immediate arm.
    <a href="arena.json">Open complete JSON</a></p>""")
    for r in runs:
        v = r["verified"]
        out.append(f"""<details><summary>Run {r["repeat"] + 1} · {r["arm"]} &nbsp; / &nbsp;
            {v["rule"]} · {v["recovery"]:.2%} recovered</summary>
            <section><table><tr><th>Episode.edit</th><th>Rule</th><th>Attack</th>
            <th>Probability</th><th>Harm</th><th>Reward</th><th>Return</th></tr>""")
        for row in r["history"]:
            p = row["attack_probs"][report["attacks"].index(row["attack"])]
            out.append(f"""<tr><td>{row["episode"] + 1}.{row["step"] + 1}</td>
                <td>{row["rule"]}</td><td>{row["attack"]}</td><td>{p:.1%}</td>
                <td>{row["attack_reward"]:.3f}</td><td>{row["reward"]:.3f}</td>
                <td>{row["return"]:.3f}</td></tr>""")
        out.append("</table></section></details>")
    return "".join(out) + "</body></html>"


def save_arena(report: dict, directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "arena.json").write_text(
        json.dumps(report, allow_nan=False), encoding="utf-8"
    )
    (directory / "index.html").write_text(render_arena(report), encoding="utf-8")
