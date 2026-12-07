#!/usr/bin/env python3
"""Merge per-label bake-off JSON result files into one Markdown report."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    results: list[dict] = []
    for path in args.inputs:
        payload = json.loads(path.read_text())
        if isinstance(payload, list):
            results.extend(payload)
        else:
            results.append(payload)

    lines: list[str] = [
        "# LLM Bake-off Report",
        "",
        f"Generated: {datetime.now(UTC).isoformat()}",
        "",
        "| Leg | Label | Model | Pass | Total | Accuracy | Mean s | Mean tok/s |",
        "|-----|-------|-------|------|-------|----------|--------|------------|",
    ]
    for r in results:
        lines.append(
            f"| {r['leg']} | {r['label']} | `{r['model']}` | {r['passed']} | {r['total']} | "
            f"{r['accuracy']:.0%} | {r.get('mean_elapsed_s')} | {r.get('mean_tok_s')} |"
        )
    lines.append("")

    vision = [r for r in results if r["leg"] == "vision"]
    text = [r for r in results if r["leg"] == "text"]
    vision_gate = False
    text_gate = False

    if len(vision) >= 2:
        base = next(r for r in vision if r["label"] == "baseline")
        cand = next(r for r in vision if r["label"] != "baseline")
        vision_gate = cand["accuracy"] >= base["accuracy"]
        lines += [
            "## Vision gate",
            f"- Baseline: {base['accuracy']:.0%} ({base['passed']}/{base['total']})",
            f"- Candidate ({cand['label']}): {cand['accuracy']:.0%} "
            f"({cand['passed']}/{cand['total']})",
            f"- Gate (candidate >= baseline): **{'PASS' if vision_gate else 'FAIL'}**",
            "",
        ]

    if len(text) >= 2:
        base = next(r for r in text if r["label"] == "baseline")
        cand = next(r for r in text if r["label"] != "baseline")
        faster = (
            cand.get("mean_elapsed_s") is not None
            and base.get("mean_elapsed_s") is not None
            and cand["mean_elapsed_s"] < base["mean_elapsed_s"]
        )
        text_gate = cand["accuracy"] >= base["accuracy"] and bool(faster)
        lines += [
            "## Text gate",
            f"- Baseline: {base['accuracy']:.0%} mean {base.get('mean_elapsed_s')}s / "
            f"{base.get('mean_tok_s')} tok/s",
            f"- Candidate ({cand['label']}): {cand['accuracy']:.0%} mean "
            f"{cand.get('mean_elapsed_s')}s / {cand.get('mean_tok_s')} tok/s",
            f"- Gate (accuracy >= baseline AND faster): **{'PASS' if text_gate else 'FAIL'}**",
            "",
        ]

    lines.append("## Cutover recommendation")
    if vision and text:
        cutover = vision_gate and text_gate
        lines.append(
            "**GO** — both legs clear the gate."
            if cutover
            else "**NO-GO** — do not cut over until both legs pass."
        )
    else:
        lines.append("Incomplete bake-off (need both legs).")
    lines.append("")

    lines.append("## Failures")
    for r in results:
        fails = [row for row in r.get("rows", []) if not row.get("ok")]
        if not fails:
            continue
        lines.append(f"### {r['label']} / {r['leg']}")
        for row in fails:
            lines.append(
                f"- `{row.get('fixture_id')}` `{row.get('task')}`: "
                f"{row.get('score') or row.get('error')}"
            )
        lines.append("")

    args.out.write_text("\n".join(lines) + "\n")
    print(args.out)


if __name__ == "__main__":
    main()
