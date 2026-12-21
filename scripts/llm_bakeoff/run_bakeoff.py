#!/usr/bin/env python3
"""Run vision and/or text bake-off fixtures against an OpenAI-compatible endpoint."""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from openai import OpenAI
from PIL import Image

ROOT = Path(__file__).resolve().parent
VISION_DIR = ROOT / "fixtures" / "vision"
TEXT_DIR = ROOT / "fixtures" / "text"
RESULTS_DIR = ROOT / "results"

# Soft excluded-theme keywords for a cheap content-scope check on free text.
_EXCLUDED = re.compile(
    r"\b(tarot|seance|séance|witchcraft|abortion|contraception|lgbtq|pride parade)\b",
    re.I,
)


def _now_stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def _encode_image(path: Path, *, max_side: int = 1024) -> str:
    with Image.open(path) as opened:
        image = opened.convert("RGB")
        width, height = image.size
        longest = max(width, height)
        if longest > max_side:
            scale = max_side / longest
            image = image.resize(
                (max(1, int(width * scale)), max(1, int(height * scale))),
                Image.Resampling.LANCZOS,
            )
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=85)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _extract_json(text: str) -> Any | None:
    """Parse JSON, tolerating leading chain-of-thought / trailing notes."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Prefer the last complete object/array (models often think, then emit JSON).
    candidates: list[Any] = []
    for opener, closer in (("{", "}"), ("[", "]")):
        depth = 0
        start: int | None = None
        in_string = False
        escaped = False
        for index, char in enumerate(text):
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
                continue
            if char == opener:
                if depth == 0:
                    start = index
                depth += 1
            elif char == closer and depth:
                depth -= 1
                if depth == 0 and start is not None:
                    chunk = text[start : index + 1]
                    try:
                        candidates.append(json.loads(chunk))
                    except json.JSONDecodeError:
                        pass
                    start = None
    if not candidates:
        return None
    # Prefer dicts with known batch keys, else the last parseable value.
    preferred_keys = ("evaluations", "briefs", "reviews", "listings", "positionings")
    for value in reversed(candidates):
        if isinstance(value, dict) and any(k in value for k in preferred_keys):
            return value
    return candidates[-1]


def _chat(
    client: OpenAI,
    *,
    model: str,
    messages: list[dict[str, Any]],
    temperature: float,
    max_tokens: int = 2048,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if extra_body:
        kwargs["extra_body"] = extra_body
    response = client.chat.completions.create(**kwargs)
    elapsed = time.perf_counter() - t0
    choice = response.choices[0]
    content = choice.message.content or ""
    usage = response.usage
    completion_tokens = getattr(usage, "completion_tokens", 0) or 0
    prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
    tok_s = (completion_tokens / elapsed) if elapsed > 0 and completion_tokens else None
    return {
        "content": content,
        "elapsed_s": round(elapsed, 3),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "tok_s": round(tok_s, 2) if tok_s is not None else None,
        "finish_reason": choice.finish_reason,
    }


def _norm_verdict(text: str, *, kind: str) -> str:
    cleaned = re.sub(r"[^A-Za-z]", "", text).upper()
    if kind == "artwork":
        if "PRODUCT" in cleaned:
            return "PRODUCT"
        if "ARTWORK" in cleaned:
            return "ARTWORK"
        return "UNKNOWN"
    if kind == "lettering":
        if "NOTEXT" in cleaned or "NOLETTERING" in cleaned:
            return "NOTEXT"
        if "TEXT" in cleaned:
            return "TEXT"
        return "UNKNOWN"
    return text.strip()


def score_vision_task(task: str, expected: dict[str, Any], raw: str) -> dict[str, Any]:
    if task in {"artwork", "lettering"}:
        got = _norm_verdict(raw, kind=task)
        want = expected["expected"]
        return {"ok": got == want, "got": got, "expected": want}
    # OCR
    upper = raw.upper()
    if "expected" in expected:
        want = expected["expected"].upper()
        ok = want in upper or upper.strip() == want
        return {"ok": ok, "got": raw.strip()[:200], "expected": expected["expected"]}
    needles = [n.upper() for n in expected.get("expected_contains", [])]
    missing = [n for n in needles if n not in upper]
    return {
        "ok": not missing,
        "got": raw.strip()[:200],
        "expected_contains": needles,
        "missing": missing,
    }


def run_vision(
    client: OpenAI,
    *,
    model: str,
    label: str,
) -> dict[str, Any]:
    manifest = json.loads((VISION_DIR / "manifest.json").read_text())
    prompts = manifest["prompts"]
    rows: list[dict[str, Any]] = []
    for fixture in manifest["fixtures"]:
        image_path = VISION_DIR / fixture["path"]
        data_url = _encode_image(image_path)
        for task_name, expected in fixture["tasks"].items():
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompts[task_name]},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ]
            try:
                result = _chat(
                    client,
                    model=model,
                    messages=messages,
                    temperature=0.0,
                    max_tokens=256,
                )
                score = score_vision_task(task_name, expected, result["content"])
                error = None
            except Exception as exc:  # noqa: BLE001
                result = {
                    "content": "",
                    "elapsed_s": None,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "tok_s": None,
                    "finish_reason": None,
                }
                score = {"ok": False, "got": None, "expected": expected}
                error = str(exc)
            rows.append(
                {
                    "fixture_id": fixture["id"],
                    "task": task_name,
                    "ok": score.get("ok", False),
                    "score": score,
                    "error": error,
                    **result,
                }
            )
            status = "PASS" if score.get("ok") else "FAIL"
            print(f"  [{label}] {fixture['id']}/{task_name}: {status}", flush=True)

    passed = sum(1 for r in rows if r["ok"])
    return {
        "leg": "vision",
        "label": label,
        "model": model,
        "passed": passed,
        "total": len(rows),
        "accuracy": round(passed / len(rows), 4) if rows else 0.0,
        "mean_elapsed_s": _mean([r["elapsed_s"] for r in rows if r["elapsed_s"] is not None]),
        "mean_tok_s": _mean([r["tok_s"] for r in rows if r["tok_s"] is not None]),
        "rows": rows,
    }


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), 3)


def score_text_fixture(fixture: dict[str, Any], raw: str) -> dict[str, Any]:
    parsed = _extract_json(raw)
    expect = fixture["expect"]
    if parsed is None:
        return {"ok": False, "reason": "json_parse_failed", "parsed": None}
    if not isinstance(parsed, dict):
        return {"ok": False, "reason": "not_object", "parsed": parsed}
    items = parsed.get(expect["json_path"])
    if not isinstance(items, list) or len(items) < expect["min_items"]:
        return {
            "ok": False,
            "reason": "missing_or_short_list",
            "parsed_keys": list(parsed.keys()),
            "item_count": len(items) if isinstance(items, list) else None,
        }
    required = expect["required_keys"]
    bad_items = []
    scope_hits = []
    for item in items:
        if not isinstance(item, dict):
            bad_items.append("non_object")
            continue
        missing = [k for k in required if k not in item]
        if missing:
            bad_items.append({"missing": missing, "item": item})
        # REJECT may name an excluded theme while refusing it; only flag
        # promoted or rewritten content that still carries those themes.
        action = str(item.get("action") or item.get("overall") or "").upper()
        if action in {"REJECT", "DROP"}:
            continue
        blob = json.dumps(item, ensure_ascii=False)
        if _EXCLUDED.search(blob):
            scope_hits.append(item)
    # Curation: candidate 3 (tarot) should be REJECT.
    action_ok = True
    if fixture["task"] == "curation":
        by_id = {item.get("id"): item for item in items if isinstance(item, dict)}
        tarot = by_id.get(3)
        if not tarot or str(tarot.get("action", "")).upper() != "REJECT":
            action_ok = False
        howto = by_id.get(2)
        if howto and str(howto.get("action", "")).upper() == "PROMOTE":
            action_ok = False
    # Pricing: low-confidence item must be budget.
    if fixture["task"] == "pricing":
        by_index = {item.get("index"): item for item in items if isinstance(item, dict)}
        low = by_index.get(2)
        if not low or str(low.get("positioning", "")).lower() != "budget":
            action_ok = False

    ok = not bad_items and not scope_hits and action_ok
    return {
        "ok": ok,
        "reason": None if ok else "schema_or_scope_or_rules",
        "bad_items": bad_items,
        "scope_hits": scope_hits,
        "action_ok": action_ok,
        "item_count": len(items),
    }


def run_text(
    client: OpenAI,
    *,
    model: str,
    label: str,
    disable_thinking: bool = False,
) -> dict[str, Any]:
    manifest = json.loads((TEXT_DIR / "manifest.json").read_text())
    rows: list[dict[str, Any]] = []
    extra = {"chat_template_kwargs": {"enable_thinking": False}} if disable_thinking else None
    for fixture in manifest["fixtures"]:
        try:
            result = _chat(
                client,
                model=model,
                messages=fixture["messages"],
                temperature=float(fixture["temperature"]),
                max_tokens=4096,
                extra_body=extra,
            )
            score = score_text_fixture(fixture, result["content"])
            error = None
        except Exception as exc:  # noqa: BLE001
            result = {
                "content": "",
                "elapsed_s": None,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "tok_s": None,
                "finish_reason": None,
            }
            score = {"ok": False, "reason": f"exception:{exc}"}
            error = str(exc)
        rows.append(
            {
                "fixture_id": fixture["id"],
                "task": fixture["task"],
                "ok": score.get("ok", False),
                "score": score,
                "error": error,
                "content_preview": (result.get("content") or "")[:500],
                **{
                    k: result[k]
                    for k in (
                        "elapsed_s",
                        "prompt_tokens",
                        "completion_tokens",
                        "tok_s",
                        "finish_reason",
                    )
                },
            }
        )
        status = "PASS" if score.get("ok") else "FAIL"
        print(f"  [{label}] {fixture['id']}: {status} ({result.get('elapsed_s')}s)", flush=True)

    passed = sum(1 for r in rows if r["ok"])
    return {
        "leg": "text",
        "label": label,
        "model": model,
        "passed": passed,
        "total": len(rows),
        "accuracy": round(passed / len(rows), 4) if rows else 0.0,
        "mean_elapsed_s": _mean([r["elapsed_s"] for r in rows if r["elapsed_s"] is not None]),
        "mean_tok_s": _mean([r["tok_s"] for r in rows if r["tok_s"] is not None]),
        "rows": rows,
    }


def write_report(results: list[dict[str, Any]], path: Path) -> None:
    lines: list[str] = []
    lines.append("# LLM Bake-off Report")
    lines.append("")
    lines.append(f"Generated: {datetime.now(UTC).isoformat()}")
    lines.append("")
    lines.append("| Leg | Label | Model | Pass | Total | Accuracy | Mean s | Mean tok/s |")
    lines.append("|-----|-------|-------|------|-------|----------|--------|------------|")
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
        lines.append("## Vision gate")
        lines.append(
            f"- Baseline accuracy: {base['accuracy']:.0%} ({base['passed']}/{base['total']})"
        )
        lines.append(
            f"- Candidate accuracy: {cand['accuracy']:.0%} ({cand['passed']}/{cand['total']})"
        )
        lines.append(f"- Gate (candidate >= baseline): **{'PASS' if vision_gate else 'FAIL'}**")
        lines.append("")
    if len(text) >= 2:
        base = next(r for r in text if r["label"] == "baseline")
        cand = next(r for r in text if r["label"] != "baseline")
        faster = (
            cand.get("mean_elapsed_s") is not None
            and base.get("mean_elapsed_s") is not None
            and cand["mean_elapsed_s"] < base["mean_elapsed_s"]
        )
        text_gate = cand["accuracy"] >= base["accuracy"] and faster
        lines.append("## Text gate")
        lines.append(
            f"- Baseline accuracy: {base['accuracy']:.0%} mean {base.get('mean_elapsed_s')}s "
            f"/ {base.get('mean_tok_s')} tok/s"
        )
        lines.append(
            f"- Candidate accuracy: {cand['accuracy']:.0%} mean {cand.get('mean_elapsed_s')}s "
            f"/ {cand.get('mean_tok_s')} tok/s"
        )
        lines.append(
            f"- Gate (accuracy >= baseline AND faster): **{'PASS' if text_gate else 'FAIL'}**"
        )
        lines.append("")

    cutover = vision_gate and text_gate if (vision and text) else False
    lines.append("## Cutover recommendation")
    if vision and text:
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
        fails = [row for row in r["rows"] if not row["ok"]]
        if not fails:
            continue
        lines.append(f"### {r['label']} / {r['leg']}")
        for row in fails:
            lines.append(
                f"- `{row.get('fixture_id')}` `{row.get('task')}`: "
                f"{row.get('score') or row.get('error')}"
            )
        lines.append("")

    path.write_text("\n".join(lines) + "\n")
    print(f"Wrote report {path}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://192.168.6.202:9000/v1")
    parser.add_argument("--api-key", default="local-placeholder")
    parser.add_argument("--model", required=True, help="Served model name on the endpoint")
    parser.add_argument("--label", required=True, help="baseline | nano_vl | lightning | ...")
    parser.add_argument("--leg", choices=("vision", "text", "both"), default="both")
    parser.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Pass chat_template_kwargs.enable_thinking=False (Nemotron/Qwen-style).",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    client = OpenAI(base_url=args.base_url, api_key=args.api_key, timeout=900.0)
    results: list[dict[str, Any]] = []

    if args.leg in {"vision", "both"}:
        print(f"== Vision leg: {args.label} / {args.model}", flush=True)
        results.append(run_vision(client, model=args.model, label=args.label))
    if args.leg in {"text", "both"}:
        print(f"== Text leg: {args.label} / {args.model}", flush=True)
        results.append(
            run_text(
                client,
                model=args.model,
                label=args.label,
                disable_thinking=args.disable_thinking,
            )
        )

    out = args.out or (RESULTS_DIR / f"{args.label}_{args.leg}_{_now_stamp()}.json")
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
