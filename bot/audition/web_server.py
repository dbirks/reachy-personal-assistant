"""Loopback-only FastAPI UI for blinded voice auditions."""

from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, Response


_PUBLIC_SAMPLE_KEYS = ("phrase_id", "text", "blind_id", "blind_label", "filename", "url")
_METRIC_KEYS = (
    "ttfb_ms", "warm_ttfb_ms", "cold_ttfb_ms", "ttfb_warm_ms", "ttfb_cold_ms",
    "first_chunk_ms", "total_ms", "audio_duration_s", "duration_s", "rtf",
    "real_time_factor", "sample_rate", "cancel_stop_latency_ms",
    "cancellation_stop_latency_ms", "cancel_latency_ms", "stop_latency_ms",
)


def _read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _public_sample(sample: dict[str, Any]) -> dict[str, Any]:
    result = {
        key: sample[key]
        for key in _PUBLIC_SAMPLE_KEYS
        if key in sample and key not in ("filename", "url")
    }
    blind = re.sub(r"[^A-Za-z0-9_-]+", "_", str(sample.get("blind_id", "Voice_?"))).strip("_")
    phrase = re.sub(r"[^A-Za-z0-9_-]+", "_", str(sample.get("phrase_id", "sample"))).strip("_")
    filename = str(sample.get("filename", ""))
    if not filename.startswith(blind + "_"):
        filename = f"{blind}_{phrase}.wav"
    result["blind_id"] = str(sample.get("blind_id") or "Voice ?")
    result["blind_label"] = result["blind_id"]
    result["filename"] = filename
    result["url"] = f"/samples/{filename}"
    return result


def _revealed_sample(sample: dict[str, Any]) -> dict[str, Any]:
    result = _public_sample(sample)
    result.update({key: sample[key] for key in _METRIC_KEYS if key in sample})
    result.update(
        {key: sample[key] for key in ("candidate_id", "provider", "model", "voice", "label") if key in sample}
    )
    return result


def _candidate_list(raw: dict[str, Any]) -> list[dict[str, Any]]:
    candidates = raw.get("candidates", [])
    if not isinstance(candidates, list):
        return []
    flat = raw.get("samples", [])
    if not isinstance(flat, list):
        flat = []
    result: list[dict[str, Any]] = []
    for index, candidate in enumerate(candidates):
        if not isinstance(candidate, dict):
            continue
        candidate_id = candidate.get("id")
        blind_id = candidate.get("blind_id") or f"Voice {chr(ord('A') + index)}"
        samples = candidate.get("samples")
        if not isinstance(samples, list):
            samples = [
                sample for sample in flat
                if isinstance(sample, dict)
                and (
                    sample.get("blind_id") in (blind_id, candidate_id)
                    or sample.get("candidate_id") == candidate_id
                )
            ]
        normalized_samples = []
        for sample in samples:
            if not isinstance(sample, dict):
                continue
            item = dict(sample)
            item["blind_id"] = blind_id
            normalized_samples.append(item)
        result.append({**candidate, "blind_id": blind_id, "samples": normalized_samples})
    if not result and flat:
        by_blind: dict[str, list[dict[str, Any]]] = {}
        for sample in flat:
            if isinstance(sample, dict):
                by_blind.setdefault(str(sample.get("blind_id", "Voice ?")), []).append(sample)
        for index, value in enumerate(by_blind.values()):
            blind_id = f"Voice {chr(ord('A') + index)}"
            normalized = [
                {**sample, "blind_id": blind_id, "blind_label": blind_id}
                for sample in value
            ]
            result.append({"blind_id": blind_id, "samples": normalized})
    return result


def _views(raw: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    candidates = _candidate_list(raw)
    raw_flat = raw.get("samples", [])
    phrases = raw.get("phrases", [])
    if not isinstance(phrases, list):
        phrases = []
    blind_candidates = [
        {
            "blind_id": candidate["blind_id"],
            "blind_label": candidate["blind_id"],
            "samples": [_public_sample(s) for s in candidate["samples"] if isinstance(s, dict)],
        }
        for candidate in candidates
    ]
    flat = (
        [s for c in candidates for s in c["samples"]]
        if candidates
        else raw.get("samples", [])
    )
    if not isinstance(flat, list):
        flat = []
    blind = {
        "phrases": [
            {"id": p.get("id", ""), "text": p.get("text", "")}
            for p in phrases if isinstance(p, dict)
        ],
        "candidates": blind_candidates,
        "samples": [_public_sample(s) for s in flat if isinstance(s, dict)],
    }
    revealed_candidates = []
    for candidate in candidates:
        item = {
            key: candidate[key]
            for key in ("id", "provider", "model", "voice", "speed", "label", "blind_id", "blind_label")
            if key in candidate
        }
        item["samples"] = [_revealed_sample(s) for s in candidate["samples"] if isinstance(s, dict)]
        item.update({key: candidate[key] for key in _METRIC_KEYS if key in candidate})
        if isinstance(candidate.get("metrics"), dict):
            safe_metrics = {
                key: value for key, value in candidate["metrics"].items()
                if key in _METRIC_KEYS
            }
            item["metrics"] = safe_metrics
            item.update(safe_metrics)
        revealed_candidates.append(item)
    revealed_flat = raw_flat if isinstance(raw_flat, list) and raw_flat else flat
    revealed = {
        "phrases": blind["phrases"],
        "candidates": revealed_candidates,
        "samples": [_revealed_sample(s) for s in revealed_flat if isinstance(s, dict)],
    }
    return blind, revealed


def _normalise_ratings(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, dict) and isinstance(payload.get("ratings"), list):
        rows = payload["ratings"]
    elif isinstance(payload, list):
        rows = payload
    elif isinstance(payload, dict):
        rows = [payload]
    else:
        raise ValueError("ratings must be an object or a list")
    normalised: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("each rating must be an object")
        phrase_id = row.get("phrase_id", row.get("phrase", ""))
        blind_id = row.get(
            "blind_id", row.get("blind_label", row.get("voice_id", row.get("voice", "")))
        )
        naturalness = row.get("naturalness", row.get("naturalness_rating"))
        rhythm = row.get(
            "conversational_rhythm",
            row.get("rhythm", row.get("conversational_rhythm_rating")),
        )
        if phrase_id is None or blind_id is None or not str(phrase_id).strip() or not str(blind_id).strip():
            raise ValueError("phrase_id and blind_id are required")
        if any(isinstance(value, bool) for value in (naturalness, rhythm)) or any(
            isinstance(value, float) and not value.is_integer()
            for value in (naturalness, rhythm)
        ):
            raise ValueError("ratings must be integers from 1 to 5")
        try:
            naturalness = int(naturalness)
            rhythm = int(rhythm)
        except (TypeError, ValueError) as exc:
            raise ValueError("ratings must be integers from 1 to 5") from exc
        if not 1 <= naturalness <= 5 or not 1 <= rhythm <= 5:
            raise ValueError("ratings must be integers from 1 to 5")
        normalised.append(
            {
                "phrase_id": str(phrase_id),
                "blind_id": str(blind_id),
                "naturalness": naturalness,
                "conversational_rhythm": rhythm,
            }
        )
    return normalised


def _rating_rows(raw: Any) -> list[dict[str, Any]]:
    if isinstance(raw, dict) and isinstance(raw.get("ratings"), list):
        raw = raw["ratings"]
    if not isinstance(raw, list):
        return []
    return [row for row in raw if isinstance(row, dict)]


_INDEX_HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Voice audition</title><style>
body{font:16px system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#202124}
.controls{display:flex;gap:1rem;align-items:center;flex-wrap:wrap;margin-bottom:1.5rem}
.phrase{border:1px solid #ddd;border-radius:.6rem;padding:1rem;margin:1rem 0}
.voice{display:grid;grid-template-columns:10rem 1fr;gap:.5rem;align-items:center;margin:.7rem 0}
audio{width:100%;max-width:35rem}.ratings{display:flex;gap:.3rem;flex-wrap:wrap}
button{cursor:pointer;padding:.35rem .55rem}button.selected{background:#1769aa;color:white}
table{border-collapse:collapse;width:100%;margin-top:1rem}th,td{border-bottom:1px solid #ddd;padding:.4rem;text-align:left}
#status{min-height:1.5rem;color:#555}
</style></head><body><h1>Blinded voice audition</h1>
<div class="controls"><label><input id="blind" type="checkbox" checked> Blinded names</label>
<button id="metrics">Show latency &amp; RTF</button><button id="export">Export ratings</button></div>
<div id="status"></div><main id="app"></main><script>
let manifest={samples:[],phrases:[]},showMetrics=false;const state={};
const app=document.getElementById('app'),status=document.getElementById('status');
function el(tag, text){const node=document.createElement(tag);if(text!==undefined)node.textContent=text;return node}
async function load(){const reveal=!document.getElementById('blind').checked||showMetrics;
 const response=await fetch('/api/manifest'+(reveal?'?reveal=1':''));manifest=await response.json();render()}
function ratingButtons(phrase,voice,kind){const wrap=el('div','');wrap.className='ratings';
 for(let value=1;value<=5;value++){const key=phrase+'|'+voice+'|'+kind;const button=el('button',String(value));
  button.type='button';button.title=kind+' '+value;if((state[key]||0)===value)button.className='selected';
  button.onclick=async()=>{state[key]=value;await save(phrase,voice);render()};wrap.appendChild(button)}return wrap}
async function save(phrase,voice){const natural=state[phrase+'|'+voice+'|naturalness']||1;
 const rhythm=state[phrase+'|'+voice+'|rhythm']||1;await fetch('/api/ratings',{method:'POST',
 headers:{'Content-Type':'application/json'},body:JSON.stringify({ratings:[{phrase_id:phrase,blind_id:voice,
 naturalness:natural,conversational_rhythm:rhythm}]})});status.textContent='Rating saved'}
function metricsTable(){if(!showMetrics)return null;const table=el('table');const head=el('tr');
 ['Voice','Model','Voice name','TTFB ms','Total ms','RTF','Stop ms'].forEach(x=>head.appendChild(el('th',x)));
 table.appendChild(head);(manifest.candidates||[]).forEach(c=>(c.samples||[]).forEach(s=>{const row=el('tr');
 [c.blind_id,c.model||'',c.voice||'',s.warm_ttfb_ms??s.ttfb_ms??'',s.total_ms??'',s.rtf??'',s.cancel_stop_latency_ms??'']
 .forEach(x=>row.appendChild(el('td',String(x))));table.appendChild(row)}));return table}
function render(){app.replaceChildren();const groups=new Map();
 (manifest.samples||[]).forEach(s=>{const key=s.phrase_id;if(!groups.has(key))groups.set(key,[]);groups.get(key).push(s)});
 groups.forEach((samples,phrase)=>{const section=el('section');section.className='phrase';section.appendChild(el('h2',phrase));
 samples.forEach(s=>{const row=el('div');row.className='voice';const name=el('strong',s.blind_label||s.blind_id);
 const audio=el('audio');audio.controls=true;audio.src=s.url||'/samples/'+encodeURIComponent(s.filename);
 row.append(name,audio);section.appendChild(row);const labels=el('div');labels.appendChild(el('span','Naturalness '));
 labels.appendChild(ratingButtons(phrase,s.blind_id,'naturalness'));labels.appendChild(el('span',' Rhythm '));
 labels.appendChild(ratingButtons(phrase,s.blind_id,'rhythm'));section.appendChild(labels)}) ;app.appendChild(section)});
 const table=metricsTable();if(table)app.appendChild(table)}
document.getElementById('blind').onchange=load;document.getElementById('metrics').onclick=()=>{showMetrics=!showMetrics;
 document.getElementById('blind').checked=!showMetrics;load()};
document.getElementById('export').onclick=async()=>{const response=await fetch('/api/export.csv');const blob=await response.blob();
 const link=document.createElement('a');link.href=URL.createObjectURL(blob);link.download='audition-ratings.csv';link.click()};
load().catch(error=>status.textContent=String(error));
</script></body></html>'''


def create_audition_app(audition_dir: Path) -> FastAPI:
    """Create an app rooted at a local audition artifact directory."""
    root = Path(audition_dir)
    app = FastAPI(title="Voice audition", docs_url=None, redoc_url=None)

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(_INDEX_HTML)

    @app.get("/api/manifest")
    def manifest(reveal: int = 0) -> dict[str, Any]:
        raw = _read_json(root / "manifest.json", {})
        if not isinstance(raw, dict):
            raw = {}
        blind, revealed = _views(raw)
        return revealed if reveal else blind

    @app.get("/samples/{filename:path}")
    def sample(filename: str) -> FileResponse:
        decoded = unquote(filename)
        if (
            not decoded
            or decoded != filename
            or "/" in decoded
            or "\\" in decoded
            or ".." in decoded
            or Path(decoded).is_absolute()
            or Path(decoded).suffix.lower() != ".wav"
        ):
            raise HTTPException(status_code=400, detail="Invalid sample filename")
        samples_dir = (root / "samples").resolve()
        path = (samples_dir / decoded).resolve()
        if path.parent != samples_dir or not path.is_file():
            raise HTTPException(status_code=404, detail="Sample not found")
        return FileResponse(path, media_type="audio/wav")

    @app.post("/api/ratings")
    async def save_ratings(request: Request) -> dict[str, Any]:
        try:
            rows = _normalise_ratings(await request.json())
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        path = root / "ratings.json"
        existing = _rating_rows(_read_json(path, []))
        for row in rows:
            existing = [
                old for old in existing
                if (old.get("phrase_id"), old.get("blind_id"))
                != (row["phrase_id"], row["blind_id"])
            ]
            existing.append(row)
        root.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        return {"ok": True, "ratings": rows}

    @app.get("/api/export.csv")
    def export() -> Response:
        rows = _rating_rows(_read_json(root / "ratings.json", []))
        output = io.StringIO()
        writer = csv.DictWriter(
            output,
            fieldnames=["phrase_id", "blind_id", "naturalness", "conversational_rhythm"],
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "phrase_id": row.get("phrase_id", ""),
                    "blind_id": row.get("blind_id", ""),
                    "naturalness": row.get("naturalness", ""),
                    "conversational_rhythm": row.get("conversational_rhythm", ""),
                }
            )
        return Response(
            output.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=audition-ratings.csv"},
        )

    return app


def main() -> None:
    """Serve only on the loopback interface and the contracted port."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audition-dir", type=Path, default=Path("audition"))
    args = parser.parse_args()
    import uvicorn

    uvicorn.run(create_audition_app(args.audition_dir), host="127.0.0.1", port=7861)


if __name__ == "__main__":
    main()
