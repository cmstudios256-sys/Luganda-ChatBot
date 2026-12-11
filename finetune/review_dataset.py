#!/usr/bin/env python3
"""Offline native-review queue for chat/SFT records."""
from __future__ import annotations

import argparse
import hashlib
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
DATA = ROOT / "data"
OUT = ROOT / "out"


def record_id(record: dict, line_number: int) -> str:
    payload = json.dumps(record, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8].upper()


def load_records(paths: list[Path]) -> list[tuple[Path, int, dict, str]]:
    records: list[tuple[Path, int, dict, str]] = []
    for path in paths:
        if not path.exists():
            continue
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            records.append((path, line_number, record, record_id(record, line_number)))
    return records


def format_messages(record: dict) -> str:
    parts: list[str] = []
    for message in record.get("messages", []):
        role = message.get("role", "")
        content = message.get("content", "")
        parts.append(f"{role}: {html.escape(str(content))}")
    return "<br>".join(parts)


def build_html(records: list[tuple[Path, int, dict, str]], only_unverified: bool = True) -> str:
    rows = [row for row in records if not only_unverified or row[2].get("verified") is False]
    cards = []
    for path, line_number, record, code in rows:
        topic = html.escape(str(record.get("topic", "")))
        register = html.escape(str(record.get("register", "auto")))
        cards.append(
            f'<section class="card" data-code="{code}" data-path="{html.escape(str(path))}" '
            f'data-line="{line_number}">'
            f'<div class="head"><b>{code}</b><span>{topic}</span><span>{register}</span></div>'
            f'<div class="text">{format_messages(record)}</div>'
            '<div class="actions">'
            '<label><input type="radio" name="v_' + code + '" value="ok"> OK</label>'
            '<label><input type="radio" name="v_' + code + '" value="fix"> Fix</label>'
            '<label><input type="radio" name="v_' + code + '" value="no"> Reject</label>'
            '</div><textarea class="fixbox" placeholder="Write the corrected Luganda assistant reply..."></textarea>'
            '</section>'
        )

    return """<!doctype html>
<html lang="lg"><head><meta charset="utf-8"><title>Yogera data review</title>
<style>body{font:16px/1.5 system-ui;margin:0;background:#f4f1ea;color:#1f1c17;padding:24px}.wrap{max-width:900px;margin:auto}.card{background:#fff;border:1px solid #ddd;padding:16px;margin:12px 0}.head{display:flex;gap:12px}.head b{font-family:monospace}.text{white-space:normal;margin:10px 0}.actions{display:flex;gap:16px}.fixbox{display:none;width:100%;min-height:80px;margin-top:10px}.fixbox.on{display:block}.bar{position:fixed;bottom:0;left:0;right:0;background:#1f1c17;color:white;padding:12px}.bar button{padding:8px 12px}</style>
</head><body><div class="wrap"><h1>Yogera native-review queue</h1>
<p>Mark each record as OK, Fix, or Reject. No record is changed until a verdict file is applied.</p>
""" + "".join(cards) + """
</div><div class="bar"><button onclick="collect()">Build verdicts</button><button onclick="downloadVerdicts()">Download verdicts.txt</button><textarea id="out" style="display:none" aria-label="Verdicts"></textarea></div>
<script>
document.querySelectorAll('.card').forEach(function(card){var box=card.querySelector('.fixbox');var fix=card.querySelector('[value=fix]');fix.addEventListener('change',function(){box.classList.add('on');box.focus()});card.querySelectorAll('[value=ok],[value=no]').forEach(function(r){r.addEventListener('change',function(){box.classList.remove('on')})})});
function collect(){var lines=[];document.querySelectorAll('.card').forEach(function(card){var picked=card.querySelector('input:checked');if(!picked)return;var code=card.dataset.code;if(picked.value==='ok')lines.push(code+' ok');if(picked.value==='no')lines.push(code+' no');if(picked.value==='fix'){var text=card.querySelector('.fixbox').value.trim();lines.push(code+' fix: '+text)}});var out=document.getElementById('out');out.style.display='block';out.value=lines.join(String.fromCharCode(10));out.focus();out.select();return out.value}
function downloadVerdicts(){var text=collect();if(!text){alert('Mark at least one record before downloading verdicts.');return}var blob=new Blob([text+'\\n'],{type:'text/plain;charset=utf-8'});var url=URL.createObjectURL(blob);var link=document.createElement('a');link.href=url;link.download='verdicts.txt';document.body.appendChild(link);link.click();link.remove();URL.revokeObjectURL(url)}
</script></body></html>"""


def apply_verdicts(paths: list[Path], verdict_path: Path) -> dict:
    if not verdict_path.exists():
        raise FileNotFoundError(
            f"Verdict file not found: {verdict_path}. "
            "Open finetune/out/native_review.html, mark records, and click Download verdicts.txt."
        )
    verdicts: dict[str, tuple[str, str]] = {}
    for line in verdict_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        code, _, rest = line.partition(" ")
        verdict = rest.strip()
        if verdict.startswith("fix:"):
            verdicts[code] = ("fix", verdict[4:].strip())
        elif verdict in {"ok", "no"}:
            verdicts[code] = ("ok" if verdict == "ok" else "no", "")

    approved = fixed = rejected = 0
    for path in paths:
        if not path.exists():
            continue
        changed = False
        lines = path.read_text(encoding="utf-8").splitlines()
        output = []
        for line in lines:
            if not line.strip():
                output.append(line)
                continue
            record = json.loads(line)
            code = record_id(record, 0)
            verdict = verdicts.get(code)
            if verdict:
                action, correction = verdict
                if action == "ok":
                    record["verified"] = True
                    approved += 1
                    changed = True
                elif action == "fix":
                    if correction:
                        assistant = next(
                            (message for message in reversed(record.get("messages", []))
                             if message.get("role") == "assistant"),
                            None,
                        )
                        if assistant is not None:
                            assistant["content"] = correction
                        else:
                            record.setdefault("messages", []).append({"role": "assistant", "content": correction})
                        record["verified"] = True
                        fixed += 1
                        changed = True
                else:
                    rejected += 1
            output.append(json.dumps(record, ensure_ascii=False))
        if changed:
            backup = path.with_suffix(path.suffix + ".bak")
            if not backup.exists():
                backup.write_text("\n".join(lines) + "\n", encoding="utf-8")
            path.write_text("\n".join(output) + "\n", encoding="utf-8")
    return {"approved": approved, "fixed": fixed, "rejected": rejected}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", type=Path)
    parser.add_argument("--out", type=Path, default=OUT / "native_review.html")
    parser.add_argument("--paths", nargs="*", type=Path, default=[DATA / "seed_luganda.jsonl", DATA / "exported" / "chats_sft.jsonl"])
    args = parser.parse_args()

    paths = [path if path.is_absolute() else PROJECT_ROOT / path for path in args.paths]
    records = load_records(paths)
    if args.apply:
        print(json.dumps(apply_verdicts(paths, args.apply), indent=2))
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(build_html(records), encoding="utf-8")
    print(f"wrote {args.out} with {sum(not r[2].get('verified') for r in records)} unverified records")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
