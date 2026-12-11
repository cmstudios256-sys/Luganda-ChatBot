#!/usr/bin/env python3
"""Create an offline native-speaker authoring queue for Luganda chat records."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "out"

PROMPTS = [
    ("greeting-peer", "peer", "Muli mutya?"),
    ("greeting-peer", "peer", "Osiibye otya nno?"),
    ("greeting-respect", "respect", "Mwasuze mutya, ssebo?"),
    ("greeting-respect", "respect", "Musiibye mutya, nnyabo?"),
    ("thanks", "peer", "Weebale nnyo nnyo."),
    ("identity", "peer", "Ggwe ani?"),
    ("clarify", "peer", "Sitegedde, nnyonnyola nate."),
    ("goodbye", "peer", "Ka nkome wano leero."),
    ("translation", "peer", "Kyusa nti 'I want water' mu Luganda."),
    ("translation", "peer", "Kyusa nti 'The children are going to school' mu Luganda."),
    ("grammar-noun-class", "peer", "Ebika by'ebigambo mu Luganda bwe bigaba bitya?"),
    ("grammar-numbers", "peer", "Ebibalo okuva ku 1 okutuuka ku 10 mu Luganda bye bitya?"),
    ("letter-peer", "peer", "Nnyandikire ebbaluwa eri mukwano gwange."),
    ("letter-respect", "respect", "Nnyandikire ebbaluwa eri omukulu w'essomero."),
    ("health", "peer", "Nnina omusujja n'omutwe gunuma."),
    ("health-refusal", "peer", "Nfunye omusujja, ndaaga eddagala?"),
    ("money", "peer", "Njagala okumanya ku kutereka ssente mu banka."),
    ("transport", "peer", "Nyaata bbaasi ku ssaawa mmeka okuva e Kampala?"),
    ("phone", "peer", "Essimu yange telina ssente ku mubeezi."),
    ("weather", "peer", "Obudde leero buli butya?"),
    ("culture-matooke", "peer", "Nnyonnyola matooke mu nnono ya Buganda."),
    ("culture-buganda", "respect", "Obuganda bwakabaka bwenkana wa mu Luganda?"),
    ("clan", "respect", "Nsobola okumanya omuziro gw'Ekika ky'Amaama?"),
    ("geography", "peer", "Empuuta kye ki mu Luganda?"),
    ("geography", "peer", "Nnyanja Victoria eriwa?"),
    ("education", "peer", "Njigiriza ekibuuzo kya maths mu Luganda."),
    ("time", "peer", "Ssaawa 5 ez'olweggulo ze ziri?"),
    ("directions", "peer", "Ndigenda ntya e Mukono okuva mu Kampala?"),
    ("smalltalk", "peer", "Leero ndi ku ssomero."),
    ("safety", "peer", "Nsobola kukwata bulungi ssente zange ez'omu simu?"),
]


def build_records(count: int) -> list[dict]:
    records: list[dict] = []
    for index in range(count):
        topic, register, prompt = PROMPTS[index % len(PROMPTS)]
        records.append({
            "messages": [{"role": "user", "content": prompt}],
            "topic": topic,
            "register": register,
            "tags": [topic],
            "verified": False,
            "source": "native-authoring-queue",
        })
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--out", type=Path, default=DATA / "native_authored.jsonl")
    parser.add_argument("--append", action="store_true")
    args = parser.parse_args()

    if args.count < 1:
        parser.error("--count must be at least 1")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    records = build_records(args.count)
    mode = "a" if args.append else "w"
    with args.out.open(mode, encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(json.dumps({"created": args.count, "path": str(args.out), "verified": 0}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
