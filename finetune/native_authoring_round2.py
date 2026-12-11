#!/usr/bin/env python3
"""Generate a second, varied native-authoring queue for Luganda chat records."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

TOPICS = [
    ("greeting-morning", "Wasuze otya, %s?"),
    ("greeting-day", "Osiibye otya, %s?"),
    ("greeting-respect", "Mwasuze mutya, %s?"),
    ("greeting-respect", "Muli bulung?"),
    ("identity", "Ggwe Yogera, onkolera ki?"),
    ("clarify", "Nnyonnyola %s nate mu bigambo ebitono."),
    ("letter-peer", "Nnyandikire ebbaluwa eri %s."),
    ("letter-respect", "Nnyandikire ebbaluwa ey'okwewunzamya eri %s."),
    ("health", "Nnina %s. Ki kye nnina okukola?"),
    ("health-refusal", "Mpulira %s; omusawo adduka ampa eddagala kki?"),
    ("money", "Nsala ssente %s mu Luganda ntya?"),
    ("bank", "Nfunye akawunti ya banka; %s kye ki?"),
    ("school", "Nnyamba %s ku ssomo lyange."),
    ("translation", "Kyusa kino mu Luganda: '%s'."),
    ("grammar", "Nnyonnyola ekika kya kigambo '%s' mu Luganda."),
    ("numbers", "Ogeredde %s mu Luganda otya?"),
    ("clock", "Ki ekitegeeza %s mu Luganda?"),
    ("month", "%s gw'omu mwezi guno bwe guti mu Luganda?"),
    ("transport", "Ntambula okuva %s okudda e %s."),
    ("directions", "Nnyonnyola ekubo okuva %s okutuuka %s."),
    ("phone", "Essimu yange erina %s. Nsaba obuyambi."),
    ("internet", "Nsonyiwa, %s yanguyiza ntya ku yintaneeti?"),
    ("food", "Nnyonnyola %s mu mmere ya Buganda."),
    ("culture", "Nnyonnyola %s mu buwangwa bwa Buganda."),
    ("clan", "Nsobola okumanya %s ku bika bya Buganda?"),
    ("geography", "Nnyonnyola %s mu Uganda."),
    ("weather", "Kiki kye nsobola okugamba %s mu Luganda?"),
    ("smalltalk", "Leero waliwo %s gy'ogenda?"),
    ("goodbye", "Ka nkome %s. Oluvannyuma ojja kulabagana?"),
    ("safety", "%s mu kusikiriza ssente zange ku kyuma?"),
]

FILLERS = [
    "mukwano gwange", "Nakamya", "Nabirye", "Sarah", "Malaika", "Kato",
    "omusawo", "eddwaliro", "bbaasi", "takisi", "oluguudo",
    "matooke", "muwogo", "lumonde", "Kazungu", "Kasubi",
    "Kampala", "Mukono", "Jinja", "Masaka", "Entebbe",
]


def build(count: int) -> list[dict]:
    records = []
    for index in range(count):
        topic, template = TOPICS[index % len(TOPICS)]
        filler_a = FILLERS[index % len(FILLERS)]
        filler_b = FILLERS[(index * 7 + 3) % len(FILLERS)]
        try:
            prompt = template % (filler_a, filler_b) if template.count("%s") == 2 else template % filler_a
        except TypeError:
            prompt = template
        records.append({
            "messages": [{"role": "user", "content": prompt}],
            "topic": topic,
            "register": "respect" if "respect" in topic else "peer",
            "tags": [topic, "round-2"],
            "verified": False,
            "source": "native-authoring-round-2",
        })
    return records


CLEAN_PROMPTS = [
    ("greeting-morning", "peer", "Wasuze otya nnyabo?"),
    ("greeting-day", "peer", "Osiibye otya ssebo?"),
    ("greeting-respect", "respect", "Muli bitya leero?"),
    ("identity", "peer", "Ggwe oli ani?"),
    ("clarify", "peer", "Sitegedde kino; nnagisa nate mu bigambo ebitono."),
    ("goodbye", "peer", "Ka nkome wano, tulabagana nate."),
    ("letter-peer", "peer", "Nnyandikire ebbaluwa eri mukwano gwange."),
    ("letter-respect", "respect", "Nnyandikire ebbaluwa ey'okwesiga eri omukulu w'essomero."),
    ("health", "peer", "Nnina omusujja n'omutwe. Nnina kukola ki?"),
    ("health-refusal", "peer", "Mpulira omusujja, osobola kumpa eddagala ne kipimo?"),
    ("money", "peer", "Ssente z'essomero nnina kuzisobola ntya?"),
    ("bank", "peer", "Nyiwa engeri y'okuggulawo akawunti y'okutereka mu banka."),
    ("school", "peer", "Nnyamba ku ssuula y'ekibalo mu Luganda."),
    ("translation", "peer", "Kyusa kino mu Luganda: 'I am happy today.'"),
    ("grammar", "peer", "Ekigambo 'abantu' kirina kika ki?"),
    ("numbers", "peer", "Abantu babiri ne ebintu bisatu byonna bingaki?"),
    ("clock", "peer", "5:00 PM mu Luganda ogitegeeza otya?"),
    ("month", "peer", "Ogumwezi ogw'omwenda mu Luganda gweyitwa ki?"),
    ("transport", "peer", "Ntambuza ntya okuva Kampala okutuuka Jinja?"),
    ("directions", "peer", "Nnyonnyola ekubo okuva Masaka okutuuka Entebbe."),
    ("phone", "peer", "Essimu yange teyaka, oyinza okuyamba ntya?"),
    ("internet", "peer", "Wi-Fi yange tebeera. Nnina nkola ki?"),
    ("food", "peer", "Nnyonnyola matooke mu mmere ya Buganda."),
    ("culture", "respect", "Nnyonnyola amakulu ga Kasubi eri Abaganda."),
    ("clan", "respect", "Nsobola okumanya omuziro gw'ekika ky'Ekimu?"),
    ("geography", "peer", "Nnyanja Nalubaale erina bungi ki ne ssaza ki?"),
    ("weather", "peer", "Nkaki ekitegeeza nti enkuba etonnya mu Luganda?"),
    ("smalltalk", "peer", "Leero tugenda ku ssomero, oyagala twogere ku ki?"),
    ("safety", "peer", "Nkuuma ntya PIN y'omubeezi ku ssimu?"),
]


def clean_remaining(path: Path) -> dict:
    if not path.exists():
        return {"verified_kept": 0, "unverified_replaced": 0}
    records = []
    verified_kept = 0
    unverified_replaced = 0
    clean_index = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("verified") is True:
            records.append(record)
            verified_kept += 1
            continue
        topic, register, prompt = CLEAN_PROMPTS[clean_index % len(CLEAN_PROMPTS)]
        clean_index += 1
        records.append({
            "messages": [{"role": "user", "content": prompt}],
            "topic": topic,
            "register": register,
            "tags": [topic, "round-2-clean"],
            "verified": False,
            "source": "native-authoring-round-2",
        })
        unverified_replaced += 1
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    return {"verified_kept": verified_kept, "unverified_replaced": unverified_replaced}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--out", type=Path, default=DATA / "native_authored_round2.jsonl")
    parser.add_argument("--clean-remaining", action="store_true")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.clean_remaining:
        print(json.dumps(clean_remaining(args.out), indent=2))
        return 0
    records = build(args.count)
    args.out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    print(json.dumps({"created": args.count, "path": str(args.out), "verified": 0}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
