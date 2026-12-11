"""End-to-end tests for the Yogera API and the data pipeline.

Run: pytest -q
Everything runs offline in demo mode (no API key, no network).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def test_health_reports_demo_mode(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["status"]["demo_mode"] is True
    assert body["status"]["provider"] == "mock"


def test_index_serves_the_ui(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Yogera" in r.text
    assert "text/event-stream" not in r.headers.get("content-type", "")


def test_sync_chat_answers_in_luganda_and_persists(client):
    r = client.post("/api/chat/sync", json={"message": "Osiibye otya nno?"})
    assert r.status_code == 200
    body = r.json()
    assert body["conversation_id"].startswith("c_")
    assert "Nsibye" in body["reply"]
    conv = client.get(f"/api/conversations/{body['conversation_id']}").json()
    roles = [m["role"] for m in conv["messages"]]
    assert roles == ["user", "assistant"]


def test_streaming_chat_emits_meta_delta_done(client):
    r = client.post("/api/chat", json={"message": "Oli otya?"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    events = [line.split(":", 1)[1].strip() for line in r.text.splitlines() if line.startswith("event:")]
    assert events[0] == "meta"
    assert "done" in events
    assert "delta" in events


def test_conversation_history_is_reused(client):
    first = client.post("/api/chat/sync", json={"message": "Nze Sarah."}).json()
    second = client.post(
        "/api/chat/sync",
        json={"message": "Njagala okuyiga Oluganda.", "conversation_id": first["conversation_id"]},
    ).json()
    assert second["conversation_id"] == first["conversation_id"]
    conv = client.get(f"/api/conversations/{first['conversation_id']}").json()
    assert len(conv["messages"]) == 4


def test_unknown_conversation_is_404(client):
    r = client.post("/api/chat/sync", json={"message": "Oli otya?", "conversation_id": "c_nope"})
    assert r.status_code == 404


def test_feedback_rejects_bad_rating(client):
    conv = client.post("/api/chat/sync", json={"message": "Weebale."}).json()
    r = client.post(
        "/api/feedback",
        json={"message_id": conv["message_id"], "conversation_id": conv["conversation_id"], "rating": 5},
    )
    assert r.status_code == 400


def test_correction_flows_into_export(client):
    conv = client.post("/api/chat/sync", json={"message": "Oli otya?"}).json()
    client.post(
        "/api/feedback",
        json={
            "message_id": conv["message_id"],
            "conversation_id": conv["conversation_id"],
            "rating": -1,
            "corrected_text": "Gyendi, weebale. Oli otya ggwe?",
        },
    )
    r = client.post("/api/export")
    assert r.status_code == 200
    body = r.json()
    assert body["preference_pairs"] >= 1
    dpo = Path(body["dpo_path"]).read_text(encoding="utf-8").strip().splitlines()
    rec = json.loads(dpo[0])
    assert rec["chosen"] == "Gyendi, weebale. Oli otya ggwe?"
    assert rec["prompt"] == "Oli otya?"


def test_settings_endpoint_switches_provider(client):
    r = client.post("/api/settings", json={"provider": "mock", "temperature": 0.3})
    assert r.status_code == 200
    assert r.json()["provider"] == "mock"


def test_delete_conversation(client):
    conv = client.post("/api/chat/sync", json={"message": "Kale."}).json()
    assert client.delete(f"/api/conversations/{conv['conversation_id']}").json()["deleted"] is True
    assert client.get(f"/api/conversations/{conv['conversation_id']}").status_code == 404


# --------------------------------------------------------------------------- #
# Prompt + pipeline units
# --------------------------------------------------------------------------- #
def test_dataset_review_assigns_stable_codes_and_builds_sheet(tmp_path):
    sys.path.insert(0, str(ROOT / "finetune"))
    import review_dataset  # noqa: PLC0415

    record = {"messages": [{"role": "user", "content": "Oli otya?"},
                           {"role": "assistant", "content": "Gyendi, weebale."}],
              "verified": False, "topic": "greeting"}
    code = review_dataset.record_id(record, 1)
    assert code == review_dataset.record_id(record, 99)

    source = tmp_path / "seed.jsonl"
    source.write_text(json.dumps(record) + "\n", encoding="utf-8")
    verdict = tmp_path / "verdict.txt"
    verdict.write_text(f"{code} fix: Nze gyendi, weebale. Oli otya ggwe?\n", encoding="utf-8")

    result = review_dataset.apply_verdicts([source], verdict)
    assert result == {"approved": 0, "fixed": 1, "rejected": 0}
    updated = json.loads(source.read_text(encoding="utf-8").splitlines()[0])
    assert updated["verified"] is True
    assert updated["messages"][-1]["content"] == "Nze gyendi, weebale. Oli otya ggwe?"


def test_prompt_only_record_gain_assistant_answer(tmp_path):
    sys.path.insert(0, str(ROOT / "finetune"))
    import review_dataset  # noqa: PLC0415

    record = {"messages": [{"role": "user", "content": "Empuuta kye ki?"}],
              "verified": False, "topic": "geography"}
    code = review_dataset.record_id(record, 1)
    source = tmp_path / "native.jsonl"
    source.write_text(json.dumps(record) + "\n", encoding="utf-8")
    verdict = tmp_path / "verdict.txt"
    verdict.write_text(f"{code} fix: Empuuta ye Nile perch ekisangibwa mu Nnyanja Victoria.\n",
                       encoding="utf-8")

    review_dataset.apply_verdicts([source], verdict)
    updated = json.loads(source.read_text(encoding="utf-8").splitlines()[0])
    assert updated["verified"] is True
    assert updated["messages"][-1] == {
        "role": "assistant",
        "content": "Empuuta ye Nile perch ekisangibwa mu Nnyanja Victoria.",
    }


def test_verified_facts_match_aliases_and_reject_unverified(tmp_path):
    from app import facts  # noqa: PLC0415

    path = tmp_path / "facts.jsonl"
    path.write_text(
        "\n".join([
            '{"id":"good","question":"Empuuta kye ki?","aliases":["Nile perch mu Luganda"],"answer":"Empuuta ye Nile perch.","verified":true}',
            '{"id":"bad","question":"Obukulembeze kya Uganda?","answer":"Ekintu ekitannakakasibwa.","verified":false}',
        ]),
        encoding="utf-8",
    )
    assert facts.answer_for("Nile perch mu Luganda", path)["id"] == "good"
    assert facts.answer_for("Empuuta kye ki", path)["id"] == "good"
    assert facts.answer_for("Obukulembeze kya Uganda", path) is None


def test_facts_api_lists_only_verified(client):
    listed = client.get("/api/facts").json()["items"]
    assert listed
    assert all(fact["verified"] is True for fact in listed)

    matched = client.get("/api/facts/search", params={"q": "Nile perch mu Luganda"}).json()
    assert matched["matched"] is True
    assert "Empuuta" in matched["fact"]["answer"]


def test_empuuta_answer_is_deterministic_and_uses_ennyanja():
    from app.prompts import deterministic_known_answer  # noqa: PLC0415

    answer = deterministic_known_answer("Empuuta kye ki?")
    assert "Nile perch" in answer
    assert "Nnyanja Victoria" in answer
    assert "lake" not in answer.lower()


def test_system_prompt_uses_ennyanja_not_lake():
    from app.prompts import FEW_SHOTS, build_system_prompt  # noqa: PLC0415

    prompt = build_system_prompt()
    assert "Say `ennyanja` for lake" in prompt
    assert not any("lake" in shot["content"].lower() for shot in FEW_SHOTS)
    assert any("Nnyanja" in shot["content"] or "ennyanja" in shot["content"]
               for shot in FEW_SHOTS)


def test_system_prompt_contains_the_language_rules():
    from app.prompts import build_system_prompt  # noqa: PLC0415

    prompt = build_system_prompt(register="respect", teach_mode=True, english_gloss=True)
    assert "Oluganda" in prompt
    assert "noun-class" in prompt.lower() or "Noun classes" in prompt
    for marker in ("Ssebo", "Wasuze otya", "weebale"):
        assert marker in prompt
    assert "respectful register" in prompt      # register note injected
    assert "learning Luganda" in prompt         # teach note injected


def test_chrf_and_bleu_reward_matches():
    sys.path.insert(0, str(ROOT / "finetune"))
    from eval_lib import bleu, chrf_plus_plus  # noqa: PLC0415

    ref = "Abaana bagenda ku ssomero."
    assert chrf_plus_plus(ref, ref) == pytest.approx(100.0)
    assert chrf_plus_plus("I do not know.", ref) < 30
    scores = bleu([(ref, ref)])
    assert scores["bleu"] > 80
    assert bleu([("hello", "Abaana bagenda ku ssomero.")])["bleu"] < 10


def test_dataset_validation_catches_english_and_missing_target(tmp_path):
    sys.path.insert(0, str(ROOT / "finetune"))
    from validate_dataset import check_record  # noqa: PLC0415

    good = {"messages": [{"role": "user", "content": "Oli otya?"},
                         {"role": "assistant", "content": "Gyendi, weebale."}]}
    errors, _ = check_record(good)
    assert errors == []

    no_target = {"messages": [{"role": "user", "content": "Oli otya?"}]}
    assert any("assistant" in e for e in check_record(no_target)[0])

    english = {"messages": [{"role": "user", "content": "How are you doing today my friend?"},
                            {"role": "assistant", "content": "I am fine and you are the best of all my friends today"}]}
    assert any("English" in w for w in check_record(english)[1])


def test_build_dataset_includes_native_authored_source():
    from finetune.build_dataset import DEFAULT_SOURCES  # type: ignore  # noqa: PLC0415

    assert any(path.name == "native_authored.jsonl" for path in DEFAULT_SOURCES)
    assert any(path.name == "native_authored_round2.jsonl" for path in DEFAULT_SOURCES)


def test_build_dataset_splits_and_dedupes(tmp_path):
    sys.path.insert(0, str(ROOT / "finetune"))
    import build_dataset  # noqa: PLC0415

    rows = [
        {"messages": [{"role": "user", "content": "Oli otya?"},
                      {"role": "assistant", "content": "Gyendi, weebale."}]},
        {"messages": [{"role": "user", "content": "Oli otya?"},
                      {"role": "assistant", "content": "Gyendi, weebale."}]},   # exact duplicate
        {"messages": [{"role": "user", "content": "Weebale nnyo."},
                      {"role": "assistant", "content": "Kale, weebale ggwe."}]},
    ]
    src = tmp_path / "in.jsonl"
    src.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    assert build_dataset.key_of(rows[0]) == build_dataset.key_of(rows[1])
    kept, drops, dups = _dedupe(build_dataset, rows)
    assert len(kept) == 2 and dups == 1


def _dedupe(mod, rows):
    seen, kept, dups = {}, [], 0
    drops = {}
    for rec in rows:
        clean, why = mod.clean_record(rec, min_chars=2, max_turns=20)
        if not clean:
            drops[why] = drops.get(why, 0) + 1
            continue
        k = mod.key_of(clean)
        if k in seen:
            dups += 1
            continue
        seen[k] = clean
        kept.append(clean)
    return kept, drops, dups


# --------------------------------------------------------------------------- #
# Learning without a GPU: knowledge base + exemplar memory
# --------------------------------------------------------------------------- #
def test_knowledge_document_is_retrieved_across_languages(client):
    r = client.post("/api/knowledge", json={
        "title": "Yogera Coffee prices",
        "text": "A 500g bag of coffee costs 18,000 UGX. Delivery in Kampala takes one day and costs 5,000 UGX.",
    })
    assert r.status_code == 200
    assert r.json()["chunks"] >= 1

    # A Luganda question must reach the English document via the glossary bridge
    s = client.get("/api/knowledge/search", params={"q": "ssente mmeka ku mmwanyi?"}).json()
    titles = [d["title"] for d in s["documents"]]
    assert "Yogera Coffee prices" in titles
    assert s["chars"] > 0


def test_knowledge_search_ignores_unrelated_questions(client):
    s = client.get("/api/knowledge/search", params={"q": "obudde bwa leero bwe buti?"}).json()
    titles = [d["title"] for d in s["documents"]]
    assert "Yogera Coffee prices" not in titles


def test_document_delete(client):
    doc = client.post("/api/knowledge", json={"title": "Temp", "text": "This should vanish."}).json()
    assert client.delete(f"/api/knowledge/{doc['id']}").json()["deleted"] is True
    s = client.get("/api/knowledge/search", params={"q": "vanish"}).json()
    assert all(d["doc_id"] != doc["id"] for d in s["documents"])


def test_thumbs_up_becomes_an_exemplar(client):
    conv = client.post("/api/chat/sync", json={"message": "Weebale nnyo mukwano."}).json()
    r = client.post("/api/feedback", json={
        "message_id": conv["message_id"], "conversation_id": conv["conversation_id"], "rating": 1,
    })
    assert r.status_code == 200
    assert r.json()["learned"] is not None
    found = client.get("/api/knowledge/search", params={"q": "Weebale nnyo mukwano."}).json()
    assert found["exemplars"], "a thumbs-up answer should be retrievable as preferred phrasing"


def test_correction_becomes_an_exemplar_with_the_human_wording(client):
    conv = client.post("/api/chat/sync", json={"message": "Wasuze otya ssebo?"}).json()
    fixed = "Twasuze bulungi, weebale nnyo."
    client.post("/api/feedback", json={
        "message_id": conv["message_id"], "conversation_id": conv["conversation_id"],
        "rating": -1, "corrected_text": fixed,
    })
    found = client.get("/api/knowledge/search", params={"q": "Wasuze otya ssebo?"}).json()
    assert any(ex["assistant"] == fixed for ex in found["exemplars"])


def test_memory_reaches_the_system_prompt():
    from app import knowledge  # noqa: PLC0415
    from app.prompts import build_system_prompt  # noqa: PLC0415

    knowledge.add_document("Delivery", "Okutuuka mu Kampala kimala lunaku lumu. Delivery in Kampala takes one day.")
    ctx = knowledge.build_context("okutuuka mu Kampala kye kiseera ki?")
    prompt = build_system_prompt(memory=ctx["prompt_block"])
    assert "FACTS you may rely on" in prompt
    assert "Retrieved material for this turn" in prompt
    assert "Delivery" in prompt


def test_health_reports_learning_mode(client):
    body = client.get("/api/health").json()
    assert body["learning"]["mode"].startswith("retrieval+exemplars")
    assert "fine_tune_ready_records" in body["learning"]
    assert "documents" in body["stats"]


# --------------------------------------------------------------------------- #
# No-GPU fine-tuning path
# --------------------------------------------------------------------------- #
def test_openai_finetune_validator_accepts_the_built_dataset(tmp_path):
    sys.path.insert(0, str(ROOT / "finetune"))
    import train_openai  # noqa: PLC0415

    good = tmp_path / "good.jsonl"
    good.write_text("\n".join(
        json.dumps({"messages": [{"role": "user", "content": "Oli otya?"},
                                 {"role": "assistant", "content": "Gyendi, weebale."}]})
        for _ in range(3)
    ), encoding="utf-8")
    problems = train_openai.validate(good, minimum=1)
    assert problems == []


def test_openai_finetune_validator_catches_system_first_and_short(tmp_path):
    sys.path.insert(0, str(ROOT / "finetune"))
    import train_openai  # noqa: PLC0415

    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"messages": [
        {"role": "system", "content": "be nice"},
        {"role": "user", "content": "Oli otya?"},
    ]}) + "\n", encoding="utf-8")
    problems = train_openai.validate(bad, minimum=100)
    assert any("system message" in p for p in problems)
    assert any("assistant message" in p for p in problems)
    assert any("only 1 examples" in p for p in problems)


# --------------------------------------------------------------------------- #
# Two lessons taken from a real native letter: clock time and the letter form
# --------------------------------------------------------------------------- #
def test_prompt_teaches_the_ugandan_clock():
    from app.prompts import build_system_prompt  # noqa: PLC0415

    prompt = build_system_prompt()
    # 6-to-6 convention: 7 a.m. is "ssaawa emu ey'oku makya", 5 p.m. is "ssaawa kkumi n'emu"
    assert "ssaawa emu ey'oku makya" in prompt
    assert "ssaawa kkumi n'emu ez'olweggulo" in prompt
    assert "Ogwekkuminogumu" in prompt
    assert "Never write \"7:00 AM\"" in prompt


def test_current_month_answer_is_deterministic():
    from app.prompts import LUGANDA_MONTHS, deterministic_current_date_answer, uganda_now  # noqa: PLC0415

    now = uganda_now()
    answer = deterministic_current_date_answer("tuli mumwezi ki?")
    if now.month == 12:
        assert answer == f"Kaakati tuli mu mweezi gwa Ntenvu, {now.year}. Oyagala twogere ku ki ekirala?"
    else:
        assert answer == f"Kati tuli mu mwezi gwa {LUGANDA_MONTHS[now.month - 1]}, {now.year}."


def test_prompt_contains_the_current_uganda_date_context():
    from app.prompts import LUGANDA_MONTHS, build_system_prompt, current_date_context  # noqa: PLC0415

    prompt = build_system_prompt()
    date_context = current_date_context()
    assert "# 13. Current date supplied by the system" in prompt
    assert "Leero mu Uganda kwe" in prompt
    assert "Do not infer a different month" in prompt
    assert all(month in LUGANDA_MONTHS for month in (
        "Ogwekkuminogumu", "Ogwekkumineebiri"
    ))
    assert date_context in prompt


def test_prompt_teaches_the_letter_form():
    from app.prompts import build_system_prompt  # noqa: PLC0415

    prompt = build_system_prompt()
    for marker in ("Endagiriro:", "Ennaku z'omwezi:", "Eri ", "Nze mukwano gwo akwagala ennyo"):
        assert marker in prompt, marker


def test_few_shots_are_well_formed_and_include_a_letter():
    from app.prompts import FEW_SHOTS  # noqa: PLC0415

    roles = [m["role"] for m in FEW_SHOTS]
    assert roles[0] == "user"
    assert all(r == ("user" if i % 2 == 0 else "assistant") for i, r in enumerate(roles)), \
        "few-shots must alternate user/assistant or the model learns broken turn-taking"
    assert any("Endagiriro" in m["content"] for m in FEW_SHOTS), "letter example missing"
    assert all(m["content"].strip() for m in FEW_SHOTS)


def test_seed_set_covers_letter_and_time_topics():
    records = [json.loads(l) for l in
               (ROOT / "finetune" / "data" / "seed_luganda.jsonl").read_text(encoding="utf-8").splitlines()
               if l.strip()]
    topics = {r.get("topic") for r in records}
    assert any("letter" in t for t in topics)
    assert "time-convention" in topics
    # every added record keeps the honest flag
    assert all(r.get("verified") is False for r in records if "letter" in str(r.get("topic")))


def test_prompt_forbids_inventing_clan_facts_and_english_glosses_for_luganda():
    from app.prompts import build_system_prompt  # noqa: PLC0415

    prompt = build_system_prompt()
    assert "answered ONLY from the FACTS" in prompt
    assert "Never invent a clan's head" in prompt
    assert "Never add an English summary" in prompt
