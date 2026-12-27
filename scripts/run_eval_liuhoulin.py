#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.analyzer import compile_persona_config
from app.chat_engine import run_blind_evaluation
from app.cleaner import clean_messages
from app.guardrails import evaluate_pre_generation_guardrails
from app.ingestion import parse_wechat_text


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python3 scripts/run_eval_liuhoulin.py <path_to_chat_log.txt>")
        sys.exit(1)

    chat_path = Path(sys.argv[1])
    raw_text = chat_path.read_text(encoding="utf-8")

    raw_msgs, inferred_name = parse_wechat_text(raw_text, source_file=chat_path.name)
    cleaned = clean_messages(raw_msgs)
    issues = evaluate_pre_generation_guardrails(
        cleaned, right_side_is="me", consent_personal_only=True
    )
    blocking = [i for i in issues if i.blocking]
    if blocking:
        print("BLOCKED:", blocking)
        sys.exit(2)

    persona = compile_persona_config(
        cleaned, friend_name=inferred_name or "刘厚霖", use_llm=False
    )
    eval_report = run_blind_evaluation(persona)

    summary = {
        "friend_name": persona.friend_name,
        "total_raw_messages": persona.stats.total_raw_messages,
        "dropped_messages": persona.stats.dropped_messages,
        "friend_valid_text_count": persona.stats.friend_valid_text_count,
        "user_valid_text_count": persona.stats.user_valid_text_count,
        "monthly_friend_counts": persona.stats.monthly_friend_counts,
        "recent_drop_warning": persona.stats.recent_drop_warning,
        "friend_median_len": persona.stats.friend_median_len,
        "friend_mean_len": persona.stats.friend_mean_len,
        "friend_short_reply_ratio": persona.stats.friend_short_reply_ratio,
        "top_friend_catchphrases": [
            c.model_dump() for c in persona.stats.friend_catchphrases[:8]
        ],
        "user_dominant_phrases_excluded": [
            c.model_dump() for c in persona.stats.user_dominant_phrases[:6]
        ],
        "prompt_examples_count": len(persona.prompt_examples),
        "heldout_test_pairs_count": len(persona.heldout_test_pairs),
        "blind_eval": eval_report,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
