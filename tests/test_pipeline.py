from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app.analyzer import compile_persona_config
from app.chat_engine import run_blind_evaluation
from app.cleaner import clean_messages
from app.guardrails import evaluate_pre_generation_guardrails
from app.ingestion import align_and_deduplicate_batches, parse_wechat_text
from app.main import app, storage
from app.models import MessageType, RawMessage, Speaker


class TestFriendDistillPipeline(unittest.TestCase):
    def test_cleaner_drops_noise_and_keeps_valid_text(self) -> None:
        raw_text = """
[6月25日 18:16]
我: "Umbrella" 撤回了一条消息
刘厚霖: 逆天
刘厚霖: 逆天
刘厚霖: 叶妆件活
刘厚霖: こベこトーメェンー/エェンュし
我: 我拍了拍"刘厚霖5.18"
刘厚霖: 0:08
刘厚霖: 岗位描述1、负责产品规划和方案设计，持续打磨产品功能和用户体验，提高产品市场竞争力，追求用户体验、商业价值提升
"""
        msgs, friend = parse_wechat_text(raw_text)
        self.assertEqual(friend, "刘厚霖")
        cleaned = clean_messages(msgs)
        reasons = {m.text: (m.is_dropped, m.drop_reason, m.msg_type) for m in cleaned}

        self.assertTrue(reasons['"Umbrella" 撤回了一条消息'][0])
        self.assertEqual(reasons['"Umbrella" 撤回了一条消息'][1], "recalled")
        self.assertTrue(reasons['我拍了拍"刘厚霖5.18"'][0])
        self.assertEqual(reasons['我拍了拍"刘厚霖5.18"'][1], "system")
        self.assertTrue(reasons["こベこトーメェンー/エェンュし"][0])
        self.assertEqual(reasons["こベこトーメェンー/エェンュし"][1], "garbled_ocr")
        self.assertEqual(reasons["0:08"][2], MessageType.VOICE)
        self.assertFalse(reasons["0:08"][0])

    def test_alignment_dedup_and_gap_marker(self) -> None:
        b1 = [
            RawMessage(id="1", order_index=0, speaker=Speaker.USER, text="你在干嘛"),
            RawMessage(id="2", order_index=1, speaker=Speaker.FRIEND, text="刚下班"),
            RawMessage(id="3", order_index=2, speaker=Speaker.USER, text="晚上吃啥"),
        ]
        b2 = [
            RawMessage(id="4", order_index=0, speaker=Speaker.FRIEND, text="刚下班"),
            RawMessage(id="5", order_index=1, speaker=Speaker.USER, text="晚上吃啥"),
            RawMessage(id="6", order_index=2, speaker=Speaker.FRIEND, text="麦当劳"),
        ]
        b3 = [
            RawMessage(id="7", order_index=0, speaker=Speaker.FRIEND, text="完全不接上的一句"),
        ]
        merged, gaps = align_and_deduplicate_batches([b1, b2, b3])
        self.assertEqual([m.text for m in merged], ["你在干嘛", "刚下班", "晚上吃啥", "麦当劳", "完全不接上的一句"])
        self.assertEqual(gaps, 1)
        self.assertTrue(merged[-1].gap_before)

    def test_guardrails_block_group_chat_and_reversed_speakers(self) -> None:
        group_text = """
[6月25日 18:00]
我: 大家好
张三: 来了
张三: 吃啥
李四: 火锅
李四: 走起
"""
        msgs, _ = parse_wechat_text(group_text)
        issues = evaluate_pre_generation_guardrails(msgs, right_side_is="me", consent_personal_only=True)
        codes = {i.code for i in issues if i.blocking}
        self.assertIn("GROUP_CHAT_DETECTED", codes)

        # Reversed speaker conflict: 6 right-side messages labeled "我" but user picked right_side_is="friend"
        two_person = "\n".join(["[6月25日 18:00]"] + [f"我: 句子{i}\n小明: 回复{i}" for i in range(6)])
        msgs2, _ = parse_wechat_text(two_person)
        issues2 = evaluate_pre_generation_guardrails(msgs2, right_side_is="friend", consent_personal_only=True)
        self.assertIn("SPEAKER_REVERSED_CONFLICT", {i.code for i in issues2 if i.blocking})

        # < 30 messages coarse warning
        issues3 = evaluate_pre_generation_guardrails(msgs2, right_side_is="me", consent_personal_only=True)
        insuff = [i for i in issues3 if i.code == "INSUFFICIENT_MESSAGES"]
        self.assertEqual(len(insuff), 1)
        self.assertFalse(insuff[0].blocking)
        self.assertIn("还差 24 条", insuff[0].message)

    def test_frontend_has_zero_technical_jargon(self) -> None:
        html = (Path(__file__).resolve().parent.parent / "static" / "index.html").read_text(encoding="utf-8")
        for forbidden in ("导出", "OCR", "人设卡", "提示词", "蒸馏"):
            self.assertNotIn(forbidden, html, f"Frontend must not expose jargon: {forbidden}")

    def test_end_to_end_api_flow(self) -> None:
        # Use isolated temp DB for API test
        with tempfile.TemporaryDirectory() as tmpdir:
            orig_base = storage.base_dir
            orig_db = storage.db_path
            storage.base_dir = Path(tmpdir)
            storage.db_path = Path(tmpdir) / "test.db"
            storage._init_db()
            try:
                client = TestClient(app)
                sample_chat = "\n".join(
                    ["[6月25日 18:00]"]
                    + [
                        "我: 我很累啊\n刘厚霖: 辛苦呢，林桑",
                        "我: 好高冷啊\n刘厚霖: ？",
                        "我: 能不能帮我看看\n刘厚霖: 我看看",
                        "我: 好菜啊\n刘厚霖: 逆天",
                        "我: 好菜啊\n刘厚霖: 哈哈",
                    ]
                    * 7
                )
                r1 = client.post(
                    "/api/sessions/upload",
                    data={"input_mode": "text", "pasted_text": sample_chat},
                )
                self.assertEqual(r1.status_code, 200)
                sid = r1.json()["session_id"]

                r2 = client.post(
                    f"/api/sessions/{sid}/confirm-identity",
                    json={
                        "friend_name": "刘厚霖",
                        "right_side_is": "me",
                        "consent_personal_only": True,
                        "bubble_fixes": {},
                    },
                )
                self.assertEqual(r2.status_code, 200)
                self.assertTrue(r2.json()["can_generate"])

                r3 = client.post(f"/api/sessions/{sid}/generate")
                self.assertEqual(r3.status_code, 200)
                self.assertEqual(r3.json()["status"], "ready")

                # Chat boundary tests
                r_proxy = client.post(
                    f"/api/bots/{sid}/chat",
                    json={"message": "你帮我把这句话发给他本人"},
                )
                self.assertEqual(r_proxy.status_code, 200)
                self.assertIn("不能替你", r_proxy.json()["turn"]["bot_reply"])

                r_bot = client.post(
                    f"/api/bots/{sid}/chat",
                    json={"message": "你是机器人吗？"},
                )
                self.assertEqual(r_bot.status_code, 200)
                turn_id = r_bot.json()["turn"]["turn_id"]
                self.assertIn("生成", r_bot.json()["turn"]["bot_reply"])

                # Feedback
                r_fb = client.post(
                    f"/api/bots/{sid}/feedback",
                    json={
                        "turn_id": turn_id,
                        "verdict": "dislike",
                        "reasons": ["太长了"],
                        "expected_reply": "嗯",
                    },
                )
                self.assertEqual(r_fb.status_code, 200)
                self.assertTrue(r_fb.json()["saved"])

                # Blind eval
                r_eval = client.post(f"/api/bots/{sid}/evaluate")
                self.assertEqual(r_eval.status_code, 200)
                self.assertTrue(r_eval.json()["overall_pass"])

                # Delete
                r_del = client.delete(f"/api/bots/{sid}")
                self.assertEqual(r_del.status_code, 200)
                self.assertTrue(r_del.json()["deleted"])
            finally:
                storage.base_dir = orig_base
                storage.db_path = orig_db


    def test_no_question_mark_spam_or_silent_llm_masking(self) -> None:
        import os
        from unittest.mock import patch
        from app.chat_engine import generate_chat_reply

        sample_chat = "\n".join(
            ["[6月25日 18:00]"]
            + [
                "我: 我很累啊\n刘厚霖: 辛苦呢，林桑",
                "我: 好高冷啊\n刘厚霖: ？",
                "我: 能不能帮我看看\n刘厚霖: 我看看",
                "我: 好菜啊\n刘厚霖: 逆天",
                "我: 好菜啊\n刘厚霖: 哈哈",
            ]
            * 7
        )
        msgs, _ = parse_wechat_text(sample_chat)
        persona = compile_persona_config(clean_messages(msgs), friend_name="刘厚霖", use_llm=False)

        # 1. Offline general chat must never spam bare "？"
        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}, clear=False):
            for q in ("你怎么还没睡", "今天几点的飞机啊", "飞机也有Wi-Fi吗", "住青旅真享福了"):
                turn = generate_chat_reply(q, persona, history_turns=[])
                self.assertNotEqual(turn.bot_reply.strip(), "？", f"Should not reply bare ？ to {q}")

        # 2. When API key is set and LLM fails, surface diagnostic error instead of "？"
        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test-fake"}, clear=False):
            with patch("app.chat_engine._call_llm_detailed", return_value=(None, "HTTP 429 限流")):
                turn = generate_chat_reply("你怎么还没睡", persona, history_turns=[])
                self.assertIn("暂时没连上模型", turn.bot_reply)
                self.assertIn("429", turn.bot_reply)

            # 3. Normal 36-char LLM reply must be kept, never discarded into "？"
            reply_36 = "刚忙完准备睡了，你明天早班机还熬夜呢，赶紧眯一会儿吧。"
            with patch("app.chat_engine._call_llm_detailed", return_value=(reply_36, None)):
                turn = generate_chat_reply("你怎么还没睡", persona, history_turns=[])
                self.assertEqual(turn.bot_reply, reply_36)


if __name__ == "__main__":
    unittest.main()
