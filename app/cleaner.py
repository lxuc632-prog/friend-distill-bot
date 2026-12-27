from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Optional

from app.models import MessageType, RawMessage

RECALLED_RE = re.compile(r"(撤回了一条消息|撒回了一条消息|撤口.*消息)")
SYSTEM_RE = re.compile(
    r"(拍了拍|位置共享已经结束|邀请你加入群聊|已领取微信红包|领取了.*红包|"
    r"已被接收微信转账|已收款微信转账|通话时长\s*\d|不支持的消息，可在手机上查看|"
    r"以上是打招呼的内容|开启了朋友验证)"
)
VOICE_RE = re.compile(r'^(\d{1,2}["\']?\s*[（(]{1,2}|0:\d{2})$')
URL_ONLY_RE = re.compile(r"^https?://\S+$", re.IGNORECASE)
LINK_OR_APP_RE = re.compile(
    r"(https?://\S+|♪\s*小程序|QQ音乐|微信电脑版|点击链接直接打开|TapTap发现好游戏)"
)
FORWARD_LONG_MARKERS = (
    "岗位描述",
    "岗位要求",
    "Job Description",
    "Requirements",
    "学费汇总表",
    "27Fall学费",
    "26Fall学费",
    "警方提醒",
    "报名对象：",
    "群聊聊天记录",
    "我们希望你【必须】",
    "复制打开抖音",
    "小红书-你的生活兴趣社区",
)
# OCR noise: high proportion of katakana/halfwidth symbols mixed with broken chars
KATAKANA_NOISE_RE = re.compile(r"[ァ-ヶｦ-ﾟロコヨトミェンュ]")
VALID_WORD_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]")


def is_garbled_ocr(text: str) -> bool:
    s = text.strip()
    if not s:
        return True
    if len(s) >= 4:
        kata_hits = len(KATAKANA_NOISE_RE.findall(s))
        if kata_hits >= 3 and kata_hits / max(len(s), 1) >= 0.25:
            return True
    valid_chars = len(VALID_WORD_RE.findall(s))
    if len(s) >= 4 and valid_chars / len(s) < 0.35:
        # Preserve pure expressive punctuation like "？？？" or "。。。"
        if set(s) <= set("？?。.!！~～…· "):
            return False
        return True
    return False


def classify_message_type(text: str) -> MessageType:
    s = text.strip()
    if not s:
        return MessageType.UNRECOGNIZED
    if RECALLED_RE.search(s):
        return MessageType.RECALLED
    if SYSTEM_RE.search(s):
        return MessageType.SYSTEM
    if VOICE_RE.match(s):
        return MessageType.VOICE
    if s in ("[图片]", "[表情]", "[动画表情]", "图片", "表情"):
        return MessageType.EMOJI if "表情" in s else MessageType.IMAGE
    if URL_ONLY_RE.match(s):
        return MessageType.LINK
    if any(marker in s for marker in FORWARD_LONG_MARKERS):
        return MessageType.FORWARD
    if len(s) >= 120 and (
        "•" in s or "1." in s or "1、" in s or "HK$" in s or "http" in s
    ):
        return MessageType.FORWARD
    if LINK_OR_APP_RE.search(s) and len(s) > 40:
        return MessageType.LINK
    if is_garbled_ocr(s):
        return MessageType.UNRECOGNIZED
    return MessageType.TEXT


def _normalize_for_dedup(text: str) -> str:
    return re.sub(r"[\s，。！？,.!?、：:；;\"'‘’“”（）()·•\-_]", "", text).lower()


def _is_near_duplicate(a: str, b: str) -> bool:
    na, nb = _normalize_for_dedup(a), _normalize_for_dedup(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    if min(len(na), len(nb)) >= 5:
        return SequenceMatcher(None, na, nb).ratio() >= 0.88
    return False


def clean_messages(messages: list[RawMessage]) -> list[RawMessage]:
    """
    Non-destructive cleaning (PRD 7.3):
    Marks msg_type, is_dropped, drop_reason while keeping raw messages intact.
    Drops from style analysis: recalled, system, adjacent OCR duplicates,
    forwarded long texts/links, garbled OCR.
    Preserves voice & emoji as non-text markers without guessing content.
    """
    cleaned: list[RawMessage] = []
    recent_window: list[tuple[str, str]] = []  # (speaker, text)

    for msg in messages:
        m = msg.model_copy(deep=True)
        # Respect explicit user deletion or non-chat marking
        if m.user_edited and m.is_dropped:
            cleaned.append(m)
            continue

        m.msg_type = classify_message_type(m.text)
        m.is_dropped = False
        m.drop_reason = None

        if m.msg_type == MessageType.RECALLED:
            m.is_dropped = True
            m.drop_reason = "recalled"
        elif m.msg_type == MessageType.SYSTEM:
            m.is_dropped = True
            m.drop_reason = "system"
        elif m.msg_type == MessageType.FORWARD:
            m.is_dropped = True
            m.drop_reason = "forwarded_long_text"
        elif m.msg_type == MessageType.LINK:
            m.is_dropped = True
            m.drop_reason = "link_or_card"
        elif m.msg_type == MessageType.UNRECOGNIZED:
            m.is_dropped = True
            m.drop_reason = "garbled_ocr"
            m.is_suspicious = True
        elif m.msg_type in (MessageType.VOICE, MessageType.EMOJI, MessageType.IMAGE):
            # Keep in timeline as non-text event, excluded from text style counts
            m.is_dropped = False
            m.drop_reason = None
        else:
            # Check for OCR overlap duplicate in the last 6 messages
            is_dup = False
            for prev_sp, prev_txt in recent_window[-6:]:
                if prev_sp == m.speaker.value and _is_near_duplicate(prev_txt, m.text):
                    # Allow genuine short single-char repeats like "嗯" if separated,
                    # only drop near-duplicates with >=4 chars or immediate identical repeat
                    if len(_normalize_for_dedup(m.text)) >= 4 or (
                        recent_window and recent_window[-1] == (m.speaker.value, m.text)
                    ):
                        is_dup = True
                        break
            if is_dup:
                m.is_dropped = True
                m.drop_reason = "duplicate_ocr"
            else:
                recent_window.append((m.speaker.value, m.text))

        cleaned.append(m)

    return cleaned


def is_valid_style_text(msg: RawMessage) -> bool:
    """PRD 6.5: valid text excludes system, recalled, pure emoji/image, voice, forwarded long text, dropped."""
    return (
        not msg.is_dropped
        and msg.msg_type == MessageType.TEXT
        and bool(msg.text.strip())
    )
