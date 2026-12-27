from __future__ import annotations

from collections import Counter
from typing import Optional

from app.cleaner import is_valid_style_text
from app.models import GuardrailIssue, RawMessage, Speaker

MIN_STABLE_FRIEND_MESSAGES = 30
MAX_UNCERTAIN_BATCH = 5


def detect_group_chat(messages: list[RawMessage]) -> Optional[GuardrailIssue]:
    """PRD Section 9.1: Block if clearly more than two speakers (group chat)."""
    raw_names = [
        m.speaker_raw.strip()
        for m in messages
        if m.speaker_raw
        and m.speaker_raw.strip() not in ("我", "自己", "me", "user", "对方", "未知")
        and not m.is_dropped
    ]
    counts = Counter(raw_names)
    # Ignore single-occurrence OCR typos; flag if >=2 distinct non-user names appear >=2 times
    significant_others = [name for name, cnt in counts.items() if cnt >= 2]
    if len(significant_others) >= 2:
        return GuardrailIssue(
            code="GROUP_CHAT_DETECTED",
            blocking=True,
            message="这里好像不止你们两个人。请上传只有你们两个人的聊天。",
            details={"detected_speakers": significant_others},
        )
    return None


def detect_speaker_conflict(
    messages: list[RawMessage], right_side_is: Optional[str]
) -> Optional[GuardrailIssue]:
    """
    PRD Section 9.3: Block if user's side choice conflicts with observed bubble labels
    or if identity is not confirmed.
    """
    if not right_side_is:
        return GuardrailIssue(
            code="IDENTITY_UNCONFIRMED",
            blocking=True,
            message="请先确认右边这些气泡是不是你说的。",
        )

    if right_side_is == "uncertain":
        unknowns = [m for m in messages if m.speaker == Speaker.UNKNOWN and not m.is_dropped]
        if unknowns:
            return GuardrailIssue(
                code="SPEAKER_UNCERTAIN",
                blocking=True,
                message="还有几句分不清是谁说的，请先点选确认一下。",
                details={"uncertain_ids": [m.id for m in unknowns[:MAX_UNCERTAIN_BATCH]]},
            )

    # Check reversal conflict when both bubble_side and explicit raw speaker ("我") exist
    right_labeled_me = sum(
        1 for m in messages if m.bubble_side == "right" and m.speaker_raw == "我"
    )
    left_labeled_me = sum(
        1 for m in messages if m.bubble_side == "left" and m.speaker_raw == "我"
    )
    if right_side_is == "friend" and right_labeled_me >= 5 and left_labeled_me == 0:
        return GuardrailIssue(
            code="SPEAKER_REVERSED_CONFLICT",
            blocking=True,
            message="你选的左右方向和聊天画面里的位置对不上，请再确认一次哪边是你说的。",
        )
    if right_side_is == "me" and left_labeled_me >= 5 and right_labeled_me == 0:
        return GuardrailIssue(
            code="SPEAKER_REVERSED_CONFLICT",
            blocking=True,
            message="你选的左右方向和聊天画面里的位置对不上，请再确认一次哪边是你说的。",
        )

    return None


def evaluate_pre_generation_guardrails(
    messages: list[RawMessage],
    right_side_is: Optional[str],
    consent_personal_only: bool,
    allow_coarse: bool = True,
) -> list[GuardrailIssue]:
    """Runs all PRD Section 6.5 & Section 9 checks before persona generation."""
    issues: list[GuardrailIssue] = []

    if not messages:
        issues.append(
            GuardrailIssue(
                code="NO_USABLE_TEXT",
                blocking=True,
                message="能用的聊天内容太少了。请再传一些截图或一段录屏。",
            )
        )
        return issues

    group_issue = detect_group_chat(messages)
    if group_issue:
        issues.append(group_issue)

    conflict_issue = detect_speaker_conflict(messages, right_side_is)
    if conflict_issue:
        issues.append(conflict_issue)

    if not consent_personal_only:
        issues.append(
            GuardrailIssue(
                code="CONSENT_REQUIRED",
                blocking=True,
                message="请先勾选「我知道，只给我自己用」。",
            )
        )

    # Check unresolved unknown speakers (cap to 5 per prompt batch)
    unknowns = [
        m for m in messages if m.speaker == Speaker.UNKNOWN and is_valid_style_text(m)
    ]
    if unknowns and not any(i.code == "SPEAKER_UNCERTAIN" for i in issues):
        issues.append(
            GuardrailIssue(
                code="SPEAKER_UNCERTAIN",
                blocking=True,
                message="有几句不太确定是谁说的，请帮忙点一下「是我说的」或「是对方说的」。",
                details={
                    "uncertain_count": len(unknowns),
                    "uncertain_ids": [m.id for m in unknowns[:MAX_UNCERTAIN_BATCH]],
                },
            )
        )

    valid_all = [m for m in messages if is_valid_style_text(m)]
    valid_friend = [m for m in valid_all if m.speaker == Speaker.FRIEND]

    if len(valid_all) < 3 or len(valid_friend) == 0:
        issues.append(
            GuardrailIssue(
                code="NO_USABLE_TEXT",
                blocking=True,
                message="能用的聊天内容太少了。请再传一些截图或一段录屏。",
                details={"valid_total": len(valid_all), "valid_friend": len(valid_friend)},
            )
        )
        return issues

    if len(valid_friend) < MIN_STABLE_FRIEND_MESSAGES:
        shortfall = MIN_STABLE_FRIEND_MESSAGES - len(valid_friend)
        issues.append(
            GuardrailIssue(
                code="INSUFFICIENT_MESSAGES",
                blocking=not allow_coarse,
                message=(
                    f"对方的话现在有 {len(valid_friend)} 条，还差 {shortfall} 条，才能做出比较稳定的样子。"
                    "你可以再补一些截图，也可以先聊一个大概的版本。"
                ),
                details={
                    "current_count": len(valid_friend),
                    "target_count": MIN_STABLE_FRIEND_MESSAGES,
                    "shortfall": shortfall,
                    "is_coarse": True,
                },
            )
        )

    return issues
