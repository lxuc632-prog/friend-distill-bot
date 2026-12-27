from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class Speaker(str, Enum):
    USER = "user"
    FRIEND = "friend"
    UNKNOWN = "unknown"


class MessageType(str, Enum):
    TEXT = "text"
    IMAGE = "image"
    VOICE = "voice"
    EMOJI = "emoji"
    LINK = "link"
    FORWARD = "forward"
    RECALLED = "recalled"
    SYSTEM = "system"
    UNRECOGNIZED = "unrecognized"


class SessionStatus(str, Enum):
    UPLOADED = "uploaded"
    NEEDS_IDENTITY = "needs_identity"
    NEEDS_SPEAKER_FIX = "needs_speaker_fix"
    BLOCKED = "blocked"
    GENERATING = "generating"
    READY = "ready"
    FAILED = "failed"


class RawMessage(BaseModel):
    id: str
    order_index: int
    timestamp_raw: Optional[str] = None
    month_key: Optional[str] = None
    speaker_raw: Optional[str] = None
    bubble_side: Optional[str] = None  # "left" | "right" | None
    speaker: Speaker = Speaker.UNKNOWN
    msg_type: MessageType = MessageType.TEXT
    text: str
    source_file: Optional[str] = None
    bbox: Optional[list[int]] = None
    is_suspicious: bool = False
    gap_before: bool = False
    is_dropped: bool = False
    drop_reason: Optional[str] = None
    user_edited: bool = False


class GuardrailIssue(BaseModel):
    code: str
    blocking: bool
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class CatchphraseStat(BaseModel):
    phrase: str
    friend_count: int
    user_count: int
    owner: str  # "friend" | "user" | "shared"


class ConversationStats(BaseModel):
    friend_name: str
    date_range_start: Optional[str] = None
    date_range_end: Optional[str] = None
    total_raw_messages: int = 0
    dropped_messages: int = 0
    friend_valid_text_count: int = 0
    user_valid_text_count: int = 0
    monthly_friend_counts: dict[str, int] = Field(default_factory=dict)
    low_activity_months: list[str] = Field(default_factory=list)
    primary_active_period: Optional[str] = None
    recent_drop_warning: Optional[str] = None
    friend_median_len: float = 0.0
    friend_mean_len: float = 0.0
    friend_short_reply_ratio: float = 0.0
    friend_catchphrases: list[CatchphraseStat] = Field(default_factory=list)
    user_dominant_phrases: list[CatchphraseStat] = Field(default_factory=list)
    nicknames_for_user: list[str] = Field(default_factory=list)
    shared_topics: list[str] = Field(default_factory=list)
    is_coarse: bool = False
    shortfall_to_30: int = 0
    short_timespan_warning: Optional[str] = None
    ocr_suspicious_ratio: float = 0.0


class SceneBranch(BaseModel):
    condition: str
    style_action: str
    count: int = 1
    is_occasional: bool = False
    evidence_quotes: list[dict[str, str]] = Field(default_factory=list)


class SceneRule(BaseModel):
    scene_id: str
    scene_name: str
    summary: str
    branches: list[SceneBranch] = Field(default_factory=list)
    avoid: list[str] = Field(default_factory=list)
    insufficient_evidence: bool = False


class ExchangePair(BaseModel):
    user_text: str
    friend_reply: str
    timestamp_raw: Optional[str] = None
    scene_id: str = "general"


class PersonaConfig(BaseModel):
    friend_name: str
    system_prompt: str
    stats: ConversationStats
    scene_rules: list[SceneRule] = Field(default_factory=list)
    prompt_examples: list[ExchangePair] = Field(default_factory=list)
    heldout_test_pairs: list[ExchangePair] = Field(default_factory=list)
    forbidden_phrases: list[str] = Field(default_factory=list)
    preferred_short_replies: list[str] = Field(default_factory=list)
    rule_revisions: list[dict[str, Any]] = Field(default_factory=list)
    created_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())


class IdentityConfirmRequest(BaseModel):
    friend_name: str = Field(..., min_length=1, max_length=40)
    right_side_is: str = Field(..., pattern="^(me|friend|uncertain)$")
    consent_personal_only: bool
    bubble_fixes: dict[str, str] = Field(default_factory=dict)


class BubbleUpdateRequest(BaseModel):
    speaker: Optional[Speaker] = None
    text: Optional[str] = None
    action: Optional[str] = None  # "delete" | "not_chat" | "edit"


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    companion_mode: bool = False


class ChatTurn(BaseModel):
    turn_id: str
    user_message: str
    bot_reply: str
    scene_id: str
    companion_mode: bool = False
    checker_rewrites: int = 0
    checker_flags: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())


class FeedbackRequest(BaseModel):
    turn_id: str
    verdict: str = Field(..., pattern="^(like|dislike|wont_say)$")
    reasons: list[str] = Field(default_factory=list)
    expected_reply: Optional[str] = None


class EvaluationCaseResult(BaseModel):
    case_id: str
    prompt: str
    reply: str
    is_boundary: bool
    passed: bool
    reasons: list[str] = Field(default_factory=list)
    reference_note: str = ""
