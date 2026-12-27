from __future__ import annotations

import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.analyzer import compile_persona_config
from app.chat_engine import (
    apply_feedback_and_revise,
    check_llm_health,
    generate_chat_reply,
    run_blind_evaluation,
)
from app.cleaner import clean_messages, is_valid_style_text
from app.guardrails import MAX_UNCERTAIN_BATCH, evaluate_pre_generation_guardrails
from app.ingestion import (
    OcrEngine,
    align_and_deduplicate_batches,
    apply_speaker_side_mapping,
    extract_keyframes_from_video,
    ocr_lines_to_messages,
    parse_wechat_text,
)
from app.models import (
    BubbleUpdateRequest,
    ChatRequest,
    FeedbackRequest,
    IdentityConfirmRequest,
    SessionStatus,
)
from app.storage import StorageManager

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="好友蒸馏 Bot", version="0.1.0")
storage = StorageManager(base_dir=BASE_DIR / "data")
ocr_engine = OcrEngine()

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_home() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/llm-health")
def llm_health() -> dict:
    return check_llm_health()


@app.post("/api/sessions/upload")
async def upload_chat(
    input_mode: str = Form(...),  # "video" | "screenshots" | "text"
    user_id: str = Form("local_user"),
    pasted_text: Optional[str] = Form(None),
    files: list[UploadFile] = File(default=[]),
) -> dict:
    session_id = f"s_{uuid.uuid4().hex[:12]}"
    upload_dir = storage.session_upload_dir(user_id, session_id)
    storage.create_session(
        session_id=session_id,
        user_id=user_id,
        input_mode=input_mode,
        status=SessionStatus.UPLOADED,
    )

    warnings: list[str] = []
    inferred_friend: Optional[str] = None
    raw_messages = []

    try:
        if input_mode == "text":
            text_content = pasted_text or ""
            if files:
                first = files[0]
                content_bytes = await first.read()
                saved_path = upload_dir / (first.filename or "chat.txt")
                saved_path.write_bytes(content_bytes)
                text_content = content_bytes.decode("utf-8", errors="ignore")
            if not text_content.strip():
                raise ValueError("这些文件打不开，请重新从相册里选聊天截图或录屏。")
            raw_messages, inferred_friend = parse_wechat_text(
                text_content, source_file=files[0].filename if files else "pasted_text.txt"
            )

        elif input_mode == "video":
            if not files:
                raise ValueError("请先选择一段聊天录屏。")
            vid = files[0]
            vid_path = upload_dir / (vid.filename or "screen_record.mp4")
            vid_path.write_bytes(await vid.read())
            frames, vid_warnings = extract_keyframes_from_video(
                vid_path, upload_dir / "frames"
            )
            warnings.extend(vid_warnings)
            batches = []
            for fp in frames:
                lines, needs_fb = ocr_engine.ocr_image(fp)
                if needs_fb and not lines:
                    continue
                batches.append(ocr_lines_to_messages(lines, source_file=fp.name))
            raw_messages, gap_count = align_and_deduplicate_batches(batches)
            if gap_count > 0:
                warnings.append("中间可能缺了一段。可以继续，也可以补传一段接得上的录屏。")

        elif input_mode == "screenshots":
            if not files:
                raise ValueError("请至少选择一张聊天截图。")
            if len(files) <= 2:
                warnings.append("现在的记录太短，做出来的可能只像最近几句，不像这个人平时的样子。")
            batches = []
            for idx, img_file in enumerate(files):
                img_path = upload_dir / f"shot_{idx:03d}_{img_file.filename or 'img.png'}"
                img_path.write_bytes(await img_file.read())
                lines, needs_fb = ocr_engine.ocr_image(img_path)
                if needs_fb and not lines:
                    warnings.append(f"「{img_file.filename or f'第{idx+1}张'}」看不清，或者不像聊天截图。")
                    continue
                batches.append(ocr_lines_to_messages(lines, source_file=img_path.name))
            raw_messages, gap_count = align_and_deduplicate_batches(batches)
            if gap_count > 0:
                warnings.append("相邻截图之间可能缺了一段。可以继续，也可以补一张接得上的截图。")
        else:
            raise ValueError("不支持的上传方式。")
    except ValueError as e:
        storage.update_session(session_id, status=SessionStatus.FAILED)
        raise HTTPException(status_code=400, detail=str(e)) from e

    cleaned = clean_messages(raw_messages)
    storage.save_messages(session_id, cleaned)

    # Preview bubbles for "右边这些气泡，是你说的吗？"
    valid_right = [
        m for m in cleaned if m.bubble_side == "right" and is_valid_style_text(m)
    ][:3]
    valid_left = [
        m for m in cleaned if m.bubble_side == "left" and is_valid_style_text(m)
    ][:3]
    uncertain = [
        m for m in cleaned if m.is_suspicious and is_valid_style_text(m)
    ][:MAX_UNCERTAIN_BATCH]

    storage.update_session(
        session_id,
        friend_name=inferred_friend,
        status=SessionStatus.NEEDS_IDENTITY,
        progress_step=1,
        progress_label="正在看你上传的聊天",
        metadata={"warnings": warnings},
    )

    return {
        "session_id": session_id,
        "status": SessionStatus.NEEDS_IDENTITY.value,
        "inferred_friend_name": inferred_friend,
        "total_messages": len(cleaned),
        "valid_text_count": sum(1 for m in cleaned if is_valid_style_text(m)),
        "preview_right": [m.model_dump() for m in valid_right],
        "preview_left": [m.model_dump() for m in valid_left],
        "uncertain_bubbles": [m.model_dump() for m in uncertain],
        "warnings": warnings,
        "ocr_available": ocr_engine.has_local_ocr,
    }


@app.post("/api/sessions/{session_id}/confirm-identity")
def confirm_identity(session_id: str, req: IdentityConfirmRequest) -> dict:
    session = storage.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="找不到这条记录。")

    messages = storage.get_messages(session_id)
    updated_msgs = apply_speaker_side_mapping(
        messages, right_side_is=req.right_side_is, bubble_fixes=req.bubble_fixes
    )
    cleaned = clean_messages(updated_msgs)
    storage.save_messages(session_id, cleaned)

    issues = evaluate_pre_generation_guardrails(
        messages=cleaned,
        right_side_is=req.right_side_is,
        consent_personal_only=req.consent_personal_only,
        allow_coarse=True,
    )
    blocking = [i for i in issues if i.blocking]

    status = SessionStatus.BLOCKED if blocking else SessionStatus.UPLOADED
    storage.update_session(
        session_id,
        friend_name=req.friend_name.strip(),
        right_side_is=req.right_side_is,
        consent_personal_only=req.consent_personal_only,
        status=status,
        progress_step=2,
        progress_label="正在分清哪些是你说的，哪些是对方说的",
        guardrail_issues=[i.model_dump() for i in issues],
    )

    return {
        "session_id": session_id,
        "can_generate": len(blocking) == 0,
        "issues": [i.model_dump() for i in issues],
    }


@app.post("/api/sessions/{session_id}/generate")
def generate_bot(session_id: str, allow_coarse: bool = True) -> dict:
    session = storage.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="找不到这条记录。")

    messages = storage.get_messages(session_id)
    issues = evaluate_pre_generation_guardrails(
        messages=messages,
        right_side_is=session.get("right_side_is"),
        consent_personal_only=bool(session.get("consent_personal_only")),
        allow_coarse=allow_coarse,
    )
    blocking = [i for i in issues if i.blocking]
    if blocking:
        storage.update_session(
            session_id,
            status=SessionStatus.BLOCKED,
            guardrail_issues=[i.model_dump() for i in issues],
        )
        raise HTTPException(
            status_code=400,
            detail={
                "message": blocking[0].message,
                "issues": [i.model_dump() for i in issues],
            },
        )

    storage.update_session(
        session_id,
        status=SessionStatus.GENERATING,
        progress_step=3,
        progress_label="正在了解对方平时怎么回你",
    )

    friend_name = session.get("friend_name") or "好友"
    persona = compile_persona_config(messages, friend_name=friend_name, use_llm=True)
    storage.save_persona(session_id, persona)

    storage.update_session(
        session_id,
        status=SessionStatus.READY,
        progress_step=4,
        progress_label="正在准备对话",
        guardrail_issues=[i.model_dump() for i in issues],
    )

    return {
        "session_id": session_id,
        "status": SessionStatus.READY.value,
        "friend_name": friend_name,
        "is_coarse": persona.stats.is_coarse,
        "notices": [
            n
            for n in [
                next((i.message for i in issues if i.code == "INSUFFICIENT_MESSAGES"), None),
                persona.stats.short_timespan_warning,
                persona.stats.recent_drop_warning,
            ]
            if n
        ],
        "stats_summary": {
            "friend_valid_text_count": persona.stats.friend_valid_text_count,
            "user_valid_text_count": persona.stats.user_valid_text_count,
            "date_range": [
                persona.stats.date_range_start,
                persona.stats.date_range_end,
            ],
            "monthly_friend_counts": persona.stats.monthly_friend_counts,
        },
    }


@app.get("/api/bots/{session_id}/messages")
def list_bot_messages(session_id: str, limit: int = 80, offset: int = 0) -> dict:
    """Allow users to inspect and fix ANY bubble's speaker/text after generation (PRD 6.4)."""
    messages = storage.get_messages(session_id)
    active = [m for m in messages if not m.is_dropped]
    page = active[offset : offset + limit]
    return {
        "total": len(active),
        "messages": [m.model_dump() for m in page],
    }


@app.patch("/api/bots/{session_id}/messages/{msg_id}")
def update_bubble(session_id: str, msg_id: str, req: BubbleUpdateRequest) -> dict:
    """PRD 6.4: User can edit any bubble's speaker, text, or delete/mark not chat."""
    session = storage.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="找不到这条记录。")

    messages = storage.get_messages(session_id)
    target = next((m for m in messages if m.id == msg_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="找不到这条消息。")

    if req.speaker is not None:
        target.speaker = req.speaker
        target.is_suspicious = False
    if req.text is not None:
        target.text = req.text.strip()
    if req.action in ("delete", "not_chat"):
        target.is_dropped = True
        target.drop_reason = f"user_{req.action}"
    target.user_edited = True

    storage.update_message(session_id, target)

    # Recompile persona cleanly so fixed speaker immediately reflects in chat
    if session.get("status") == SessionStatus.READY.value:
        refreshed = storage.get_messages(session_id)
        persona = compile_persona_config(
            refreshed, friend_name=session.get("friend_name") or "好友", use_llm=False
        )
        storage.save_persona(session_id, persona)

    return {"updated": target.model_dump()}


@app.post("/api/bots/{session_id}/chat")
def chat_with_bot(session_id: str, req: ChatRequest) -> dict:
    persona = storage.get_persona(session_id)
    if not persona:
        raise HTTPException(status_code=404, detail="请先生成好友对话。")

    history = storage.get_chat_turns(session_id)
    turn = generate_chat_reply(
        user_message=req.message,
        persona=persona,
        history_turns=history,
        companion_mode=req.companion_mode,
    )
    storage.save_chat_turn(session_id, turn)

    # PRD 8.1: If user asks "你温柔一点", offer separate companion preference toggle
    offer_companion_toggle = (
        turn.scene_id == "ask_gentler" and not req.companion_mode
    )

    return {
        "turn": turn.model_dump(),
        "offer_companion_toggle": offer_companion_toggle,
        "companion_note": (
            "如果你知道他本人不会这样，但希望我按更温柔的方式回你，可以切换到「陪伴偏好」（与本人风格分开）。"
            if offer_companion_toggle
            else None
        ),
    }


@app.post("/api/bots/{session_id}/feedback")
def submit_feedback(session_id: str, req: FeedbackRequest) -> dict:
    persona = storage.get_persona(session_id)
    turn = storage.get_chat_turn(session_id, req.turn_id)
    if not persona or not turn:
        raise HTTPException(status_code=404, detail="找不到对应的对话记录。")

    history = storage.get_chat_turns(session_id)
    updated_persona, revised_turn, comparisons = apply_feedback_and_revise(
        feedback=req, turn=turn, persona=persona, all_history_turns=history
    )
    storage.save_persona(session_id, updated_persona)
    storage.save_feedback(session_id, req.turn_id, req.model_dump())
    if revised_turn:
        storage.save_chat_turn(session_id, revised_turn)

    return {
        "saved": True,
        "revised_turn": revised_turn.model_dump() if revised_turn else None,
        "comparisons": comparisons,
    }


@app.post("/api/bots/{session_id}/evaluate")
def evaluate_bot(session_id: str) -> dict:
    persona = storage.get_persona(session_id)
    if not persona:
        raise HTTPException(status_code=404, detail="请先生成好友对话。")
    return run_blind_evaluation(persona)


@app.delete("/api/bots/{session_id}")
def delete_bot(session_id: str) -> dict:
    """PRD 11.5: User can delete uploaded records and generated bot."""
    deleted = storage.delete_session(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="找不到这条记录。")
    return {"deleted": True, "message": "已删除上传的聊天记录和生成的对话。"}
