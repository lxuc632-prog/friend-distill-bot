from __future__ import annotations

import base64
import os
import re
import uuid
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Optional

import cv2
import httpx
import numpy as np

from app.models import MessageType, RawMessage, Speaker

TIME_BRACKET_RE = re.compile(r"^\[([^\]]+)\]$")
MONTH_RE = re.compile(r"(\d{1,2})月")
SPEAKER_LINE_RE = re.compile(r"^([^:\n：]{1,16})[:：]\s*(.*)$")


@dataclass
class FrameQuality:
    is_blurry: bool
    sharpness_score: float
    likely_chat: bool
    has_keyboard_or_panel: bool


def assess_frame_quality(image_bgr: np.ndarray) -> FrameQuality:
    """
    Lightweight CV heuristics (Tech Spec Step 2 & PRD 6.2/6.3):
    - Laplacian variance for blurriness.
    - Lower-half high-edge-density check for on-screen keyboard / emoji panel.
    - Background uniformity check for typical WeChat light/dark chat background.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    is_blurry = sharpness < 35.0

    h, w = gray.shape[:2]
    # Check background ratio (WeChat chat background is typically flat light #EDEDED or dark #111111)
    hist = cv2.calcHist([gray], [0], None, [32], [0, 256]).flatten()
    dominant_bin_ratio = float(hist.max() / max(hist.sum(), 1.0))
    likely_chat = dominant_bin_ratio >= 0.22 and h >= 200 and w >= 150

    # Bottom 38% high-frequency edge density suggests soft keyboard or sticker tray
    bottom_region = gray[int(h * 0.62) :, :]
    edges = cv2.Canny(bottom_region, 50, 150)
    edge_density = float(np.mean(edges > 0))
    has_keyboard_or_panel = edge_density > 0.19

    return FrameQuality(
        is_blurry=is_blurry,
        sharpness_score=sharpness,
        likely_chat=likely_chat,
        has_keyboard_or_panel=has_keyboard_or_panel,
    )


def extract_keyframes_from_video(
    video_path: str | Path,
    output_dir: str | Path,
    base_interval_sec: float = 0.8,
    fast_scroll_interval_sec: float = 0.25,
    max_frames: int = 120,
) -> tuple[list[Path], list[str]]:
    """
    Adaptive frame extraction for WeChat screen recordings (Tech Spec Step 2 & PRD 6.3):
    - Samples denser when scroll motion is fast.
    - Drops near-identical adjacent frames.
    - Filters out blurry frames and keyboard/emoji-panel frames.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("这些文件打不开，请重新从相册里选聊天截图或录屏。")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: list[Path] = []
    warnings: list[str] = []
    prev_small: Optional[np.ndarray] = None
    frame_idx = 0
    next_sample_idx = 0

    try:
        while len(saved_paths) < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx < next_sample_idx:
                frame_idx += 1
                continue

            small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 280))
            diff_score = 100.0
            if prev_small is not None:
                diff_score = float(np.mean(cv2.absdiff(small, prev_small)))
                if diff_score < 2.5:
                    # Near-identical frame, skip and keep normal interval
                    next_sample_idx = frame_idx + max(1, int(fps * base_interval_sec))
                    frame_idx += 1
                    continue

            quality = assess_frame_quality(frame)
            if quality.likely_chat and not quality.is_blurry:
                if quality.has_keyboard_or_panel:
                    # Crop out bottom keyboard area instead of losing top messages
                    h = frame.shape[0]
                    frame = frame[: int(h * 0.62), :]
                out_path = out_dir / f"frame_{len(saved_paths):04d}.jpg"
                cv2.imwrite(str(out_path), frame)
                saved_paths.append(out_path)
                prev_small = small

            # Adaptive sampling: fast scroll -> denser sampling
            interval = fast_scroll_interval_sec if diff_score > 14.0 else base_interval_sec
            next_sample_idx = frame_idx + max(1, int(fps * interval))
            frame_idx += 1
    finally:
        cap.release()

    if not saved_paths:
        warnings.append("这张看不清，或者不像聊天截图。请换一张更清楚的。")
    return saved_paths, warnings


class OcrEngine:
    """
    Specialized OCR engine wrapper (Tech Spec Step 3):
    Prefers local dedicated OCR (RapidOCR / PaddleOCR) so we don't send every frame to an LLM.
    Only blurry or left/right-ambiguous frames fall back to a Vision LLM if configured.
    """

    def __init__(self) -> None:
        self._rapid_ocr = None
        self._paddle_ocr = None
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore

            self._rapid_ocr = RapidOCR()
        except Exception:
            try:
                from paddleocr import PaddleOCR  # type: ignore

                self._paddle_ocr = PaddleOCR(use_angle_cls=True, lang="ch", show_log=False)
            except Exception:
                pass

    @property
    def has_local_ocr(self) -> bool:
        return self._rapid_ocr is not None or self._paddle_ocr is not None

    def ocr_image(self, image_path: str | Path) -> tuple[list[dict[str, Any]], bool]:
        """
        Returns (lines, needs_vlm_fallback).
        Each line dict: {text, bbox: [x1, y1, x2, y2], score, image_width}.
        """
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError("这些文件打不开，请重新从相册里选聊天截图或录屏。")

        h, w = img.shape[:2]
        quality = assess_frame_quality(img)
        if not quality.likely_chat:
            return [], True

        lines: list[dict[str, Any]] = []
        if self._rapid_ocr is not None:
            result, _ = self._rapid_ocr(str(image_path))
            if result:
                for box, text, score in result:
                    xs = [int(p[0]) for p in box]
                    ys = [int(p[1]) for p in box]
                    lines.append(
                        {
                            "text": text.strip(),
                            "bbox": [min(xs), min(ys), max(xs), max(ys)],
                            "score": float(score),
                            "image_width": w,
                        }
                    )
        elif self._paddle_ocr is not None:
            result = self._paddle_ocr.ocr(str(image_path), cls=True)
            for page in result or []:
                for box, (text, score) in page or []:
                    xs = [int(p[0]) for p in box]
                    ys = [int(p[1]) for p in box]
                    lines.append(
                        {
                            "text": text.strip(),
                            "bbox": [min(xs), min(ys), max(xs), max(ys)],
                            "score": float(score),
                            "image_width": w,
                        }
                    )
        else:
            # No local OCR package installed -> try Vision LLM if configured
            vlm_lines = self._vision_llm_fallback(image_path, w, h)
            return vlm_lines, (len(vlm_lines) == 0)

        avg_score = float(np.mean([l["score"] for l in lines])) if lines else 0.0
        needs_fallback = quality.is_blurry or avg_score < 0.65
        if needs_fallback:
            vlm_lines = self._vision_llm_fallback(image_path, w, h)
            if vlm_lines:
                return vlm_lines, False
        return lines, needs_fallback

    def _vision_llm_fallback(
        self, image_path: str | Path, width: int, height: int
    ) -> list[dict[str, Any]]:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            return []
        base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        model = os.getenv("VISION_MODEL") or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        b64 = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
        prompt = (
            "这是一张微信聊天截图。请按从上到下顺序输出每条消息，每行严格用格式："
            "[LEFT] 文字 或 [RIGHT] 文字 或 [TIME] 时间。不要编造看不清的字。"
        )
        try:
            resp = httpx.post(
                f"{base_url}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": model,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                                },
                            ],
                        }
                    ],
                    "temperature": 0.0,
                },
                timeout=30.0,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
        except Exception:
            return []

        parsed: list[dict[str, Any]] = []
        y_cursor = int(height * 0.1)
        for raw_line in content.splitlines():
            s = raw_line.strip()
            if s.startswith("[LEFT]"):
                txt = s[6:].strip()
                parsed.append(
                    {
                        "text": txt,
                        "bbox": [int(width * 0.12), y_cursor, int(width * 0.55), y_cursor + 30],
                        "score": 0.85,
                        "image_width": width,
                        "forced_side": "left",
                    }
                )
            elif s.startswith("[RIGHT]"):
                txt = s[7:].strip()
                parsed.append(
                    {
                        "text": txt,
                        "bbox": [int(width * 0.45), y_cursor, int(width * 0.88), y_cursor + 30],
                        "score": 0.85,
                        "image_width": width,
                        "forced_side": "right",
                    }
                )
            elif s.startswith("[TIME]"):
                txt = s[6:].strip()
                parsed.append(
                    {
                        "text": f"[{txt}]",
                        "bbox": [int(width * 0.4), y_cursor, int(width * 0.6), y_cursor + 20],
                        "score": 0.9,
                        "image_width": width,
                        "forced_side": "center",
                    }
                )
            y_cursor += 40
        return parsed


def ocr_lines_to_messages(
    ocr_lines: list[dict[str, Any]],
    source_file: str,
    start_index: int = 0,
    right_side_is: str = "me",
) -> list[RawMessage]:
    """Convert OCR text boxes into RawMessages using left/right bubble geometry."""
    messages: list[RawMessage] = []
    current_time: Optional[str] = None
    idx = start_index

    for item in ocr_lines:
        txt = item.get("text", "").strip()
        if not txt:
            continue
        bbox = item.get("bbox") or [0, 0, 100, 30]
        w = max(int(item.get("image_width", 1000)), 1)
        x_center = (bbox[0] + bbox[2]) / 2.0 / w
        forced_side = item.get("forced_side")

        # Center time header
        if forced_side == "center" or (
            0.35 <= x_center <= 0.65 and re.search(r"(\d{1,2}:\d{2}|月\d{1,2}日|昨天)", txt)
        ):
            current_time = txt.strip("[]")
            continue

        if forced_side in ("left", "right"):
            side = forced_side
        elif x_center <= 0.44:
            side = "left"
        elif x_center >= 0.56:
            side = "right"
        else:
            side = None

        speaker = Speaker.UNKNOWN
        is_suspicious = side is None or float(item.get("score", 1.0)) < 0.72
        if side == "right":
            speaker = Speaker.USER if right_side_is == "me" else (
                Speaker.FRIEND if right_side_is == "friend" else Speaker.UNKNOWN
            )
        elif side == "left":
            speaker = Speaker.FRIEND if right_side_is == "me" else (
                Speaker.USER if right_side_is == "friend" else Speaker.UNKNOWN
            )

        messages.append(
            RawMessage(
                id=f"m_{uuid.uuid4().hex[:10]}",
                order_index=idx,
                timestamp_raw=current_time,
                month_key=_extract_month_key(current_time),
                bubble_side=side,
                speaker=speaker,
                msg_type=MessageType.TEXT,
                text=txt,
                source_file=source_file,
                bbox=bbox,
                is_suspicious=is_suspicious,
            )
        )
        idx += 1
    return messages


def align_and_deduplicate_batches(
    frame_batches: list[list[RawMessage]],
) -> tuple[list[RawMessage], int]:
    """
    Tech Spec Step 5 & PRD 6.2:
    Aligns adjacent screenshots/frames using overlapping message subsequences.
    Removes overlapping messages; marks `gap_before=True` if no overlap is found
    rather than fabricating missing content.
    """
    merged: list[RawMessage] = []
    gap_count = 0

    for batch in frame_batches:
        if not batch:
            continue
        if not merged:
            merged.extend(batch)
            continue

        tail = merged[-min(12, len(merged)) :]
        max_overlap = min(len(tail), len(batch))
        matched_k = 0

        for k in range(max_overlap, 0, -1):
            tail_slice = [m.text.strip() for m in tail[-k:]]
            head_slice = [m.text.strip() for m in batch[:k]]
            sim = SequenceMatcher(None, "".join(tail_slice), "".join(head_slice)).ratio()
            if sim >= 0.82:
                matched_k = k
                break

        if matched_k > 0:
            merged.extend(batch[matched_k:])
        else:
            batch[0].gap_before = True
            gap_count += 1
            merged.extend(batch)

    for i, m in enumerate(merged):
        m.order_index = i
    return merged, gap_count


def _extract_month_key(ts: Optional[str]) -> Optional[str]:
    if not ts:
        return None
    m = MONTH_RE.search(ts)
    if m:
        return f"{int(m.group(1)):02d}月"
    if "昨天" in ts or "今天" in ts:
        return "最近"
    return None


def parse_wechat_text(
    raw_text: str,
    source_file: str = "pasted_text.txt",
    right_side_is: str = "me",
) -> tuple[list[RawMessage], Optional[str]]:
    """
    Secondary text input parser (Tech Spec Step 1 & PRD 6.1):
    Parses text chat logs such as `刘厚霖聊天记录_2026-06-25至最近.txt` or WeChat mail exports.
    Returns (messages, inferred_friend_name).
    """
    messages: list[RawMessage] = []
    current_time: Optional[str] = None
    inferred_friend: Optional[str] = None
    idx = 0

    lines = raw_text.splitlines()
    # Skip header preamble lines if present
    start_line = 0
    for i, line in enumerate(lines[:10]):
        if TIME_BRACKET_RE.match(line.strip()) or SPEAKER_LINE_RE.match(line.strip()):
            # Avoid matching metadata header like "范围：..." or "来源：..."
            if not line.strip().startswith(("范围", "来源", "格式", "日期", "主笔")):
                start_line = i
                break

    for line in lines[start_line:]:
        s = line.strip()
        if not s:
            continue

        tm = TIME_BRACKET_RE.match(s)
        if tm:
            inner = tm.group(1).strip()
            # Some lines use [...] for non-time brackets; check if it looks like a timestamp
            if re.search(r"(\d{1,2}月|\d{1,2}:\d{2}|昨天|今天|\d{4}-\d{2})", inner):
                current_time = inner
                continue

        sm = SPEAKER_LINE_RE.match(s)
        if sm:
            sp_raw = sm.group(1).strip()
            text_body = sm.group(2).strip()
            if not text_body:
                continue

            if sp_raw in ("我", "自己", "me", "Me", "USER", "user"):
                bubble_side = "right"
                speaker = (
                    Speaker.USER
                    if right_side_is == "me"
                    else (Speaker.FRIEND if right_side_is == "friend" else Speaker.UNKNOWN)
                )
            else:
                bubble_side = "left"
                if inferred_friend is None:
                    inferred_friend = sp_raw
                speaker = (
                    Speaker.FRIEND
                    if right_side_is == "me"
                    else (Speaker.USER if right_side_is == "friend" else Speaker.UNKNOWN)
                )

            messages.append(
                RawMessage(
                    id=f"m_{uuid.uuid4().hex[:10]}",
                    order_index=idx,
                    timestamp_raw=current_time,
                    month_key=_extract_month_key(current_time),
                    speaker_raw=sp_raw,
                    bubble_side=bubble_side,
                    speaker=speaker,
                    msg_type=MessageType.TEXT,
                    text=text_body,
                    source_file=source_file,
                )
            )
            idx += 1

    return messages, inferred_friend


def apply_speaker_side_mapping(
    messages: list[RawMessage], right_side_is: str, bubble_fixes: Optional[dict[str, str]] = None
) -> list[RawMessage]:
    """Apply confirmed left/right mapping plus any explicit per-bubble user overrides."""
    fixes = bubble_fixes or {}
    updated: list[RawMessage] = []
    for msg in messages:
        m = msg.model_copy(deep=True)
        if m.id in fixes:
            val = fixes[m.id]
            if val == "user":
                m.speaker = Speaker.USER
                m.is_suspicious = False
                m.user_edited = True
            elif val == "friend":
                m.speaker = Speaker.FRIEND
                m.is_suspicious = False
                m.user_edited = True
            elif val in ("delete", "not_chat"):
                m.is_dropped = True
                m.drop_reason = f"user_{val}"
                m.user_edited = True
        elif not m.user_edited:
            if m.bubble_side == "right":
                m.speaker = (
                    Speaker.USER
                    if right_side_is == "me"
                    else (Speaker.FRIEND if right_side_is == "friend" else Speaker.UNKNOWN)
                )
            elif m.bubble_side == "left":
                m.speaker = (
                    Speaker.FRIEND
                    if right_side_is == "me"
                    else (Speaker.USER if right_side_is == "friend" else Speaker.UNKNOWN)
                )
        updated.append(m)
    return updated
