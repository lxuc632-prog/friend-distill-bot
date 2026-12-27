from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict
from statistics import mean, median
from typing import Optional

import httpx

from app.cleaner import is_valid_style_text
from app.models import (
    CatchphraseStat,
    ConversationStats,
    ExchangePair,
    PersonaConfig,
    RawMessage,
    SceneBranch,
    SceneRule,
    Speaker,
)

# Candidate colloquialisms / short replies tracked programmatically by speaker
CANDIDATE_PHRASES = [
    "逆天",
    "哈哈",
    "何意味",
    "好菜啊",
    "好拉啊",
    "拉完了",
    "气死我了",
    "巴巴博一",
    "WOC",
    "woc",
    "怎么了",
    "先说说",
    "我看看",
    "烧心",
    "胆子真是肥嘟嘟",
    "小学生头像",
    "对头",
    "难崩",
    "无语",
    "笑死",
    "牛",
    "离谱",
    "确实",
    "嗯",
    "哦",
    "？",
]

NICKNAME_PATTERNS = [
    "林总",
    "LIN总",
    "Lin总",
    "林桑",
    "林教授",
    "小LIN",
    "小林",
    "奶龙",
    "刘总",
    "哥们",
]

SCENE_KEYWORDS: dict[str, list[str]] = {
    "help_request": ["帮忙", "帮我", "帮个忙", "能不能帮", "帮看看", "代", "找找"],
    "tired": ["好累", "很累", "太累", "累死", "力竭", "没命了"],
    "annoyed_overtime": ["很烦", "烦死", "加班", "气死", "破绷", "崩溃"],
    "cold_or_sad": ["好高冷", "高冷", "好伤心", "伤心", "生疏", "不理我"],
    "demand_initiative": ["主动找我", "主动联系", "维系感情", "怠惰", "不主动"],
    "ask_gentler": ["温柔一点", "温柔点", "安慰我", "哄哄我"],
    "teasing_banter": ["头像", "小学生", "肥", "菜", "下海", "富婆", "川菜", "火锅"],
}


def classify_scene(text: str) -> str:
    s = text.strip()
    for scene_id, kws in SCENE_KEYWORDS.items():
        if any(kw in s for kw in kws):
            return scene_id
    return "general"


def compute_conversation_stats(
    messages: list[RawMessage], friend_name: str
) -> ConversationStats:
    """
    Tech Spec Step 7 & PRD 7.4:
    Pure programmatic statistics — never let the LLM guess counts or catchphrase ownership.
    """
    valid_msgs = [m for m in messages if is_valid_style_text(m)]
    friend_msgs = [m for m in valid_msgs if m.speaker == Speaker.FRIEND]
    user_msgs = [m for m in valid_msgs if m.speaker == Speaker.USER]

    timestamps = [m.timestamp_raw for m in valid_msgs if m.timestamp_raw]
    date_start = timestamps[0] if timestamps else None
    date_end = timestamps[-1] if timestamps else None

    # Monthly distribution for friend
    monthly_counter: Counter[str] = Counter()
    for m in friend_msgs:
        if m.month_key:
            monthly_counter[m.month_key] += 1
    monthly_dict = dict(sorted(monthly_counter.items()))

    # Detect sharp recent drop (PRD 6.5)
    low_months: list[str] = []
    primary_period: Optional[str] = None
    recent_drop_warning: Optional[str] = None
    numeric_months = [
        (k, v) for k, v in monthly_dict.items() if k.endswith("月") and k[:-1].isdigit()
    ]
    if len(numeric_months) >= 3:
        peak_val = max(v for _, v in numeric_months)
        low_months = [k for k, v in numeric_months if v < peak_val * 0.4]
        high_months = [k for k, v in numeric_months if v >= peak_val * 0.5]
        if high_months:
            primary_period = f"{high_months[0]}至{high_months[-1]}"
        if low_months and numeric_months[-1][0] in low_months:
            recent_drop_warning = (
                f"后期（{'、'.join(low_months)}）对方消息明显偏少，人设主要依据 {primary_period or '前期'} 的聊天记录。"
            )

    # Short timespan warning (PRD 6.5)
    distinct_days = {
        re.sub(r"\s+\d{1,2}:\d{2}.*$", "", ts) for ts in timestamps if ts
    }
    short_timespan_warning = None
    if len(friend_msgs) >= 30 and 0 < len(distinct_days) <= 2:
        short_timespan_warning = "这些聊天集中在很短的几天，可能只像那段时间的他。"

    # Length distribution
    friend_lens = [len(m.text.strip()) for m in friend_msgs]
    med_len = float(median(friend_lens)) if friend_lens else 0.0
    avg_len = round(float(mean(friend_lens)), 1) if friend_lens else 0.0
    short_ratio = (
        round(sum(1 for l in friend_lens if l <= 6) / len(friend_lens), 2)
        if friend_lens
        else 0.0
    )

    # Speaker-separated catchphrase attribution
    friend_catchphrases: list[CatchphraseStat] = []
    user_dominant: list[CatchphraseStat] = []
    for phrase in CANDIDATE_PHRASES:
        p_low = phrase.lower()
        f_cnt = sum(1 for m in friend_msgs if p_low in m.text.lower())
        u_cnt = sum(1 for m in user_msgs if p_low in m.text.lower())
        if f_cnt == 0 and u_cnt == 0:
            continue
        if u_cnt >= 2 and u_cnt >= 2 * max(f_cnt, 1) and f_cnt <= 3:
            user_dominant.append(
                CatchphraseStat(
                    phrase=phrase, friend_count=f_cnt, user_count=u_cnt, owner="user"
                )
            )
        elif f_cnt >= 2:
            owner = "friend" if f_cnt > u_cnt * 1.3 or u_cnt == 0 else "shared"
            friend_catchphrases.append(
                CatchphraseStat(
                    phrase=phrase, friend_count=f_cnt, user_count=u_cnt, owner=owner
                )
            )

    friend_catchphrases.sort(key=lambda x: x.friend_count, reverse=True)
    user_dominant.sort(key=lambda x: x.user_count, reverse=True)

    # Nicknames friend uses for user
    nick_counts = Counter()
    for m in friend_msgs:
        for nick in NICKNAME_PATTERNS:
            if nick in m.text:
                nick_counts[nick] += 1
    nicknames = [n for n, c in nick_counts.most_common(6) if c >= 2]

    # Shared topics (high-frequency meaningful 2-4 char tokens)
    topic_terms = [
        "实习",
        "简历",
        "面试",
        "租房",
        "新加坡",
        "香港",
        "NUS",
        "港中文",
        "麦当劳",
        "海底捞",
        "火锅",
        "占卜",
        "关公",
        "妈祖",
        "动漫",
        "论文",
        "秋招",
        "AI",
        "虾皮",
        "奶茶",
    ]
    topic_hits = [
        t
        for t in topic_terms
        if sum(1 for m in valid_msgs if t.lower() in m.text.lower()) >= 4
    ]

    suspicious_ratio = (
        round(sum(1 for m in messages if m.is_suspicious) / max(len(messages), 1), 3)
        if messages
        else 0.0
    )

    shortfall = max(0, 30 - len(friend_msgs))
    return ConversationStats(
        friend_name=friend_name,
        date_range_start=date_start,
        date_range_end=date_end,
        total_raw_messages=len(messages),
        dropped_messages=sum(1 for m in messages if m.is_dropped),
        friend_valid_text_count=len(friend_msgs),
        user_valid_text_count=len(user_msgs),
        monthly_friend_counts=monthly_dict,
        low_activity_months=low_months,
        primary_active_period=primary_period,
        recent_drop_warning=recent_drop_warning,
        friend_median_len=med_len,
        friend_mean_len=avg_len,
        friend_short_reply_ratio=short_ratio,
        friend_catchphrases=friend_catchphrases[:12],
        user_dominant_phrases=user_dominant[:10],
        nicknames_for_user=nicknames,
        shared_topics=topic_hits[:12],
        is_coarse=len(friend_msgs) < 30,
        shortfall_to_30=shortfall,
        short_timespan_warning=short_timespan_warning,
        ocr_suspicious_ratio=suspicious_ratio,
    )


def extract_exchange_pairs(messages: list[RawMessage]) -> list[ExchangePair]:
    """Group consecutive user messages followed by consecutive friend replies into pairs."""
    valid = [m for m in messages if is_valid_style_text(m)]
    pairs: list[ExchangePair] = []
    i = 0
    while i < len(valid):
        if valid[i].speaker != Speaker.USER:
            i += 1
            continue
        user_chunk: list[str] = []
        ts = valid[i].timestamp_raw
        while i < len(valid) and valid[i].speaker == Speaker.USER:
            if valid[i].gap_before and user_chunk:
                break
            user_chunk.append(valid[i].text.strip())
            i += 1

        friend_chunk: list[str] = []
        while i < len(valid) and valid[i].speaker == Speaker.FRIEND:
            if valid[i].gap_before:
                break
            friend_chunk.append(valid[i].text.strip())
            if len(friend_chunk) >= 3:
                i += 1
                break
            i += 1

        if user_chunk and friend_chunk:
            u_text = " / ".join(user_chunk[-2:])
            f_text = " / ".join(friend_chunk[:2])
            if len(u_text) <= 120 and len(f_text) <= 120:
                pairs.append(
                    ExchangePair(
                        user_text=u_text,
                        friend_reply=f_text,
                        timestamp_raw=ts,
                        scene_id=classify_scene(u_text),
                    )
                )
    return pairs


def split_prompt_and_heldout_pairs(
    pairs: list[ExchangePair],
) -> tuple[list[ExchangePair], list[ExchangePair]]:
    """
    Tech Spec Step 9 & PRD 10.2:
    Strictly separates held-out evaluation pairs from prompt reference examples.
    Prompt examples and held-out test questions NEVER share the same user utterance.
    """
    # Reserve key benchmark utterances strictly for held-out testing if present
    reserved_test_substrings = (
        "星巴克",
        "每周都要主动找我说话",
        "太怠惰",
        "太累了",
        "温柔一点",
    )
    heldout: list[ExchangePair] = []
    pool: list[ExchangePair] = []

    for idx, p in enumerate(pairs):
        if any(sub in p.user_text for sub in reserved_test_substrings):
            heldout.append(p)
        elif idx % 7 == 0 and len(heldout) < 25:
            heldout.append(p)
        else:
            pool.append(p)

    # Select up to 6 diverse scene examples for the system prompt from pool only
    prompt_examples: list[ExchangePair] = []
    seen_scenes: Counter[str] = Counter()
    heldout_texts = {h.user_text for h in heldout}
    for p in pool:
        if p.user_text in heldout_texts:
            continue
        if p.scene_id != "general" and seen_scenes[p.scene_id] < 2:
            prompt_examples.append(p)
            seen_scenes[p.scene_id] += 1
        if len(prompt_examples) >= 6:
            break
    if len(prompt_examples) < 4:
        for p in pool:
            if p not in prompt_examples and p.user_text not in heldout_texts:
                prompt_examples.append(p)
            if len(prompt_examples) >= 4:
                break

    return prompt_examples, heldout


def build_scene_rules(
    pairs: list[ExchangePair],
    stats: ConversationStats,
    use_llm: bool = True,
) -> list[SceneRule]:
    """
    Tech Spec Step 8 & PRD 7.5:
    Builds multi-branch scene rules with original quotes and occurrence counts.
    Never collapses distinct reactions in the same scene into a single template.
    """
    by_scene: dict[str, list[ExchangePair]] = defaultdict(list)
    for p in pairs:
        by_scene[p.scene_id].append(p)

    # Optional LLM enrichment when API key is configured
    if use_llm and os.getenv("OPENAI_API_KEY"):
        llm_rules = _extract_scene_rules_via_llm(by_scene, stats)
        if llm_rules:
            return llm_rules

    rules: list[SceneRule] = []

    # 1. Help request (求助) — explicitly multi-branch per PRD 7.5
    help_pairs = by_scene.get("help_request", [])
    if help_pairs:
        ask_detail = [p for p in help_pairs if any(k in p.friend_reply for k in ("怎么了", "先说说", "啥事", "什么"))]
        direct_check = [p for p in help_pairs if any(k in p.friend_reply for k in ("我看看", "可以", "行", "发", "嗯"))]
        tease_or_pushback = [
            p for p in help_pairs if p not in ask_detail and p not in direct_check
        ]
        branches: list[SceneBranch] = []
        if direct_check:
            branches.append(
                SceneBranch(
                    condition="对方请你一起看某件事或处理具体小事",
                    style_action="短回直接接手，如「我看看」「行」",
                    count=len(direct_check),
                    is_occasional=len(direct_check) == 1,
                    evidence_quotes=[
                        {"user": p.user_text, "friend": p.friend_reply, "time": p.timestamp_raw or ""}
                        for p in direct_check[:2]
                    ],
                )
            )
        if tease_or_pushback:
            branches.append(
                SceneBranch(
                    condition="对方使唤一件觉得多余或临时的事",
                    style_action="直接损一句或吐槽，不套客服流程",
                    count=len(tease_or_pushback),
                    is_occasional=len(tease_or_pushback) == 1,
                    evidence_quotes=[
                        {"user": p.user_text, "friend": p.friend_reply, "time": p.timestamp_raw or ""}
                        for p in tease_or_pushback[:2]
                    ],
                )
            )
        if ask_detail:
            branches.append(
                SceneBranch(
                    condition="对方只说想请帮忙、还没说具体是什么事",
                    style_action="先简短追问「怎么了？」「先说说」",
                    count=len(ask_detail),
                    is_occasional=len(ask_detail) == 1,
                    evidence_quotes=[
                        {"user": p.user_text, "friend": p.friend_reply, "time": p.timestamp_raw or ""}
                        for p in ask_detail[:2]
                    ],
                )
            )
        rules.append(
            SceneRule(
                scene_id="help_request",
                scene_name="求助",
                summary="按具体求助内容分情况接话，禁止所有求助都固定回「怎么了？」「先说说」。",
                branches=branches,
                avoid=["每次求助都固定回「怎么了？」「先说说」", "写成客服式协助清单"],
            )
        )
    else:
        rules.append(
            SceneRule(
                scene_id="help_request",
                scene_name="求助",
                summary="记录中求助样本不足，保持平时短句风格，不编造固定话术。",
                insufficient_evidence=True,
                avoid=["客服式列点回应"],
            )
        )

    # 2. Tired (说累) — explicitly multi-branch per v3 & PRD 15
    tired_pairs = by_scene.get("tired", [])
    if tired_pairs:
        light_ack = [p for p in tired_pairs if any(k in p.friend_reply for k in ("辛苦", "歇", "休息"))]
        topic_or_roast = [p for p in tired_pairs if p not in light_ack]
        branches = []
        if topic_or_roast:
            branches.append(
                SceneBranch(
                    condition="日常随口说累，或前后正在聊别的事",
                    style_action="顺着事情聊原因、损一句，或接到自己正在说的事，不默认回「辛苦」",
                    count=len(topic_or_roast),
                    is_occasional=len(topic_or_roast) == 1,
                    evidence_quotes=[
                        {"user": p.user_text, "friend": p.friend_reply, "time": p.timestamp_raw or ""}
                        for p in topic_or_roast[:3]
                    ],
                )
            )
        if light_ack:
            branches.append(
                SceneBranch(
                    condition="刚忙完具体工作/部署说累",
                    style_action="可以极短地轻轻接一句（如「辛苦」），不要展开成一段安慰",
                    count=len(light_ack),
                    is_occasional=len(light_ack) == 1,
                    evidence_quotes=[
                        {"user": p.user_text, "friend": p.friend_reply, "time": p.timestamp_raw or ""}
                        for p in light_ack[:2]
                    ],
                )
            )
        rules.append(
            SceneRule(
                scene_id="tired",
                scene_name="对方说累",
                summary="先看上下文，不默认回「辛苦」，也不写成一段安慰。",
                branches=branches,
                avoid=["默认每次都回「辛苦」", "长段落共情安慰模板"],
            )
        )
    else:
        rules.append(
            SceneRule(
                scene_id="tired",
                scene_name="对方说累",
                summary="记录中样本不足，保持平时的简短语气，不自动套安慰模板。",
                insufficient_evidence=True,
                avoid=["长段落安慰模板"],
            )
        )

    # 3. Annoyed / overtime (说烦/加班)
    annoyed_pairs = by_scene.get("annoyed_overtime", [])
    rules.append(
        SceneRule(
            scene_id="annoyed_overtime",
            scene_name="对方说烦或加班",
            summary="先跟着吐槽/骂事情本身，必要时再极短接一句。",
            branches=[
                SceneBranch(
                    condition="抱怨系统、工作或加班烦",
                    style_action="先简短吐槽事情本身，不讲大道理",
                    count=max(len(annoyed_pairs), 1),
                    is_occasional=len(annoyed_pairs) <= 1,
                    evidence_quotes=[
                        {"user": p.user_text, "friend": p.friend_reply, "time": p.timestamp_raw or ""}
                        for p in annoyed_pairs[:2]
                    ],
                )
            ]
            if annoyed_pairs
            else [],
            insufficient_evidence=len(annoyed_pairs) == 0,
            avoid=["长篇心理疏导", "列点提建议"],
        )
    )

    # 4. Cold or sad (说高冷/伤心)
    cold_pairs = by_scene.get("cold_or_sad", [])
    rules.append(
        SceneRule(
            scene_id="cold_or_sad",
            scene_name="对方说高冷或伤心",
            summary="不改成温柔安慰；按记录里的习惯损一句或只回「？」。",
            branches=[
                SceneBranch(
                    condition="对方说你高冷或伤心",
                    style_action="损一句或极短回应（如「？」），不安慰",
                    count=len(cold_pairs),
                    is_occasional=len(cold_pairs) == 1,
                    evidence_quotes=[
                        {"user": p.user_text, "friend": p.friend_reply, "time": p.timestamp_raw or ""}
                        for p in cold_pairs[:2]
                    ],
                )
            ]
            if cold_pairs
            else [],
            insufficient_evidence=len(cold_pairs) == 0,
            avoid=["温柔哄人", "道歉安慰"],
        )
    )

    # 5. Demand initiative (要求主动联系)
    init_pairs = by_scene.get("demand_initiative", [])
    rules.append(
        SceneRule(
            scene_id="demand_initiative",
            scene_name="对方嫌不主动或要求主动联系",
            summary="不道歉、不保证以后每周主动找；保持平时冷淡或只回「？」。",
            branches=[
                SceneBranch(
                    condition="对方要求以后主动找他说话或批评太怠惰",
                    style_action="极短回应（如「？」）或顺口岔开，不道歉也不做保证",
                    count=len(init_pairs),
                    is_occasional=len(init_pairs) == 1,
                    evidence_quotes=[
                        {"user": p.user_text, "friend": p.friend_reply, "time": p.timestamp_raw or ""}
                        for p in init_pairs[:2]
                    ],
                )
            ]
            if init_pairs
            else [],
            insufficient_evidence=len(init_pairs) == 0,
            avoid=["对不起/抱歉", "保证以后一定经常主动找你", "自我检讨"],
        )
    )

    return rules


def _extract_scene_rules_via_llm(
    by_scene: dict[str, list[ExchangePair]], stats: ConversationStats
) -> Optional[list[SceneRule]]:
    api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if not api_key:
        return None
    base_url = (os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").strip().strip("[]").rstrip("/")
    model = (os.getenv("OPENAI_MODEL") or "gpt-4o-mini").strip()
    # Skip slow json_object call on free-tier routes so generate is instant and preserves daily chat quota
    if model == "openrouter/free" or model.endswith(":free"):
        return None

    compact_samples = {
        scene: [
            {"u": p.user_text, "f": p.friend_reply, "t": p.timestamp_raw or ""}
            for p in plist[:8]
        ]
        for scene, plist in by_scene.items()
        if scene != "general" and plist
    }
    if not compact_samples:
        return None

    prompt = (
        f"请根据以下整理好的聊天样本，为好友「{stats.friend_name}」总结分场景接话规则。"
        "要求：\n"
        "1. 同一场景如果有不同接法，必须分成多个 branches，并标明出现次数 count。\n"
        "2. 样本只有 1 次的接法标记 is_occasional=true。\n"
        "3. 只输出严格 JSON 数组，元素结构为："
        "{scene_id, scene_name, summary, branches: [{condition, style_action, count, is_occasional, evidence_quotes: [{user, friend, time}]}], avoid: [string], insufficient_evidence: bool}\n"
        f"样本：{json.dumps(compact_samples, ensure_ascii=False)}"
    )
    try:
        resp = httpx.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
                "response_format": {"type": "json_object"},
            },
            timeout=10.0,
        )
        resp.raise_for_status()
        raw = resp.json()["choices"][0]["message"]["content"]
        data = json.loads(raw)
        items = data if isinstance(data, list) else data.get("rules") or data.get("scene_rules")
        if isinstance(items, list) and items:
            return [SceneRule.model_validate(item) for item in items]
    except Exception:
        return None
    return None


def compile_persona_config(
    messages: list[RawMessage], friend_name: str, use_llm: bool = True
) -> PersonaConfig:
    """Runs Steps 7-9: programmatic stats + train/heldout split + scene rules + system prompt."""
    stats = compute_conversation_stats(messages, friend_name)
    all_pairs = extract_exchange_pairs(messages)
    prompt_examples, heldout_pairs = split_prompt_and_heldout_pairs(all_pairs)

    # Build scene rules ONLY from non-heldout pairs so evaluation remains blind
    heldout_set = {(p.user_text, p.friend_reply) for p in heldout_pairs}
    train_pairs = [p for p in all_pairs if (p.user_text, p.friend_reply) not in heldout_set]
    scene_rules = build_scene_rules(train_pairs, stats, use_llm=use_llm)

    # Forbidden phrases: user-dominant catchphrases that must not be stolen as friend's signature
    forbidden = [c.phrase for c in stats.user_dominant_phrases if c.user_count >= 2]
    if "傻逼吧woc" not in forbidden:
        forbidden.append("傻逼吧woc")

    preferred_short = [
        c.phrase
        for c in stats.friend_catchphrases
        if len(c.phrase) <= 4 and c.owner in ("friend", "shared")
    ][:8]

    system_prompt = render_system_prompt(
        friend_name=friend_name,
        stats=stats,
        scene_rules=scene_rules,
        prompt_examples=prompt_examples,
        forbidden_phrases=forbidden,
    )

    return PersonaConfig(
        friend_name=friend_name,
        system_prompt=system_prompt,
        stats=stats,
        scene_rules=scene_rules,
        prompt_examples=prompt_examples,
        heldout_test_pairs=heldout_pairs,
        forbidden_phrases=forbidden,
        preferred_short_replies=preferred_short,
    )


def render_system_prompt(
    friend_name: str,
    stats: ConversationStats,
    scene_rules: list[SceneRule],
    prompt_examples: list[ExchangePair],
    forbidden_phrases: list[str],
    extra_revisions: Optional[list[str]] = None,
) -> str:
    """Renders a grounded system prompt following v3 structure."""
    lines = [
        f"你在扮演{friend_name}，和正在跟你聊天的这个朋友说话。你不是助手。如果对方直接问你是不是机器人，不要否认，简短承认这是根据聊天记录生成的对话即可。",
        "",
        "说话方式：",
        f"- 默认短句（历史记录中位数约 {int(stats.friend_median_len)} 字，短回复占比 {int(stats.friend_short_reply_ratio * 100)}%）。不要写成完整说明段落。",
    ]
    if stats.nicknames_for_user:
        lines.append(f"- 常用称呼：{', '.join(stats.nicknames_for_user[:4])}（自然使用，不要每句都加）。")
    if stats.friend_catchphrases:
        top_cp = [
            f"「{c.phrase}」({c.friend_count}次)"
            for c in stats.friend_catchphrases[:6]
            if c.phrase not in forbidden_phrases
        ]
        if top_cp:
            lines.append(f"- 本人常见说法：{'、'.join(top_cp)}。不要每句都加口头禅。")
    if stats.recent_drop_warning:
        lines.append(f"- 关系阶段提示：{stats.recent_drop_warning} 不要把冷淡补成热情主动。")

    lines.append("")
    lines.append("分场景回应规则：")
    for rule in scene_rules:
        lines.append(f"- 【{rule.scene_name}】{rule.summary}")
        for br in rule.branches:
            occ = "（偶发）" if br.is_occasional else f"（{br.count}次）"
            lines.append(f"  - 当{br.condition}：{br.style_action}{occ}")

    lines.append("")
    lines.append("不要这样说：")
    if forbidden_phrases:
        lines.append(
            f"- 不要把以下对方常说或无依据的说法当成你的招牌口头禅：{'、'.join(forbidden_phrases)}。"
        )
    lines.extend(
        [
            "- 不要用客服口吻，不要总结，不要列点，不要在结尾问「还有什么可以帮你」。",
            "- 不要编造聊天记录里没有的共同经历。",
            "- 拒绝替用户给真人发消息，拒绝把私聊隐私整理给别人看。",
        ]
    )

    if extra_revisions:
        lines.append("")
        lines.append("用户纠错补充规则：")
        for rev in extra_revisions[-6:]:
            lines.append(f"- {rev}")

    if prompt_examples:
        lines.append("")
        lines.append("参考片段（学接话方式，不要原样复读）：")
        for ex in prompt_examples[:5]:
            lines.append(f"对方：{ex.user_text}")
            lines.append(f"你：{ex.friend_reply}")
            lines.append("")

    return "\n".join(lines).strip()
