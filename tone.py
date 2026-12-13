"""语气引擎：情绪联动 × 内容语义 × 节日 → 动态语气指令。

纯函数设计，方便单测。返回 (tone_name, instructions)：
- tone_name 为空字符串表示用默认语气（配置里的 instructions）
- instructions 为空表示不覆盖（由调用方用默认值）
"""

from __future__ import annotations

import re
from datetime import date

# 内置语气档案：名字 → 默认表演指令（可在配置 tone_instructions 里覆盖）
TONE_PROFILES: dict[str, str] = {
    "happy": "用开心、上扬、带笑意的语气说，像在分享好消息。",
    "comfort": "用温柔、安慰、放慢一点的语气说，像在轻轻安抚对方。",
    "cute": "用软软的、带点撒娇的语气说，尾音可以稍微拖长。",
    "gentle": "用轻柔、平静、放松的语气说。",
    "serious": "用认真、稳重、清晰的语气说。",
    "birthday": "用欢快、庆祝的语气说，像唱生日歌前的祝福。",
    "festival": "用节日的、开心的、带点热闹的语气说。",
    "sing": "用唱的方式唱出来，稍微拖长音、带点旋律感，跑调也没关系。",
}

# 公历节日（月, 日）→ 节日名（用于语气与祝福语）
FESTIVALS: dict[tuple[int, int], str] = {
    (1, 1): "元旦",
    (2, 14): "情人节",
    (3, 8): "妇女节",
    (5, 1): "劳动节",
    (6, 1): "儿童节",
    (10, 1): "国庆节",
    (12, 25): "圣诞节",
    (12, 31): "跨年",
}

_COMFORT_RE = re.compile(r"对不起|抱歉|别难过|别哭|抱抱|心疼|委屈|难过|伤心|失败|生病|疼|辛苦|遗憾|哭")
_HAPPY_RE = re.compile(r"哈哈|太好了|好耶|开心|恭喜|成功|真棒|太棒|耶|嘻嘻|万岁|中了")
_CUTE_RE = re.compile(r"哼|人家|讨厌|嘛|啦|呜|撒娇|嘿嘿|略略|哼唧")
_SERIOUS_RE = re.compile(r"警告|注意|危险|严重|必须|千万|禁止|违规|报警")


def festival_today(today: date | None = None) -> str:
    """今天的节日名，没有节日返回空串。"""
    d = today or date.today()
    return FESTIVALS.get((d.month, d.day), "")


def tone_from_emotion(snapshot: dict | None) -> str:
    """从「鱼的心」情绪快照推断语气。

    snapshot: {mode, blame, intensity, drives{joy, stress, fatigue, intimacy, ...}}
    强度不够（intensity 低）时返回空串——情绪平淡就用默认语气。
    """
    if not isinstance(snapshot, dict):
        return ""
    try:
        intensity = float(snapshot.get("intensity") or 0)
    except (TypeError, ValueError):
        intensity = 0.0
    if intensity < 25:
        return ""
    drives = snapshot.get("drives") or {}
    if not isinstance(drives, dict):
        drives = {}

    def _get(key: str) -> float:
        try:
            return float(drives.get(key, 50))
        except (TypeError, ValueError):
            return 50.0

    joy, stress, fatigue, intimacy = _get("joy"), _get("stress"), _get("fatigue"), _get("intimacy")
    blame = snapshot.get("blame")
    try:
        blame = float(blame or 0)
    except (TypeError, ValueError):
        blame = 0.0

    # 优先级：安慰（压力/责备高）> 开心（喜悦高）> 撒娇（亲密度高）> 轻柔（疲惫高）
    if stress >= 62 or blame >= 60:
        return "comfort"
    if joy >= 65:
        return "happy"
    if intimacy >= 65:
        return "cute"
    if fatigue >= 62:
        return "gentle"
    return ""


def tone_from_text(text: str) -> str:
    """从文本内容猜语气（没有情绪数据时的兜底）。"""
    if not text:
        return ""
    if _COMFORT_RE.search(text):
        return "comfort"
    if _HAPPY_RE.search(text):
        return "happy"
    if _SERIOUS_RE.search(text):
        return "serious"
    if _CUTE_RE.search(text):
        return "cute"
    return ""


def pick_tone(
    text: str,
    emotion_snapshot: dict | None = None,
    *,
    today: date | None = None,
    force: str = "",
) -> tuple[str, str]:
    """选语气。优先级：强制（彩蛋/生日）> 节日 > 情绪联动 > 文本语义 > 默认。

    返回 (tone_name, instructions)；tone_name=="" 表示默认语气，instructions=="" 表示不覆盖。
    """
    if force:
        name = force
    else:
        festival = festival_today(today)
        if festival:
            name = "festival"
        else:
            name = tone_from_emotion(emotion_snapshot) or tone_from_text(text)
    if not name:
        return "", ""
    instructions = TONE_PROFILES.get(name, "")
    return name, instructions


def resolve_instructions(
    tone_name: str,
    tone_instructions: dict | None = None,
) -> str:
    """合并内置档案与用户覆盖（tone_instructions: {tone: 指令}）。"""
    overrides = tone_instructions or {}
    if tone_name and str(overrides.get(tone_name, "")).strip():
        return str(overrides[tone_name]).strip()
    return TONE_PROFILES.get(tone_name, "")


def pick_voice(
    tone_voice: dict | None,
    tone_name: str,
    default: str,
) -> str:
    """语气→音色映射（tone_voice: {语气名: voice_id}）。

    没配映射或没命中时用默认音色。v1.5.0。
    """
    mapping = tone_voice or {}
    if tone_name:
        value = str(mapping.get(tone_name, "") or "").strip()
        if value:
            return value
    return default


def birthday_text(name: str = "") -> str:
    """生日祝福文案。"""
    who = name.strip() or "你"
    return f"祝{who}生日快乐！新的一岁要开开心心、健健康康，天天都有好事发生！"


def festival_text(festival: str) -> str:
    """节日祝福文案。"""
    if not festival:
        return ""
    return f"{festival}快乐呀！今天要好好过节，开心一点！"
