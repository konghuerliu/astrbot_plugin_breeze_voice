"""出声决策：要不要把这条回复变成语音。

分三层，前两层是纯本地判断（零成本），第三层可选（要调模型）。

    第 1 层 硬过滤  —— 长度、链接、代码块、进度提示、富组件
    第 2 层 概率门槛 —— probability 掷骰
    第 3 层 智能判断 —— 可选，问一次模型
    第 4 层 情绪联动 —— 可选，接鱼的心
    最后   限额检查 —— 冷却 / 每小时 / 每天

设计原则：**宁可少说，不要乱说。** 任何一层说不，就保持文字。
"""

from __future__ import annotations

import random
import re
import time
from dataclasses import dataclass, field
from typing import Any

# 富组件类型：这些出现在回复里就不能转语音
# QQ 不支持语音和图片/表情/At 在同一条消息里
_RICH_BLOCKERS = ("Image", "Record", "At", "AtAll", "Face", "File", "Video")


def _is_rich_component(seg: Any) -> bool:
    """判断是不是「不能和语音共存」的富组件。

    优先用真实类型判断（最可靠），拿不到 astrbot 时退回类名比对。
    """
    try:
        from astrbot.api.message_components import (
            At,
            AtAll,
            Face,
            File,
            Image,
            Record,
            Video,
        )

        rich_types: Any = (Image, Record, At, AtAll, Face, File, Video)
        return isinstance(seg, rich_types)
    except Exception:
        return type(seg).__name__ in _RICH_BLOCKERS


@dataclass
class Decision:
    """一次决策的结果，带原因，方便排查。"""

    speak: bool
    reason: str
    text: str = ""

    def __bool__(self) -> bool:
        return self.speak


@dataclass
class RateState:
    """限额状态。全部是时间戳列表，天然支持滚动窗口。"""

    hourly: list[float] = field(default_factory=list)
    daily: list[float] = field(default_factory=list)
    per_session: dict[str, float] = field(default_factory=dict)

    def prune(self, now: float) -> None:
        """丢掉过期的记录。"""
        hour_ago = now - 3600
        day_ago = now - 86400
        self.hourly = [t for t in self.hourly if t > hour_ago]
        self.daily = [t for t in self.daily if t > day_ago]
        self.per_session = {
            k: v for k, v in self.per_session.items() if v > day_ago
        }

    def record(self, now: float, session_key: str) -> None:
        self.hourly.append(now)
        self.daily.append(now)
        self.per_session[session_key] = now


class VoiceDecider:
    """出声决策器。无状态，所有状态由调用方传入。"""

    def __init__(self, config: Any) -> None:
        self.config = config
        self._skip_res: list[re.Pattern] | None = None
        self._skip_source: list[str] = []

    # ------------------------------------------------------------------ 配置

    def _get(self, key: str, default: Any = None) -> Any:
        try:
            value = self.config.get(key, default)
        except AttributeError:
            value = default
        return default if value is None else value

    def _int(self, key: str, default: int, low: int, high: int) -> int:
        try:
            value = int(self._get(key, default))
        except (TypeError, ValueError):
            value = default
        return max(low, min(high, value))

    def _float(self, key: str, default: float, low: float, high: float) -> float:
        try:
            value = float(self._get(key, default))
        except (TypeError, ValueError):
            value = default
        return max(low, min(high, value))

    def _bool(self, key: str, default: bool) -> bool:
        value = self._get(key, default)
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on", "开", "启用"}
        return bool(value)

    @property
    def probability(self) -> float:
        return self._float("probability", 0.35, 0.0, 1.0)

    @property
    def max_chars(self) -> int:
        return self._int("max_chars", 120, 10, 2000)

    @property
    def min_chars(self) -> int:
        return self._int("min_chars", 4, 1, 200)

    @property
    def cooldown_seconds(self) -> int:
        return self._int("cooldown_seconds", 60, 0, 3600)

    @property
    def hourly_limit(self) -> int:
        return self._int("hourly_limit", 6, 0, 1000)

    @property
    def daily_limit(self) -> int:
        return self._int("daily_limit", 60, 0, 10000)

    @property
    def keep_text(self) -> bool:
        return self._bool("keep_text", False)

    @property
    def smart_judge(self) -> bool:
        return self._bool("smart_judge", False)

    @property
    def emotion_link(self) -> bool:
        return self._bool("emotion_link", False)

    @property
    def emotion_threshold(self) -> int:
        return self._int("emotion_threshold", 60, 0, 100)

    def skip_patterns(self) -> list[re.Pattern]:
        """编译跳过规则。配置变了会自动重编。"""
        raw = self._get("skip_patterns", [])
        if isinstance(raw, str):
            items = [line for line in raw.splitlines() if line.strip()]
        elif isinstance(raw, (list, tuple)):
            items = [str(x) for x in raw if str(x).strip()]
        else:
            items = []

        if self._skip_res is not None and items == self._skip_source:
            return self._skip_res

        compiled: list[re.Pattern] = []
        for pattern in items:
            try:
                compiled.append(re.compile(pattern))
            except re.error:
                # 正则写错就跳过这条，不让它拖垮整个插件
                continue
        self._skip_res = compiled
        self._skip_source = items
        return compiled

    def group_allowed(self, group_id: str) -> bool:
        """群白名单。空表示全部允许。"""
        raw = str(self._get("group_whitelist", "") or "").strip()
        if not raw:
            return True
        allowed = {
            part.strip()
            for part in raw.replace("，", ",").split(",")
            if part.strip()
        }
        if not group_id:
            return True  # 私聊不受群白名单限制
        return group_id in allowed

    # ------------------------------------------------------------------ 第 1 层

    def check_hard(
        self,
        text: str,
        chain: list[Any],
        *,
        session_key: str = "",
        state: RateState | None = None,
        now: float | None = None,
        length_limit: int | None = None,
    ) -> Decision:
        """第 1 层：本地硬过滤 + 限额。这一层不花钱。"""
        now = time.time() if now is None else now
        text = (text or "").strip()

        if not text:
            return Decision(False, "空文本")

        length = len(text)
        limit = int(length_limit) if length_limit else self.max_chars
        if length < self.min_chars:
            return Decision(False, f"太短（{length} 字 < {self.min_chars}）")
        if length > limit:
            return Decision(False, f"太长（{length} 字 > {limit}）")

        # 富组件：语音和图片/表情/At 不能同条发送
        for seg in chain:
            if _is_rich_component(seg):
                return Decision(False, f"含富组件（{type(seg).__name__}）")

        # 跳过规则
        for pattern in self.skip_patterns():
            if pattern.search(text):
                return Decision(False, f"命中跳过规则（{pattern.pattern[:40]}）")

        # 限额
        if state is not None:
            state.prune(now)
            if self.hourly_limit and len(state.hourly) >= self.hourly_limit:
                return Decision(
                    False, f"本小时已发 {len(state.hourly)} 条，达到上限 {self.hourly_limit}"
                )
            if self.daily_limit and len(state.daily) >= self.daily_limit:
                return Decision(
                    False, f"今天已发 {len(state.daily)} 条，达到上限 {self.daily_limit}"
                )
            last = state.per_session.get(session_key, 0.0)
            if self.cooldown_seconds and now - last < self.cooldown_seconds:
                remain = int(self.cooldown_seconds - (now - last))
                return Decision(False, f"本会话冷却中（还剩 {remain} 秒）")

        return Decision(True, "通过硬过滤", text)

    # ------------------------------------------------------------------ 第 2 层

    def check_probability(self) -> Decision:
        """第 2 层：概率掷骰。"""
        p = self.probability
        if p <= 0:
            return Decision(False, "概率为 0，自动语音已关闭")
        if p >= 1:
            return Decision(True, "概率为 1，必然出声")
        roll = random.random()
        if roll >= p:
            return Decision(False, f"概率未命中（{roll:.2f} >= {p:.2f}）")
        return Decision(True, f"概率命中（{roll:.2f} < {p:.2f}）")

    # ------------------------------------------------------------------ 第 4 层

    def check_emotion(self, snapshot: dict[str, Any] | None) -> Decision:
        """第 4 层：情绪联动。没装鱼的心或没开就跳过。

        snapshot 由插件从鱼的心取，形如：
            {"mode": "wronged", "blame": 46.5, "intensity": 72, "drives": {...}}
        """
        if not self.emotion_link:
            return Decision(True, "情绪联动未开启")
        if not snapshot:
            return Decision(True, "拿不到情绪快照，放行")

        intensity = snapshot.get("intensity")
        if intensity is None:
            return Decision(True, "情绪快照无强度字段，放行")

        try:
            value = float(intensity)
        except (TypeError, ValueError):
            return Decision(True, "情绪强度无法解析，放行")

        if value < self.emotion_threshold:
            return Decision(
                False, f"心情平稳（强度 {value:.0f} < 阈值 {self.emotion_threshold}）"
            )
        return Decision(True, f"心情波动大（强度 {value:.0f}）")


def extract_plain_text(chain: list[Any]) -> str:
    """从消息链里取出纯文本。

    优先用 isinstance 判断真实类型；拿不到类型时退回类名比对，
    这样单元测试里的假对象也能正常工作。
    """
    try:
        from astrbot.api.message_components import Plain

        plain_type: Any = Plain
    except Exception:
        plain_type = None

    parts: list[str] = []
    for seg in chain:
        if plain_type is not None:
            matched = isinstance(seg, plain_type)
        else:
            matched = type(seg).__name__ == "Plain"
        if not matched:
            continue
        value = getattr(seg, "text", "") or ""
        if value:
            parts.append(str(value))
    return "".join(parts).strip()


def has_non_text(chain: list[Any]) -> bool:
    """链里是否除了文字和引用之外还有别的东西。"""
    plain_type = reply_type = None
    try:
        from astrbot.api.message_components import Plain, Reply

        plain_type, reply_type = Plain, Reply
    except Exception:
        pass

    for seg in chain:
        if plain_type is not None:
            allowed = isinstance(seg, (plain_type, reply_type))
        else:
            allowed = type(seg).__name__ in ("Plain", "Reply")
        if not allowed:
            return True
    return False
