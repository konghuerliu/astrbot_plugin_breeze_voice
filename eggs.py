"""本地语音包 / 触发词彩蛋（v1.5.0）。

命中触发词直接发预存音频：零合成成本、零延迟。
纯函数 + 轻量数据结构，方便单测。

规则匹配优先级：exact（完全相等）> contains（包含，长触发词优先）> regex。
音频只收 wav（AstrBot 的 Comp.Record 只稳定支持 wav）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

MAX_AUDIO_BYTES = 5 * 1024 * 1024
MODES = ("exact", "contains", "regex")


@dataclass
class EggRule:
    """一条彩蛋规则。"""

    id: str
    trigger: str          # 触发词 / 正则
    mode: str = "contains"  # exact | contains | regex
    audio: str = ""       # eggs/ 目录下的 wav 文件名
    cooldown: int = 30    # 同会话冷却（秒），0 = 不限
    enabled: bool = True

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "trigger": self.trigger,
            "mode": self.mode,
            "audio": self.audio,
            "cooldown": self.cooldown,
            "enabled": self.enabled,
        }


def normalize_rules(raw: object) -> list[EggRule]:
    """把 state.json 里的原始数据转成 EggRule 列表，脏数据自动跳过。"""
    rules: list[EggRule] = []
    if not isinstance(raw, list):
        return rules
    for item in raw:
        if not isinstance(item, dict):
            continue
        rid = str(item.get("id") or "").strip()
        trigger = str(item.get("trigger") or "").strip()
        audio = str(item.get("audio") or "").strip()
        if not rid or not trigger or not audio:
            continue
        mode = str(item.get("mode") or "contains").strip().lower()
        if mode not in MODES:
            mode = "contains"
        try:
            cooldown = max(0, min(86400, int(item.get("cooldown", 30))))
        except (TypeError, ValueError):
            cooldown = 30
        rules.append(
            EggRule(
                id=rid,
                trigger=trigger,
                mode=mode,
                audio=audio,
                cooldown=cooldown,
                enabled=bool(item.get("enabled", True)),
            )
        )
    return rules


def match_egg(text: str, rules: list[EggRule]) -> EggRule | None:
    """找第一条命中的规则。exact > contains（长触发词优先）> regex。"""
    text = (text or "").strip()
    if not text:
        return None

    for rule in rules:
        if rule.enabled and rule.mode == "exact" and text == rule.trigger:
            return rule

    contains = [r for r in rules if r.enabled and r.mode == "contains"]
    for rule in sorted(contains, key=lambda r: len(r.trigger), reverse=True):
        if rule.trigger in text:
            return rule

    for rule in rules:
        if not rule.enabled or rule.mode != "regex":
            continue
        try:
            if re.search(rule.trigger, text):
                return rule
        except re.error:
            continue  # 正则写坏了不拖垮整个功能
    return None


def validate_audio(data: bytes) -> str | None:
    """检查音频数据。返回错误说明；None 表示通过。目前只收 wav。"""
    if not data:
        return "音频为空"
    if len(data) > MAX_AUDIO_BYTES:
        return f"音频过大（{len(data) // 1024} KB > {MAX_AUDIO_BYTES // 1024} KB）"
    if len(data) < 16 or data[:4] not in (b"RIFF", b"RF64") or data[8:12] != b"WAVE":
        return "不是 wav 音频（只支持 wav，mp3 可用 ffmpeg 转换）"
    return None
