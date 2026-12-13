"""文本预处理：读法优化（文本→适合朗读的文本）+ 长文本分段。

设计为纯函数，方便单测。
"""

from __future__ import annotations

import re

# ---------- 读法优化 ----------

_EMOJI_RE = re.compile(
    "["
    "\U0001F000-\U0001FAFF"  # 各类 emoji / 符号
    "\U00002600-\U000027BF"
    "\U0001F1E6-\U0001F1FF"  # 旗帜
    "\U00002190-\U000021FF"  # 箭头
    "\U00002B00-\U00002BFF"
    "]+",
    flags=re.UNICODE,
)

_KAOMOJI_RE = re.compile(
    r"[\(\)（）\[\]【】]?\s*[≧▽ノψ￣ー─ー]+\s*[\(\)（）\[\]【】]?"
)

_MD_RE = re.compile(r"[*_#`~>|]+")

_URL_RE = re.compile(r"https?://\S+")

_DATE_RE = re.compile(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})")
# 只把 - / 当日期分隔符；带点的纯数字（3.5）按小数处理，避免被误当日期。
# 用 (?<!\d)/(?!\d) 而不是 \b：\b 在中日韩字符旁会失效（「生日是12-30」会漏）。
# 后面跟量词（3-5天、5-10个）是数值区间，不是日期；可选尾缀 日/号 消费掉，
# 避免「5-8日」被转成「5月8日日」。
_MD_DATE_RE = re.compile(
    r"(?<!\d)(\d{1,2})[-/](\d{1,2})([号日]?)"
    r"(?![\d个天岁年分秒次条只张本杯块元人件种倍周时名折成点])"
)
_TIME_RE = re.compile(r"(?<!\d)([01]?\d|2[0-3]):([0-5]\d)(?:分)?(?!\d)")
_PERCENT_RE = re.compile(r"(-?\d+(?:\.\d+)?)%")
_MONEY_RE = re.compile(r"[¥￥$]\s?(\d+(?:\.\d+)?)")
# 不依赖尾部 \b：数字后面跟中日韩字符（如 3.5度）也要能匹配
_DECIMAL_RE = re.compile(r"(?<![%\d.])(?<!之)(\d+)\.(\d+)(?!\d)")


def normalize_for_speech(
    text: str,
    pron_dict: dict[str, str] | None = None,
    *,
    strip_symbols: bool = True,
) -> str:
    """把书面文本转成更顺口的朗读文本。

    - 去 emoji / 颜文字 / markdown 符号
    - 日期：2026-12-10 → 2026年12月10日
    - 时间：20:15 → 20点15分
    - 百分比：3.5% → 百分之3.5
    - 金额：¥100 → 100元
    - 链接 → （链接）
    - 多音字/读音词典替换
    """
    if not text:
        return ""
    out = text
    out = _URL_RE.sub("（链接）", out)
    if strip_symbols:
        out = _EMOJI_RE.sub("", out)
        out = _KAOMOJI_RE.sub("", out)
        out = _MD_RE.sub("", out)
    out = _DATE_RE.sub(lambda m: f"{m.group(1)}年{int(m.group(2))}月{int(m.group(3))}日", out)
    out = _MD_DATE_RE.sub(
        lambda m: f"{int(m.group(1))}月{int(m.group(2))}{m.group(3) or '日'}",
        out,
    )
    out = _TIME_RE.sub(lambda m: f"{int(m.group(1))}点{m.group(2)}分", out)
    out = _PERCENT_RE.sub(lambda m: f"百分之{m.group(1)}", out)
    out = _MONEY_RE.sub(lambda m: f"{m.group(1)}元", out)
    out = _DECIMAL_RE.sub(lambda m: f"{m.group(1)}点{m.group(2)}", out)

    for src, dst in (pron_dict or {}).items():
        if src:
            out = out.replace(str(src), str(dst))

    # 清理多余空白
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"\n{2,}", "\n", out)
    return out.strip()


# ---------- AI 自主语音：<voice> 标签 ----------

_VOICE_TAG_RE = re.compile(r"<\s*voice((?:\s+[^<>]*)?)>(.*?)<\s*/\s*voice\s*>", re.S | re.I)
_TONE_ATTR_RE = re.compile(r"tone\s*=\s*[\"']?([a-zA-Z_-]+)[\"']?", re.I)


def extract_voice_tags(text: str) -> tuple[str, list[tuple[str, str]]]:
    """把 <voice>想说的话</voice> 从文本里拆出来。

    返回 (去掉标签的文本, [(文本块, 语气名), ...])。
    - 支持语气点名：<voice tone="sing">歌词</voice>（tone 可选，如 sing/happy/comfort）
    - 多个标签按顺序返回多块
    - 标签大小写不敏感、允许空白
    - 空内容的标签会被丢弃
    - 没有标签时原文返回、块列表为空
    """
    if not text or "<" not in text:
        return text or "", []

    blocks: list[tuple[str, str]] = []
    for attrs, body in _VOICE_TAG_RE.findall(text):
        body = body.strip()
        if not body:
            continue
        m = _TONE_ATTR_RE.search(attrs or "")
        blocks.append((body, (m.group(1).lower() if m else "")))

    clean = _VOICE_TAG_RE.sub("", text)
    # 清理标签删除后留下的空行/行首尾空格
    clean = re.sub(r"[ \t]{2,}", " ", clean)
    clean = re.sub(r"\n{3,}", "\n\n", clean)
    clean = clean.strip()
    return clean, blocks


# ---------- 长文本分段 ----------


_SENT_SPLIT_RE = re.compile(r"(?<=[。！？；!?;\n])")


def split_for_speech(text: str, max_chars: int, max_parts: int = 3) -> list[str]:
    """把长文本切成最多 max_parts 段、每段不超过 max_chars 的朗读段。

    - 按句末标点切，再把短句拼到段里（不硬切句子中间）
    - 实在超长的单句按 max_chars 硬切
    - 切不动（空文本）返回 []
    """
    text = (text or "").strip()
    if not text:
        return []
    max_chars = max(10, int(max_chars))
    max_parts = max(1, int(max_parts))
    if len(text) <= max_chars:
        return [text]

    sentences = [s for s in _SENT_SPLIT_RE.split(text) if s.strip()]
    parts: list[str] = []
    current = ""
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        # 单句就超长：先把当前段收尾，再硬切这句
        if len(sent) > max_chars:
            if current:
                parts.append(current)
                current = ""
            for i in range(0, len(sent), max_chars):
                parts.append(sent[i : i + max_chars])
            continue
        if current and len(current) + len(sent) > max_chars:
            parts.append(current)
            current = sent
        else:
            current += sent
    if current:
        parts.append(current)

    if len(parts) <= max_parts:
        return parts
    # 超过段数上限：把多出来的尾巴合并进最后一段。
    # 尾段允许超过 max_chars：宁可一段长一点，也不能丢内容。
    kept = parts[: max_parts - 1]
    kept.append("".join(parts[max_parts - 1 :]))
    return kept
