"""小夏的声音 · 一体化语音插件。

替代爱弥斯·语音 / Breeze Blue 语音 / BreezeBlue工作台 三件套。

出声决策分四层，任何一层说不就保持文字：
    1. 硬过滤（本地，零成本）
    2. 概率门槛
    3. 智能判断（可选，问一次模型）
    4. 情绪联动（可选，接鱼的心）
最后还有冷却 / 每小时 / 每天三道限额。

设计原则：
- 宁可少说，不要乱说
- 任何失败都不影响文字回复
- 所有后台任务走 initialize 里创建、terminate 里取消
"""

from __future__ import annotations

import asyncio
import base64
import re
import time
import uuid
from pathlib import Path
from typing import Any

import aiohttp
from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.message_components import Plain, Record, Reply
from astrbot.api.star import Context, Star, register
from astrbot.core.utils.astrbot_path import get_astrbot_plugin_data_path

from .claim import ClaimError, ClaimService
from .decider import Decision, RateState, VoiceDecider, extract_plain_text, has_non_text
from .eggs import EggRule, match_egg, normalize_rules, validate_audio
from .textprep import extract_voice_tags, normalize_for_speech, split_for_speech
from .tone import (
    birthday_text,
    festival_text,
    festival_today,
    pick_tone,
    pick_voice,
    resolve_instructions,
)
from .providers import (
    BaseProvider,
    ProviderError,
    TtsRequest,
    build_provider,
    provider_list,
    synthesize_with_fallback,
)

PLUGIN_NAME = "astrbot_plugin_breeze_voice"
DEFAULT_VOICE_FALLBACK = "voc_u3nxkd5578wc"
AUDIO_KEEP_SECONDS = 3600
SMART_JUDGE_TIMEOUT = 8.0

# 教 AI 怎么用 <voice> 说话的教学提示词（可在配置 ai_speak_prompt 里覆盖）
DEFAULT_AI_SPEAK_PROMPT = (
    "【语音能力与说话准则】\n"
    "你可以用 <voice>想说的话</voice> 把任何内容变成语音发出去（唱歌、念一段话、撒娇、道晚安都行），"
    "其余内容照常文字。唱歌用 <voice tone=\"sing\">歌词</voice>。\n"
    "该出声的时刻：情绪浓度高的时候（开心报喜、安慰、撒娇、道晚安、道歉、真心的夸赞）、"
    "才艺时刻（唱歌、念诗、哼小曲）、很短但想给温度的回应（比如「嗯，我在」）。\n"
    "忍住不出声：解释说明、教程步骤、列表、代码、链接、数据，以及任何用户需要反复看、复制的内容；"
    "太长的内容也用文字。\n"
    "规矩：说到做到——说了「我唱给你听/我念给你听」就必须真的包 <voice>，不许嘴硬；"
    "少即是多——一条回复最多一两段语音，多了吵；可以点名腔调 "
    "tone=\"happy/comfort/cute/gentle/serious/sing/night/story/apologize/praise/whisper/broadcast\"，"
    "不点名就自然地说；语音里只放要说出口的话，不要把舞台说明念出来。"
)


@register(
    name=PLUGIN_NAME,
    desc="会自己开口说话的一体化语音插件（自动语音 + 音色 + 签到 + 语气动态化）",
    author="konghuerliu",
    version="1.6.2",
)
class BreezeVoicePlugin(Star):
    def __init__(self, context: Context, config: AstrBotConfig | None = None) -> None:
        super().__init__(context)
        self.config: Any = config or {}
        self.decider = VoiceDecider(self.config)
        self.rate = RateState()

        self._data_dir = Path(get_astrbot_plugin_data_path()) / PLUGIN_NAME
        self._audio_dir = self._data_dir / "audio"
        self._session: aiohttp.ClientSession | None = None
        self._provider: BaseProvider | None = None
        self._provider_sig: tuple | None = None
        self._lock = asyncio.Lock()
        self._bg_tasks: set[asyncio.Task] = set()
        self._stopping = False
        self._state_task: asyncio.Task | None = None
        # 会话级音色覆盖
        self._voice_override: dict[str, str] = {}
        # 合成缓存 & 生日彩蛋 & 决策漏斗
        self._cache_stats: dict[str, int] = {"hit": 0, "miss": 0}
        self._funnel_days: dict[str, dict] = {}
        self._birthdays: dict[str, str] = {}
        self._birthday_wished: dict[str, list[str]] = {}
        # 触发词语音彩蛋（v1.5.0）
        self._egg_rules: list[EggRule] = []
        self._egg_last: dict[str, float] = {}

        # 网站积分签到（独立于开发者 API，走 breezeblue.ai 网页接口）
        self.claim_service = ClaimService(
            self._data_dir,
            {
                "claim_time": str(self._get("claim_time", "08:10") or "08:10"),
                "timezone": str(self._get("claim_timezone", "Asia/Shanghai") or "Asia/Shanghai"),
            },
        )

        self._register_web_apis()

    # ================================================================ 生命周期

    async def initialize(self) -> None:
        self._audio_dir.mkdir(parents=True, exist_ok=True)
        self._load_state()
        logger.info(
            "[breeze_voice] 已加载 | 概率=%s | 每小时上限=%s | 智能判断=%s | 情绪联动=%s",
            self.decider.probability,
            self.decider.hourly_limit,
            self.decider.smart_judge,
            self.decider.emotion_link,
        )
        self._spawn(self._cleanup_loop())
        # 签到是独立后台循环，由 ClaimService 自己管 task
        if self._bool("claim_enabled", False):
            self.claim_service.start()
            logger.info(
                "[breeze_voice] 自动签到已启动 | 时间=%s | 时区=%s",
                self._get("claim_time", "08:10"),
                self._get("claim_timezone", "Asia/Shanghai"),
            )

    async def terminate(self) -> None:
        self._stopping = True
        if self._state_task is not None and not self._state_task.done():
            self._state_task.cancel()
        self._write_state()  # 退出前把状态落盘
        for task in list(self._bg_tasks):
            task.cancel()
        await asyncio.gather(*self._bg_tasks, return_exceptions=True)
        self._bg_tasks.clear()
        try:
            await self.claim_service.stop()
        except Exception as exc:
            logger.debug("[breeze_voice] 关闭签到服务失败：%s", exc)
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None
        logger.info("[breeze_voice] 已卸载")

    def _spawn(self, coro) -> None:
        if self._stopping:
            coro.close()
            return
        task = asyncio.create_task(coro)
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    # ================================================================ 配置读取

    def _get(self, key: str, default: Any = None) -> Any:
        try:
            value = self.config.get(key, default)
        except AttributeError:
            value = default
        return default if value is None else value

    def _bool(self, key: str, default: bool) -> bool:
        value = self._get(key, default)
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on", "开", "启用"}
        return bool(value)

    def _api_key(self) -> str:
        return str(self._get("api_key", "") or "").strip()

    def _provider_ready(self) -> bool:
        """当前 provider 的必填项是否齐全。不齐就不用往下走。"""
        try:
            name = self._provider_name()
            cls = build_provider(name, self.config, None).__class__
            for key in cls.requires:
                value = str(self._get(key, "") or "").strip()
                # api_key 对某些自定义服务可以留空（走 header 模板或本地服务）
                if key == "api_key" and name == "custom":
                    continue
                if not value:
                    return False
            return True
        except Exception:
            return bool(self._api_key())

    def _voice_id(self, umo: str = "") -> str:
        override = self._voice_override.get(umo) if umo else None
        if override:
            return override
        configured = str(self._get("voice_id", "") or "").strip()
        return configured or DEFAULT_VOICE_FALLBACK

    # ================================================================ 状态持久化

    def _state_path(self) -> Path:
        return self._data_dir / "state.json"

    def _load_state(self) -> None:
        """只持久化音色覆盖和限额，别的都是运行态。"""
        try:
            import json

            raw = json.loads(self._state_path().read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return
            voices = raw.get("voice_override")
            if isinstance(voices, dict):
                self._voice_override = {
                    str(k): str(v) for k, v in voices.items() if isinstance(v, str) and v
                }
            hourly = raw.get("hourly")
            if isinstance(hourly, list):
                self.rate.hourly = [float(x) for x in hourly if isinstance(x, (int, float))]
            daily = raw.get("daily")
            if isinstance(daily, list):
                self.rate.daily = [float(x) for x in daily if isinstance(x, (int, float))]
            stats = raw.get("cache_stats")
            if isinstance(stats, dict):
                self._cache_stats = {
                    "hit": int(stats.get("hit", 0) or 0),
                    "miss": int(stats.get("miss", 0) or 0),
                }
            birthdays = raw.get("birthdays")
            if isinstance(birthdays, dict):
                self._birthdays = {
                    str(k): str(v)
                    for k, v in birthdays.items()
                    if isinstance(v, str) and v
                }
            funnel = raw.get("funnel_days")
            if isinstance(funnel, dict):
                self._funnel_days = {
                    str(k): v for k, v in funnel.items() if isinstance(v, dict)
                }
            wished = raw.get("birthday_wished")
            if isinstance(wished, dict):
                self._birthday_wished = {
                    str(k): [str(x) for x in v if isinstance(x, str)]
                    for k, v in wished.items()
                    if isinstance(v, list)
                }
            self._egg_rules = normalize_rules(raw.get("egg_rules"))
        except FileNotFoundError:
            pass
        except Exception as exc:
            logger.warning("[breeze_voice] 读取状态失败：%s", exc)

    def _save_state(self) -> None:
        """去抖保存：5 秒内的多次变更合并成一次写盘（退出时强制落盘）。"""
        if self._stopping:
            return
        if self._state_task is not None and not self._state_task.done():
            return
        self._state_task = asyncio.create_task(self._save_state_later())

    async def _save_state_later(self) -> None:
        await asyncio.sleep(5)
        self._write_state()

    def _write_state(self) -> None:
        try:
            import json

            payload = {
                "voice_override": self._voice_override,
                "hourly": self.rate.hourly[-200:],
                "daily": self.rate.daily[-500:],
                "cache_stats": self._cache_stats,
                "birthdays": self._birthdays,
                "funnel_days": self._funnel_days,
                "birthday_wished": self._birthday_wished,
                "egg_rules": [r.to_dict() for r in self._egg_rules],
            }
            self._data_dir.mkdir(parents=True, exist_ok=True)
            tmp = self._state_path().with_suffix(".json.tmp")
            tmp.write_text(
                json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
            )
            tmp.replace(self._state_path())
        except Exception as exc:
            logger.debug("[breeze_voice] 保存状态失败：%s", exc)

    # ================================================================ 合成缓存

    @property
    def _cache_dir(self) -> Path:
        return self._data_dir / "audio_cache"

    def _max_parts(self) -> int:
        try:
            return max(1, min(5, int(self._get("max_voice_parts", 3))))
        except (TypeError, ValueError):
            return 3

    def _ai_freedom(self) -> str:
        """AI 自主语音的自由度：full=只守限额；half=还守字数/带图规则。"""
        return "full" if str(self._get("ai_speak_freedom", "half") or "half").lower() == "full" else "half"

    def _pron_dict(self) -> dict:
        raw = self._get("pron_dict", {}) or {}
        return raw if isinstance(raw, dict) else {}

    def _cache_key(self, request: TtsRequest) -> str:
        import hashlib
        import json as _json

        payload = {
            "text": request.text,
            "voice": request.voice,
            "model": request.model,
            "language": request.language,
            "instructions": request.instructions,
            "speed": round(float(request.speed or 1.0), 2),
            "guidance": round(float(request.guidance_scale or 1.0), 2),
            "provider": self._provider_name(),
        }
        blob = _json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.sha1(blob.encode("utf-8")).hexdigest()

    def _cache_get(self, key: str) -> Path | None:
        """命中返回缓存路径；未命中记一次 miss。缓存关闭时不计数。"""
        if not self._bool("cache_enabled", True):
            return None
        path = self._cache_dir / f"{key}.wav"
        if path.is_file() and path.stat().st_size > 0:
            self._cache_stats["hit"] += 1
            return path
        self._cache_stats["miss"] += 1
        return None

    def _cache_put(self, key: str, audio: bytes) -> Path:
        if self._bool("cache_enabled", True):
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            path = self._cache_dir / f"{key}.wav"
            try:
                path.write_bytes(audio)
                return path
            except OSError as exc:
                logger.debug("[breeze_voice] 写缓存失败：%s", exc)
        self._audio_dir.mkdir(parents=True, exist_ok=True)
        path = self._audio_dir / f"voice_{time.time_ns()}_{uuid.uuid4().hex[:6]}.wav"
        path.write_bytes(audio)
        return path

    def _cache_prune(self) -> None:
        """TTL + 容量裁剪缓存文件。"""
        try:
            ttl_days = max(1, int(self._get("cache_ttl_days", 7)))
        except (TypeError, ValueError):
            ttl_days = 7
        try:
            max_items = max(10, int(self._get("cache_max_items", 100)))
        except (TypeError, ValueError):
            max_items = 100
        try:
            files = sorted(
                self._cache_dir.glob("*.wav"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
        except OSError:
            return
        cutoff = time.time() - ttl_days * 86400
        kept = 0
        for path in files:  # files 已按 mtime 从新到旧排序
            try:
                if path.stat().st_mtime < cutoff or kept >= max_items:
                    path.unlink(missing_ok=True)
                else:
                    kept += 1
            except OSError:
                continue

    # ================================================================ 决策漏斗统计

    _FUNNEL_KEYS = (
        "replies", "hard_pass", "prob_pass", "emotion_pass", "judge_pass",
        "spoke_auto", "spoke_ai", "spoke_tool", "ai_blocked",
    )

    def _funnel_today(self) -> dict:
        day = time.strftime("%Y-%m-%d")
        bucket = self._funnel_days.setdefault(day, {"blocked": {}})
        if len(self._funnel_days) > 31:
            for old in sorted(self._funnel_days)[:-31]:
                self._funnel_days.pop(old, None)
        return bucket

    def _funnel_bump(self, key: str, n: int = 1) -> None:
        bucket = self._funnel_today()
        bucket[key] = int(bucket.get(key, 0) or 0) + n

    def _funnel_block(self, reason: str) -> None:
        """把不出声的原因归类计数。"""
        r = str(reason or "")
        label = "其他"
        for key in (
            "空文本", "太短", "太长", "富组件", "跳过规则", "冷却", "上限",
            "概率", "情绪", "智能判断", "合成失败",
        ):
            if key in r:
                label = key
                break
        bucket = self._funnel_today()
        blocked = bucket.setdefault("blocked", {})
        blocked[label] = int(blocked.get(label, 0) or 0) + 1

    # ================================================================ 生日彩蛋

    def _is_birthday(self, sender_id: str) -> bool:
        if not sender_id:
            return False
        bday = str(self._birthdays.get(sender_id, "") or "")
        if len(bday) != 5 or bday[2] != "-":
            return False
        today = time.strftime("%m-%d")
        if bday != today:
            return False
        key = time.strftime("%Y-%m-%d")
        return sender_id not in self._birthday_wished.get(key, [])

    def _mark_birthday(self, sender_id: str) -> None:
        key = time.strftime("%Y-%m-%d")
        lst = self._birthday_wished.setdefault(key, [])
        if sender_id not in lst:
            lst.append(sender_id)
        cutoff = time.strftime("%Y-%m-%d", time.localtime(time.time() - 7 * 86400))
        for old in [k for k in self._birthday_wished if k < cutoff]:
            self._birthday_wished.pop(old, None)

    # ================================================================ 客户端

    def _provider_name(self) -> str:
        return str(self._get("provider", "breezeblue") or "breezeblue").strip().lower()

    async def _get_provider(self) -> BaseProvider:
        """按配置造 provider。同一份配置只造一次。"""
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=90)
            )
        name = self._provider_name()
        signature = (
            name,
            self._get("api_key", ""),
            self._get("api_base", ""),
            self._get("model", ""),
            self._get("voice_id", ""),
            self._get("custom_body", ""),
            self._get("custom_headers", ""),
        )
        if self._provider is not None and self._provider_sig == signature:
            return self._provider

        async with self._lock:
            if self._provider is not None and self._provider_sig == signature:
                return self._provider
            self._provider = build_provider(name, self.config, self._session)
            self._provider_sig = signature
            return self._provider

    # ================================================================ 合成

    async def _synthesize(
        self,
        text: str,
        umo: str,
        *,
        instructions: str | None = None,
        tone: str = "",
    ) -> Path:
        """合成并落盘，返回音频路径。走当前配置的 provider。"""
        provider = await self._get_provider()

        missing = provider.missing_config()
        if missing:
            raise ProviderError(f"还没配置 {missing}，请在插件配置里填写。")

        effective_instructions = (
            instructions
            if instructions is not None
            else str(self._get("instructions", "") or "").strip() or None
        )
        try:
            speed = float(self._get("speed", 1.0))
        except (TypeError, ValueError):
            speed = 1.0
        try:
            guidance = float(self._get("guidance_scale", 1.0))
        except (TypeError, ValueError):
            guidance = 1.0

        request = TtsRequest(
            text=text,
            voice=pick_voice(self._get("tone_voice") or {}, tone, self._voice_id(umo)),
            model=str(self._get("model", "") or "").strip() or None,
            language=str(self._get("language_code", "zh") or "").strip() or None,
            instructions=effective_instructions,
            speed=max(0.5, min(2.0, speed)),
            guidance_scale=max(1.0, min(10.0, guidance)),
        )

        # 合成缓存：同文本+音色+语气直接复用，不重复花钱
        cache_key = self._cache_key(request)
        cached = self._cache_get(cache_key)
        if cached is not None:
            logger.debug("[breeze_voice] 缓存命中，跳过合成：%s", cache_key[:10])
            return cached

        try:
            timeout = float(self._get("timeout", 60))
        except (TypeError, ValueError):
            timeout = 60.0

        # 失败降级链（v1.4.0）：主服务失败 → 重试 1 次 → 备用服务 → 才放弃
        fallback_provider = None
        fallback_request = request
        fb_base = str(self._get("fallback_api_base", "") or "").strip()
        if fb_base:
            try:
                shim = {
                    "api_key": str(self._get("fallback_api_key", "") or ""),
                    "api_base": fb_base,
                    "model": str(self._get("fallback_model", "") or "") or request.model,
                }
                fallback_provider = build_provider("openai", shim, provider.session)
                fallback_request = TtsRequest(
                    text=request.text,
                    voice=str(self._get("fallback_voice_id", "") or "") or request.voice,
                    model=shim["model"],
                    language=request.language,
                    instructions=request.instructions,
                    speed=request.speed,
                    guidance_scale=request.guidance_scale,
                )
            except Exception as exc:
                logger.debug("[breeze_voice] 备用服务不可用：%s", exc)
                fallback_provider = None

        audio, used = await synthesize_with_fallback(
            provider,
            request,
            timeout=max(5.0, timeout),
            retries=1,
            retry_delay=1.0,
            fallback=fallback_provider,
            fallback_request=fallback_request,
        )
        if used == "fallback":
            logger.warning("[breeze_voice] 主语音服务失败，已用备用服务合成")
        return self._cache_put(cache_key, audio)

    def _make_record(self, path: Path, text: str) -> Record:
        """构造语音组件。用 base64 传，避免路径在不同平台适配器下解析失败。"""
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        record = Record(file=f"base64://{data}", text=text)
        record.path = str(path)
        return record

    async def _cleanup_loop(self) -> None:
        """每小时清理一次过期音频和合成缓存。"""
        while not self._stopping:
            try:
                await asyncio.sleep(3600)
                await self._cleanup_audio()
                self._cache_prune()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("[breeze_voice] 清理音频失败：%s", exc)

    async def _cleanup_audio(self) -> None:
        cutoff = time.time() - AUDIO_KEEP_SECONDS
        count = 0
        try:
            for path in self._audio_dir.glob("voice_*.wav"):
                try:
                    if path.stat().st_mtime < cutoff:
                        path.unlink(missing_ok=True)
                        count += 1
                except OSError:
                    continue
        except OSError:
            return
        if count:
            logger.info("[breeze_voice] 已清理 %s 个过期音频", count)

    # ================================================================ 第 3 层：智能判断

    async def _smart_judge(self, event: AstrMessageEvent, text: str) -> Decision:
        """问一次模型：这句话适合念出来吗。失败一律放行（不让它拖垮主流程）。"""
        if not self.decider.smart_judge:
            return Decision(True, "未开启智能判断")

        prompt = str(self._get("smart_judge_prompt", "") or "").strip()
        if not prompt:
            return Decision(True, "未配置判断提示词，放行")

        try:
            provider = await self.context.get_current_chat_provider_id(
                umo=event.unified_msg_origin
            )
            if not provider:
                return Decision(True, "拿不到当前模型，放行")

            result = await asyncio.wait_for(
                self.context.llm_generate(
                    chat_provider_id=provider,
                    prompt=f"{prompt}\n\n待判断的回复：\n{text[:500]}",
                ),
                timeout=SMART_JUDGE_TIMEOUT,
            )
            answer = str(getattr(result, "completion_text", "") or "").strip().lower()
            if "voice" in answer:
                return Decision(True, "模型判断适合念出来")
            if "text" in answer:
                return Decision(False, "模型判断保留文字")
            return Decision(True, f"模型回答无法解析（{answer[:20]}），放行")
        except asyncio.TimeoutError:
            return Decision(True, "智能判断超时，放行")
        except Exception as exc:
            logger.debug("[breeze_voice] 智能判断失败：%s", exc)
            return Decision(True, "智能判断异常，放行")

    # ================================================================ 第 4 层：情绪联动

    def _emotion_snapshot(self) -> dict[str, Any] | None:
        """从鱼的心取情绪快照。没装就返回 None，不影响主流程。"""
        if not self.decider.emotion_link:
            return None
        try:
            getter = getattr(self.context, "get_registered_star", None)
            if not callable(getter):
                return None
            meta = getter("astrbot_plugin_fish_heart")
            if meta is None:
                return None
            if not getattr(meta, "activated", True):
                return None
            plugin = getattr(meta, "star_cls", None)
            if plugin is None:
                return None

            state = getattr(plugin, "state", None)
            if not isinstance(state, dict):
                return None

            drives = state.get("drives") or {}
            if not isinstance(drives, dict):
                return None

            # 强度 = 离基线最远的那个维度的偏离量，归一化到 0~100
            baselines = {
                "attachment": 45, "curiosity": 55, "reflection": 50, "duty": 50,
                "social": 45, "fatigue": 20, "intimacy": 40, "stress": 15, "joy": 50,
            }
            peak = 0.0
            for key, base in baselines.items():
                try:
                    value = float(drives.get(key, base))
                except (TypeError, ValueError):
                    continue
                peak = max(peak, abs(value - base) * (100.0 / max(1.0, 100 - base)))

            return {
                "mode": str(state.get("mode") or ""),
                "blame": state.get("blame_pressure"),
                "intensity": min(100.0, peak),
                "drives": drives,
            }
        except Exception as exc:
            logger.debug("[breeze_voice] 读取情绪快照失败：%s", exc)
            return None

    # ================================================================ 主钩子：把回复变成语音

    @filter.on_llm_request(priority=200)
    async def teach_voice_tags(self, event: AstrMessageEvent, req) -> None:
        """教模型怎么用 <voice> 标签说话（静态提示，只注入一次；文案可在 ai_speak_prompt 配置里改）。"""
        try:
            if not self._bool("ai_speak", True):
                return
            sp = str(getattr(req, "system_prompt", "") or "")
            if "<voice>" in sp:
                return
            prompt = (
                str(self._get("ai_speak_prompt", "") or "").strip()
                or DEFAULT_AI_SPEAK_PROMPT
            )
            req.system_prompt = sp + "\n\n" + prompt
        except Exception as exc:
            logger.debug("[breeze_voice] 注入语音提示失败：%s", exc)

    @filter.on_decorating_result(priority=-100)
    async def maybe_speak(self, event: AstrMessageEvent):
        """出站前判断要不要把文字换成语音。

        优先级 -100：排在表情包、ComfyUI 之后，从绫分句（-100000）之前。
        这样先让别的插件把图挂好，我们再决定，最后交给从绫拆分发送。
        """
        try:
            await self._maybe_speak_impl(event)
        except Exception as exc:
            # 语音失败绝不影响文字回复
            logger.warning("[breeze_voice] 自动语音失败（保留文字）：%s", exc)

    @staticmethod
    def _voice_fallback(items: list[Any]) -> list[Any]:
        """限额/失败时的降级：<voice> 块退化成纯文字，绝不丢内容。"""
        out = []
        for x in items:
            if isinstance(x, tuple) and x and x[0] == "voice":
                out.append(Plain(str(x[1])))
            else:
                out.append(x)
        return out

    async def _handle_voice_tags(
        self, event: AstrMessageEvent, result: Any, chain: list[Any], umo: str
    ) -> bool:
        """处理 <voice> 标签：AI 自己决定要用说的内容。返回 True=本条已处理。

        安全阀（两种自由度都守）：每小时/每天限额。
        半自由（half）额外守：消息带图/表情不出声、字数分段上限。
        完全自由（full）：只守限额，字数放宽到 10 段。
        """
        items: list[Any] = []
        blocks_total = 0
        for seg in chain:
            seg_text = str(getattr(seg, "text", "") or "")
            if "<" in seg_text:
                clean, blocks = extract_voice_tags(seg_text)
                if blocks:
                    blocks_total += len(blocks)
                    if clean:
                        items.append(Plain(clean))
                    for block, tone in blocks:
                        items.append(("voice", block, tone))
                    continue
            items.append(seg)
        if not blocks_total:
            return False

        now = time.time()
        self.rate.prune(now)
        if self.decider.hourly_limit and len(self.rate.hourly) >= self.decider.hourly_limit:
            self._funnel_bump("ai_blocked")
            logger.info(
                "[breeze_voice] AI 自主语音被限额拦下（本小时 %s 条）", len(self.rate.hourly)
            )
            result.chain = self._voice_fallback(items)
            return True
        if self.decider.daily_limit and len(self.rate.daily) >= self.decider.daily_limit:
            self._funnel_bump("ai_blocked")
            logger.info(
                "[breeze_voice] AI 自主语音被限额拦下（今天 %s 条）", len(self.rate.daily)
            )
            result.chain = self._voice_fallback(items)
            return True

        freedom = self._ai_freedom()
        if freedom == "half" and has_non_text(chain):
            self._funnel_bump("ai_blocked")
            logger.info("[breeze_voice] AI 自主语音：消息带图/表情，按半自由规则不出声")
            result.chain = self._voice_fallback(items)
            return True

        max_chars = self.decider.max_chars
        parts = self._max_parts() if freedom == "half" else 10
        final_chain: list[Any] = []
        voices = 0
        for item in items:
            if isinstance(item, tuple) and item and item[0] == "voice":
                block = str(item[1] or "")
                tone = str(item[2] or "") if len(item) > 2 else ""
                tone_instructions = (
                    resolve_instructions(tone, self._get("tone_instructions") or {})
                    if tone
                    else None
                ) or None
                if self._bool("read_normalize", True):
                    block = normalize_for_speech(block, self._pron_dict()) or block
                for seg_text in split_for_speech(block, max_chars, parts) or [block]:
                    try:
                        path = await self._synthesize(
                            seg_text, umo, instructions=tone_instructions, tone=tone
                        )
                    except Exception as exc:
                        logger.warning("[breeze_voice] AI 自主语音合成失败：%s", exc)
                        self._funnel_block("合成失败")
                        # 合成失败退化成文字，不丢内容
                        final_chain.append(Plain(seg_text))
                        continue
                    final_chain.append(self._make_record(path, seg_text))
                    voices += 1
            else:
                final_chain.append(item)

        result.chain = final_chain
        if not voices:
            # 全部合成失败：链条里已经是退化后的纯文字
            return True

        # 限额按实际合成段数记账（一段 = 一次付费合成）
        for _ in range(voices):
            self.rate.record(now, umo)
        self._funnel_bump("spoke_ai", voices)
        self._save_state()
        logger.info(
            "[breeze_voice] 出声（AI 自主）| 会话=%s | 段数=%s | 自由度=%s",
            umo,
            voices,
            freedom,
        )
        return True

    async def _maybe_speak_impl(self, event: AstrMessageEvent) -> None:
        if not self._provider_ready():
            return

        result = event.get_result()
        if result is None:
            return
        chain = list(getattr(result, "chain", None) or [])
        if not chain:
            return

        # 只处理 LLM 生成的回复，工具结果不动
        is_llm = getattr(result, "is_llm_result", None)
        if callable(is_llm) and not is_llm():
            return

        # 流式结果不处理：改写链会撕碎流式体验
        try:
            from astrbot.core.message.message_event_result import ResultContentType

            if getattr(result, "result_content_type", None) == ResultContentType.STREAMING_RESULT:
                return
        except Exception:
            pass

        umo = str(getattr(event, "unified_msg_origin", "") or "")
        group_id = ""
        try:
            group_id = str(event.get_group_id() or "")
        except Exception:
            group_id = ""

        if not self.decider.group_allowed(group_id):
            return

        self._funnel_bump("replies")

        # ==== AI 自主语音（v1.3.1）：<voice> 标签，想说就说 ====
        # 由 ai_speak 控制，与概率出声（enabled）互相独立，可单独开或配合使用
        if self._bool("ai_speak", True):
            handled = await self._handle_voice_tags(event, result, chain, umo)
            if handled:
                return

        # ==== 概率出声：由 enabled 控制，只管没有 <voice> 标签的回复 ====
        if not self._bool("enabled", True):
            return

        text = extract_plain_text(chain)
        if not text:
            return

        # 读法优化：数字/日期/emoji → 适合朗读（v1.3.0）
        if self._bool("read_normalize", True):
            text = normalize_for_speech(text, self._pron_dict())
            if not text:
                return

        # 生日彩蛋：今天过生日的用户自动送祝福（跳过概率层，每天每人一次）
        sender_id = ""
        try:
            sender_id = str(event.get_sender_id() or "")
        except Exception:
            pass
        force_tone = "birthday" if self._is_birthday(sender_id) else ""

        # 情绪快照一轮只取一次，第 4 层与语气选择共用
        emotion = self._emotion_snapshot()

        max_chars = self.decider.max_chars
        segment_on = self._bool("segment_long", True)
        parts_limit = self._max_parts()
        length_limit = max_chars * parts_limit if segment_on else None

        # 第 1 层
        decision = self.decider.check_hard(
            text, chain, session_key=umo, state=self.rate,
            length_limit=length_limit,
        )
        if not decision:
            self._funnel_block(decision.reason)
            logger.debug("[breeze_voice] 不出声：%s", decision.reason)
            return
        self._funnel_bump("hard_pass")

        if not force_tone:
            # 第 2 层
            decision = self.decider.check_probability()
            if not decision:
                self._funnel_block("概率未中")
                logger.debug("[breeze_voice] 不出声：%s", decision.reason)
                return
            self._funnel_bump("prob_pass")

            # 第 4 层（本地，先于花钱的智能判断）
            decision = self.decider.check_emotion(emotion)
            if not decision:
                self._funnel_block("情绪不够")
                logger.debug("[breeze_voice] 不出声：%s", decision.reason)
                return
            self._funnel_bump("emotion_pass")

            # 第 3 层（要调模型，放最后）
            decision = await self._smart_judge(event, text)
            if not decision:
                self._funnel_block("智能判断")
                logger.debug("[breeze_voice] 不出声：%s", decision.reason)
                return
            self._funnel_bump("judge_pass")

        # 语气动态化 × 情绪联动（v1.3.0）：情绪/节日/文本语义 → 语气指令
        instructions = None
        tone_name = force_tone or ""
        if force_tone or self._bool("dynamic_tone", True):
            tone_name, _ = pick_tone(
                text,
                emotion,
                force=force_tone,
            )
            instructions = resolve_instructions(
                tone_name, self._get("tone_instructions") or {}
            ) or None
            if tone_name:
                logger.debug("[breeze_voice] 语气=%s", tone_name)

        # 长文本分段合成（v1.3.0）：一段一条语音
        segments = (
            split_for_speech(text, max_chars, parts_limit) if segment_on else [text]
        ) or [text]

        records = []
        for seg in segments:
            try:
                path = await self._synthesize(seg, umo, instructions=instructions, tone=tone_name)
            except Exception:
                self._funnel_block("合成失败")
                raise
            records.append(self._make_record(path, seg))
        self._funnel_bump("spoke_auto")

        # 记限额：一段 = 一次付费合成，按段数记账
        now = time.time()
        for _ in records:
            self.rate.record(now, umo)
        if force_tone == "birthday":
            self._mark_birthday(sender_id)
        self._save_state()

        # 改写消息链
        if self.decider.keep_text:
            result.chain = chain + records
        else:
            kept = [seg for seg in chain if isinstance(seg, Reply)]
            result.chain = kept + records

        logger.info(
            "[breeze_voice] 出声 | 会话=%s | 字数=%s | 段数=%s | 音频=%s | 本小时第 %s 条",
            umo,
            len(text),
            len(records),
            records[0].path if records else "?",
            len(self.rate.hourly),
        )

    # ================================================================ 触发词彩蛋（v1.5.0）

    def _egg_rules_raw(self) -> list[dict]:
        return [r.to_dict() for r in self._egg_rules]

    @filter.event_message_type(filter.EventMessageType.ALL)
    async def egg_trigger(self, event: AstrMessageEvent):
        """触发词语音彩蛋：命中触发词直接发预存音频，不合成、不占限额。"""
        try:
            await self._egg_trigger_impl(event)
        except Exception as exc:
            logger.warning("[breeze_voice] 彩蛋触发失败：%s", exc)

    async def _egg_trigger_impl(self, event: AstrMessageEvent) -> None:
        if not self._bool("egg_enabled", True) or not self._egg_rules:
            return
        try:
            if str(event.get_self_id()) == str(event.get_sender_id()):
                return  # 不响应机器人自己的消息
        except Exception:
            pass
        text = str(event.get_message_str() or "").strip()
        if not text:
            return
        rule = match_egg(text, self._egg_rules)
        if rule is None:
            return
        now = time.time()
        key = f"{rule.id}|{event.unified_msg_origin}"
        if rule.cooldown and now - self._egg_last.get(key, 0.0) < rule.cooldown:
            return
        path = self._data_dir / "eggs" / rule.audio
        if not path.is_file():
            logger.warning("[breeze_voice] 彩蛋音频缺失：%s", rule.audio)
            return
        record = Record(
            file=f"base64://{base64.b64encode(path.read_bytes()).decode('ascii')}"
        )
        # event.send 会置 _has_send_oper，让默认 LLM 不再回这条消息
        await event.send(event.chain_result([record]))
        self._egg_last[key] = now
        logger.info("[breeze_voice] 彩蛋触发：%s -> %s", rule.trigger, rule.audio)

    # ================================================================ 指令

    @filter.command("voice", alias={"语音"})
    async def voice_command(self, event: AstrMessageEvent):
        """语音控制。子命令：status 看状态 / on|off 开关概率出声 / say <文字> 立即念 / sing <歌词> 哼唱 / bless [名字|festival] 祝福语音 / birthday <月-日> 登记生日 / voice <id> 切本会话音色 / list 搜音色 / balance 查 API 余额 / credits 查网站积分 / claim 手动签到 / egg 列出彩蛋触发词"""
        if self._bool("admin_only_command", True) and not event.is_admin():
            yield event.plain_result("该指令仅限管理员使用。")
            return

        raw = str(getattr(event, "message_str", "") or "").strip()
        parts = raw.split(maxsplit=2)
        sub = parts[1].lower() if len(parts) > 1 else "status"
        rest = parts[2].strip() if len(parts) > 2 else ""

        if sub in ("status", "状态"):
            yield event.plain_result(self._status_text(event))
            return

        if sub in ("on", "off", "开", "关"):
            enabled = sub in ("on", "开")
            try:
                self.config["enabled"] = enabled
                save = getattr(self.config, "save_config", None)
                if callable(save):
                    save()
            except Exception:
                yield event.plain_result("保存配置失败，请查看日志。")
                return
            yield event.plain_result(
                "自动语音已开启" if enabled else "自动语音已关闭（指令和工具仍可用）"
            )
            return

        if sub in ("say", "说", "读"):
            if not rest:
                yield event.plain_result("用法：/voice say <要念的文字>")
                return
            if not self._provider_ready():
                yield event.plain_result("语音还没配置好，请到插件配置里填写 API Key。")
                return
            text = (
                normalize_for_speech(rest, self._pron_dict())
                if self._bool("read_normalize", True)
                else rest
            )
            if not text:
                yield event.plain_result("清洗后没有可念的内容（可能全是表情/符号）。")
                return
            segments = (
                split_for_speech(text, self.decider.max_chars, self._max_parts())
                if self._bool("segment_long", True)
                else [text]
            ) or [text]
            records = []
            for seg in segments:
                try:
                    path = await self._synthesize(seg, event.unified_msg_origin)
                except ProviderError as exc:
                    yield event.plain_result(BaseProvider.friendly(exc))
                    return
                except Exception:
                    logger.exception("[breeze_voice] /voice say 失败")
                    yield event.plain_result("语音合成失败，请查看日志。")
                    return
                records.append(self._make_record(path, seg))
            yield event.chain_result(records)
            return

        if sub in ("sing", "唱歌", "唱"):
            if not rest:
                yield event.plain_result("用法：/voice sing <歌词>（分段哼唱，跑调也没关系）")
                return
            if not self._provider_ready():
                yield event.plain_result("语音还没配置好，请到插件配置里填写 API Key。")
                return
            text = (
                normalize_for_speech(rest, self._pron_dict())
                if self._bool("read_normalize", True)
                else rest
            )
            segments = (
                split_for_speech(text, self.decider.max_chars, self._max_parts())
                if self._bool("segment_long", True)
                else [text]
            ) or [text]
            sing_instructions = resolve_instructions(
                "sing", self._get("tone_instructions") or {}
            ) or None
            records = []
            for seg in segments:
                try:
                    path = await self._synthesize(
                        seg, event.unified_msg_origin, instructions=sing_instructions, tone="sing"
                    )
                except ProviderError as exc:
                    yield event.plain_result(BaseProvider.friendly(exc))
                    return
                except Exception:
                    logger.exception("[breeze_voice] /voice sing 失败")
                    yield event.plain_result("唱歌合成失败，请查看日志。")
                    return
                records.append(self._make_record(path, seg))
            self._funnel_bump("spoke_tool")
            yield event.chain_result(records)
            return

        if sub in ("bless", "祝福"):
            if not self._provider_ready():
                yield event.plain_result("语音还没配置好，请到插件配置里填写 API Key。")
                return
            festival = festival_today()
            if rest in ("festival", "节日") or (not rest and festival):
                text = (
                    festival_text(festival)
                    if festival
                    else "今天不是节日，不过也祝你天天开心！"
                )
                tone = "festival" if festival else "happy"
            else:
                text = birthday_text(rest)
                tone = "birthday"
            if self._bool("read_normalize", True):
                text = normalize_for_speech(text, self._pron_dict())
            instructions = resolve_instructions(
                tone, self._get("tone_instructions") or {}
            ) or None
            try:
                path = await self._synthesize(
                    text, event.unified_msg_origin, instructions=instructions, tone=tone
                )
            except ProviderError as exc:
                yield event.plain_result(BaseProvider.friendly(exc))
                return
            except Exception:
                logger.exception("[breeze_voice] /voice bless 失败")
                yield event.plain_result("祝福语音合成失败，请查看日志。")
                return
            yield event.chain_result([self._make_record(path, text)])
            return

        if sub in ("birthday", "生日"):
            m = re.match(r"^(\d{1,2})[-/.](\d{1,2})$", rest or "")
            if not m:
                yield event.plain_result(
                    "用法：/voice birthday 12-30（登记我的生日，当天自动送语音祝福）"
                )
                return
            bday = f"{int(m.group(1)):02d}-{int(m.group(2)):02d}"
            sender_id = str(event.get_sender_id() or "")
            if not sender_id:
                yield event.plain_result("拿不到你的用户 ID，登记失败。")
                return
            self._birthdays[sender_id] = bday
            self._save_state()
            yield event.plain_result(f"记住啦！{bday} 那天会给你送上生日语音祝福 🎂")
            return

        if sub in ("voice", "音色"):
            if not rest:
                yield event.plain_result(
                    f"当前音色：{self._voice_id(event.unified_msg_origin)}"
                )
                return
            self._voice_override[event.unified_msg_origin] = rest
            self._save_state()
            yield event.plain_result(f"本会话音色已切换为：{rest}")
            return

        if sub in ("list", "列表"):
            if not self._provider_ready():
                yield event.plain_result("语音还没配置好，请到插件配置里填写 API Key。")
                return
            try:
                provider = await self._get_provider()
                lister = getattr(provider, "list_voices", None)
                if lister is None:
                    yield event.plain_result("当前语音服务不支持列出音色。")
                    return
                data = await lister(search=rest, limit=10)
            except ProviderError as exc:
                yield event.plain_result(BaseProvider.friendly(exc))
                return
            voices = data.get("voices") or []
            if not voices:
                yield event.plain_result("没有找到音色。")
                return
            lines = ["可用音色："]
            for idx, voice in enumerate(voices[:10], 1):
                if not isinstance(voice, dict):
                    continue
                lines.append(
                    f"{idx}. {voice.get('name') or '未命名'} — {voice.get('voice_id')}"
                )
            lines.append("用 /voice voice <voice_id> 切换")
            yield event.plain_result("\n".join(lines))
            return

        if sub in ("balance", "余额"):
            if not self._provider_ready():
                yield event.plain_result("语音还没配置好，请到插件配置里填写 API Key。")
                return
            try:
                provider = await self._get_provider()
                balance_fn = getattr(provider, "balance", None)
                value = await balance_fn() if balance_fn else None
            except ProviderError as exc:
                yield event.plain_result(BaseProvider.friendly(exc))
                return
            if value is None:
                if self._provider_name() != "breezeblue":
                    yield event.plain_result("当前语音服务不支持查余额（仅 BreezeBlue 支持）。")
                else:
                    yield event.plain_result("查不到余额，可能是接口不支持或网络问题。")
                return
            yield event.plain_result(f"API 余额：{value}")
            return

        if sub in ("egg", "彩蛋", "彩蛋列表"):
            rules = [r for r in self._egg_rules if r.enabled]
            if not rules:
                yield event.plain_result(
                    "还没有语音彩蛋。到面板「彩蛋」页上传 wav、绑定触发词即可。"
                )
                return
            lines = ["语音彩蛋触发词（命中直接发音频，不占限额）："]
            for r in rules:
                lines.append(f"· [{r.mode}] {r.trigger}（冷却 {r.cooldown} 秒）")
            yield event.plain_result("\n".join(lines))
            return

        if sub in ("credits", "积分", "网站额度"):
            if not self.claim_service.client.has_session():
                yield event.plain_result(
                    "还没绑定 BreezeBlue 网站登录态。请在面板「签到」页导入 Cookie。"
                )
                return
            snap = self.claim_service.snapshot()
            lines = [
                f"网站积分余额：{snap.get('balance') if snap.get('balance') is not None else '未知'}",
                f"今日签到：{'已领' if snap.get('claimedToday') else '未领'}",
                f"登录状态：{snap.get('auth')}",
                f"下次自动签到：{snap.get('nextRunAt') or '未启用'}",
            ]
            yield event.plain_result("\n".join(lines))
            return

        if sub in ("claim", "签到"):
            if not self.claim_service.client.has_session():
                yield event.plain_result(
                    "还没绑定 BreezeBlue 网站登录态。请在面板「签到」页导入 Cookie。"
                )
                return
            try:
                result = await self.claim_service.tick(force=True)
            except ClaimError as exc:
                yield event.plain_result(f"签到失败：{exc}")
                return
            if not result:
                yield event.plain_result("签到没有执行，请查看日志。")
                return
            if result.get("ok"):
                credits = result.get("credits", 0)
                yield event.plain_result(
                    f"{result.get('message', '签到完成')}"
                    + (f"，获得 {credits} 积分" if credits else "")
                )
            else:
                yield event.plain_result(result.get("message", "签到失败"))
            return

        yield event.plain_result(
            "用法：\n"
            "/voice status — 查看状态\n"
            "/voice on|off — 开关自动语音\n"
            "/voice say <文字> — 立即念一句（长文本自动分段）\n"
            "/voice bless [名字|festival] — 生日/节日祝福语音\n"
            "/voice sing <歌词> — 哼唱一段歌词\n"
            "/voice birthday <月-日> — 登记我的生日\n"
            "/voice egg — 列出语音彩蛋触发词\n"
            "/voice voice <id> — 切本会话音色\n"
            "/voice list [关键词] — 搜音色\n"
            "/voice balance — 查 API 余额\n"
            "/voice credits — 查网站积分\n"
            "/voice claim — 手动签到"
        )

    def _status_text(self, event: AstrMessageEvent) -> str:
        self.rate.prune(time.time())
        return (
            f"自动语音：{'开' if self._bool('enabled', True) else '关'}\n"
            f"概率：{self.decider.probability}\n"
            f"智能判断：{'开' if self.decider.smart_judge else '关'}\n"
            f"情绪联动：{'开' if self.decider.emotion_link else '关'}\n"
            f"本小时已发：{len(self.rate.hourly)} / {self.decider.hourly_limit or '不限'}\n"
            f"今天已发：{len(self.rate.daily)} / {self.decider.daily_limit or '不限'}\n"
            f"当前音色：{self._voice_id(event.unified_msg_origin)}\n"
            f"API Key：{'已配置' if self._api_key() else '未配置'}"
        )

    # ================================================================ LLM 工具

    @filter.llm_tool(name="speak")
    async def speak_tool(
        self,
        event: AstrMessageEvent,
        text: str = "",
        instructions: str = "",
        tone: str = "",
    ) -> str | None:
        """用语音说出一段话。想说就说，很自由。

        想唱歌、想念一段话、撒娇、道晚安，或你觉得这句话用声音表达更自然时，
        都可以主动调用，不需要用户先开口要求。调用成功后语音会自动发出，
        不要再用文字重复同一段话。

        Args:
            text(string): 要念出来的最终文本，只包含角色要说的话，不要舞台说明。
            instructions(string): 这句话的语气/情绪/语速指导；没有特别要求就留空。
            tone(string): 腔调点名，可选 sing/happy/comfort/cute/gentle/serious；点名后自动用对应腔调（若配了 tone_voice 还会换专属音色）。
        """
        if not self._bool("tool_enabled", True):
            return "语音工具已停用。"
        if not self._provider_ready():
            return "语音还没配置好，无法合成。"

        text = (text or "").strip()
        if not text:
            return "text 不能为空。"
        if self._bool("read_normalize", True):
            text = normalize_for_speech(text, self._pron_dict())
            if not text:
                return "清洗后没有可念的内容。"

        tone = (tone or "").strip().lower()
        if tone and not (instructions or "").strip():
            instructions = resolve_instructions(tone, self._get("tone_instructions") or {})

        # 安全阀：与自动语音共用限额，防止用工具绕过限额烧额度
        now = time.time()
        self.rate.prune(now)
        if self.decider.hourly_limit and len(self.rate.hourly) >= self.decider.hourly_limit:
            return "每小时语音限额已用完，这段话请用文字表达。"
        if self.decider.daily_limit and len(self.rate.daily) >= self.decider.daily_limit:
            return "今日语音限额已用完，这段话请用文字表达。"

        max_chars = self.decider.max_chars
        total_limit = max_chars * self._max_parts()
        if len(text) > total_limit:
            return f"文本过长（{len(text)} 字 > {total_limit}），请缩短后再试。"

        segments = (
            split_for_speech(text, max_chars, self._max_parts())
            if self._bool("segment_long", True)
            else [text]
        ) or [text]

        umo = str(getattr(event, "unified_msg_origin", "") or "")
        try:
            records = []
            for seg in segments:
                path = await self._synthesize(
                    seg, umo, instructions=(instructions or "").strip() or None, tone=tone
                )
                records.append(self._make_record(path, seg))
            await event.send(event.chain_result(records))

            for _ in records:
                self.rate.record(time.time(), umo)
            self._funnel_bump("spoke_tool")
            self._save_state()
        except ProviderError as exc:
            logger.warning("[breeze_voice] 工具调用失败：%s", exc)
            return BaseProvider.friendly(exc)
        except Exception:
            logger.exception("[breeze_voice] 工具调用异常")
            return "语音合成或发送失败，请查看日志。"

        return None

    # ================================================================ Web API

    def _register_web_apis(self) -> None:
        routes = (
            ("status", self.api_status, ["GET"], "语音插件状态"),
            ("voices", self.api_voices, ["GET"], "搜索音色"),
            ("select", self.api_select, ["POST"], "设置默认音色"),
            ("test", self.api_test, ["POST"], "试听合成"),
            ("settings", self.api_settings, ["POST"], "保存常用设置"),
            ("claim/status", self.api_claim_status, ["GET"], "签到状态"),
            ("claim/import", self.api_claim_import, ["POST"], "导入登录 Cookie"),
            ("claim/clear", self.api_claim_clear, ["POST"], "清除登录 Cookie"),
            ("claim/now", self.api_claim_now, ["POST"], "立即签到"),
            ("providers", self.api_providers, ["GET"], "可选语音服务清单"),
            ("funnel", self.api_funnel, ["GET"], "决策漏斗统计"),
            ("egg/list", self.api_egg_list, ["GET"], "彩蛋规则列表"),
            ("egg/save", self.api_egg_save, ["POST"], "新增/更新彩蛋规则"),
            ("egg/delete", self.api_egg_delete, ["POST"], "删除彩蛋规则"),
            ("egg/test", self.api_egg_test, ["POST"], "彩蛋试听"),
        )
        for route, handler, methods, desc in routes:
            try:
                self.context.register_web_api(
                    f"/{PLUGIN_NAME}/{route}", handler, methods, desc
                )
            except Exception as exc:
                logger.warning("[breeze_voice] 注册接口 %s 失败：%s", route, exc)

    async def api_status(self) -> dict:
        self.rate.prune(time.time())
        return {
            "status": "ok",
            "data": {
                "enabled": self._bool("enabled", True),
                "ai_speak": self._bool("ai_speak", True),
                "probability": self.decider.probability,
                "smart_judge": self.decider.smart_judge,
                "emotion_link": self.decider.emotion_link,
                "has_key": self._provider_ready(),
                "provider": self._provider_name(),
                "provider_label": self._provider_label(),
                "voice_id": self._voice_id(""),
                "hourly_used": len(self.rate.hourly),
                "hourly_limit": self.decider.hourly_limit,
                "daily_used": len(self.rate.daily),
                "daily_limit": self.decider.daily_limit,
                "claim_enabled": self._bool("claim_enabled", True),
            },
        }

    def _provider_label(self) -> str:
        for item in provider_list():
            if item["name"] == self._provider_name():
                return item["label"]
        return self._provider_name()

    async def api_funnel(self) -> dict:
        """决策漏斗统计：每层放行/拦下多少条 + 缓存命中。"""
        keys = self._FUNNEL_KEYS
        today = self._funnel_today()
        agg = {k: 0 for k in keys}
        blocked: dict[str, int] = {}
        days = []
        for day in sorted(self._funnel_days)[-7:]:
            b = self._funnel_days.get(day) or {}
            row = {"date": day, "blocked": dict(b.get("blocked") or {})}
            for k in keys:
                v = int(b.get(k, 0) or 0)
                row[k] = v
                agg[k] += v
            for k, v in (b.get("blocked") or {}).items():
                blocked[str(k)] = int(blocked.get(str(k), 0) or 0) + int(v or 0)
            days.append(row)
        return {
            "status": "ok",
            "data": {
                "today": {
                    **{k: int(today.get(k, 0) or 0) for k in keys},
                    "blocked": dict(today.get("blocked") or {}),
                },
                "week": {**agg, "blocked": blocked},
                "days": days,
                "cache": dict(self._cache_stats),
                "probability": self.decider.probability,
                "hourly_limit": self.decider.hourly_limit,
                "daily_limit": self.decider.daily_limit,
            },
        }

    async def api_providers(self) -> dict:
        return {
            "status": "ok",
            "data": {
                "providers": provider_list(),
                "current": self._provider_name(),
            },
        }

    async def api_voices(self) -> dict:
        from astrbot.api.web import request

        if not self._provider_ready():
            return {"status": "error", "message": "语音还没配置好"}
        search = str(request.query.get("search", "") or "").strip()
        try:
            limit = int(request.query.get("limit", 50))
        except (TypeError, ValueError):
            limit = 50
        limit = max(10, min(100, limit))
        try:
            provider = await self._get_provider()
            lister = getattr(provider, "list_voices", None)
            if lister is None:
                return {"status": "error", "message": "当前语音服务不支持列出音色"}
            data = await lister(search=search, limit=limit)
        except ProviderError as exc:
            return {"status": "error", "message": BaseProvider.friendly(exc)}
        except Exception:
            return {"status": "error", "message": "获取音色失败"}

        voices = []
        for voice in data.get("voices") or []:
            if not isinstance(voice, dict):
                continue
            voices.append(
                {
                    "voice_id": voice.get("voice_id") or "",
                    "name": voice.get("name") or "未命名",
                    "language": voice.get("language_code"),
                    "gender": voice.get("gender"),
                    "preview_url": voice.get("preview_url") or "",
                }
            )
        return {"status": "ok", "data": {"voices": voices, "total": data.get("total")}}

    async def api_select(self) -> dict:
        from astrbot.api.web import request

        payload = await request.json(default={})
        voice_id = str((payload or {}).get("voice_id") or "").strip()
        if not voice_id:
            return {"status": "error", "message": "voice_id 不能为空"}
        try:
            self.config["voice_id"] = voice_id
            save = getattr(self.config, "save_config", None)
            if callable(save):
                save()
        except Exception:
            return {"status": "error", "message": "保存配置失败"}
        return {"status": "ok", "data": {"voice_id": voice_id}}

    async def api_test(self) -> dict:
        from astrbot.api.web import request

        if not self._provider_ready():
            return {"status": "error", "message": "语音还没配置好"}
        payload = await request.json(default={})
        text = str((payload or {}).get("text") or "").strip() or "你好，这是语音测试。"
        voice_id = str((payload or {}).get("voice_id") or "").strip()
        try:
            provider = await self._get_provider()
            try:
                timeout = max(5.0, float(self._get("timeout", 60) or 60))
            except (TypeError, ValueError):
                timeout = 60.0
            req = TtsRequest(
                text=text[:self.decider.max_chars],
                voice=voice_id or self._voice_id(""),
                model=str(self._get("model", "") or "").strip() or None,
                language=str(self._get("language_code", "zh") or "").strip() or None,
                instructions=str(self._get("instructions", "") or "").strip() or None,
            )
            audio, _used = await synthesize_with_fallback(provider, req, timeout=timeout)
        except asyncio.TimeoutError:
            return {"status": "error", "message": "合成超时，请检查网络或调大 timeout 配置"}
        except ProviderError as exc:
            return {"status": "error", "message": BaseProvider.friendly(exc)}
        except Exception as exc:
            logger.warning("[breeze_voice] 试听失败：%s", exc)
            return {"status": "error", "message": f"合成失败：{exc}"}
        return {
            "status": "ok",
            "data": {
                "audio": base64.b64encode(audio).decode("ascii"),
                "mime": "audio/wav",
            },
        }

    async def api_settings(self) -> dict:
        from astrbot.api.web import request

        payload = await request.json(default={})
        if not isinstance(payload, dict):
            return {"status": "error", "message": "请求体必须是 JSON 对象"}

        allowed = {
            "enabled", "ai_speak", "probability", "smart_judge", "emotion_link",
            "voice_id", "claim_enabled", "claim_time", "provider", "model",
        }
        changed = {}
        for key, value in payload.items():
            if key not in allowed:
                continue
            self.config[key] = value
            changed[key] = value

        if not changed:
            return {"status": "error", "message": "没有可保存的字段"}

        try:
            save = getattr(self.config, "save_config", None)
            if callable(save):
                save()
        except Exception:
            return {"status": "error", "message": "保存配置失败"}

        # 切换服务后要丢掉缓存的 provider 实例，否则还走旧的
        if "provider" in changed:
            self._provider = None
            self._provider_sig = None
            logger.info("[breeze_voice] 语音服务已切换到 %s", changed["provider"])

        # 签到开关热生效
        if "claim_enabled" in changed:
            if changed["claim_enabled"]:
                self.claim_service.config["claim_time"] = str(
                    self._get("claim_time", "08:10") or "08:10"
                )
                self.claim_service.start()
            else:
                await self.claim_service.stop()
                # stop 会关掉 http client，重建一个以便下次导入还能用
                self.claim_service.client = type(self.claim_service.client)(
                    self._data_dir / "cookies.json"
                )

        return {"status": "ok", "data": changed}

    # ================================================================ 签到 Web API

    async def api_claim_status(self) -> dict:
        return {"status": "ok", "data": self.claim_service.snapshot()}

    async def api_claim_import(self) -> dict:
        from astrbot.api.web import request

        payload = await request.json(default={})
        raw = (payload or {}).get("cookies", "")
        if not raw:
            return {"status": "error", "message": "请输入 Cookie"}
        try:
            result = await self.claim_service.import_cookies(raw)
        except ClaimError as exc:
            return {"status": "error", "message": str(exc)}
        except Exception as exc:
            logger.warning("[breeze_voice] 导入 Cookie 失败：%s", exc)
            return {"status": "error", "message": "导入失败，请查看日志"}

        # 导入成功后立刻启动签到循环
        if self._bool("claim_enabled", False):
            self.claim_service.start()
        if result.get("ok"):
            return {"status": "ok", "data": result}
        return {"status": "error", "message": result.get("message", "验证失败")}

    async def api_claim_clear(self) -> dict:
        result = self.claim_service.clear_session()
        return {"status": "ok", "data": result}

    async def api_claim_now(self) -> dict:
        if not self.claim_service.client.has_session():
            return {"status": "error", "message": "请先导入登录 Cookie"}
        try:
            result = await self.claim_service.tick(force=True)
        except Exception as exc:
            logger.warning("[breeze_voice] 手动签到失败：%s", exc)
            return {"status": "error", "message": "签到失败，请查看日志"}
        if not result:
            return {"status": "error", "message": "签到没有执行"}
        return {"status": "ok", "data": result}

    # ================================================================ 彩蛋 Web API

    async def api_egg_list(self) -> dict:
        return {
            "status": "ok",
            "data": {
                "rules": self._egg_rules_raw(),
                "egg_enabled": self._bool("egg_enabled", True),
            },
        }

    async def api_egg_save(self) -> dict:
        from astrbot.api.web import request

        payload = await request.json(default={})
        if not isinstance(payload, dict):
            return {"status": "error", "message": "请求体必须是 JSON 对象"}
        trigger = str(payload.get("trigger") or "").strip()
        if not trigger:
            return {"status": "error", "message": "触发词不能为空"}
        mode = str(payload.get("mode") or "contains").strip().lower()
        if mode not in ("exact", "contains", "regex"):
            mode = "contains"
        if mode == "regex":
            try:
                re.compile(trigger)
            except re.error as exc:
                return {"status": "error", "message": f"正则不合法：{exc}"}
        try:
            cooldown = max(0, min(86400, int(payload.get("cooldown", 30))))
        except (TypeError, ValueError):
            cooldown = 30
        enabled = bool(payload.get("enabled", True))
        rid = str(payload.get("id") or "").strip() or uuid.uuid4().hex[:8]

        # 音频：新规则必须上传；更新时留空表示沿用旧音频
        audio_name = ""
        audio_b64 = str(payload.get("audio_base64") or "").strip()
        if audio_b64:
            try:
                data = base64.b64decode(audio_b64, validate=True)
            except Exception:
                return {"status": "error", "message": "音频 base64 解码失败"}
            err = validate_audio(data)
            if err:
                return {"status": "error", "message": err}
            eggs_dir = self._data_dir / "eggs"
            eggs_dir.mkdir(parents=True, exist_ok=True)
            audio_name = f"{rid}.wav"
            (eggs_dir / audio_name).write_bytes(data)

        existing = {r.id: r for r in self._egg_rules}
        if not audio_name:
            old = existing.get(rid)
            if old is None:
                return {"status": "error", "message": "新规则必须上传 wav 音频"}
            audio_name = old.audio

        rule = EggRule(
            id=rid,
            trigger=trigger,
            mode=mode,
            audio=audio_name,
            cooldown=cooldown,
            enabled=enabled,
        )
        self._egg_rules = [r for r in self._egg_rules if r.id != rid] + [rule]
        self._write_state()
        return {"status": "ok", "data": {"rule": rule.to_dict()}}

    async def api_egg_delete(self) -> dict:
        from astrbot.api.web import request

        payload = await request.json(default={})
        rid = str((payload or {}).get("id") or "").strip()
        if not rid:
            return {"status": "error", "message": "缺少 id"}
        rules = [r for r in self._egg_rules if r.id != rid]
        if len(rules) == len(self._egg_rules):
            return {"status": "error", "message": "规则不存在"}
        self._egg_rules = rules
        self._write_state()
        try:
            (self._data_dir / "eggs" / f"{rid}.wav").unlink(missing_ok=True)
        except OSError:
            pass
        for key in [k for k in self._egg_last if k.startswith(rid + "|")]:
            self._egg_last.pop(key, None)
        return {"status": "ok", "data": {"ok": True}}

    async def api_egg_test(self) -> dict:
        from astrbot.api.web import request

        payload = await request.json(default={})
        rid = str((payload or {}).get("id") or "").strip()
        rule = next((r for r in self._egg_rules if r.id == rid), None)
        if rule is None:
            return {"status": "error", "message": "规则不存在"}
        path = self._data_dir / "eggs" / rule.audio
        if not path.is_file():
            return {"status": "error", "message": "音频文件缺失"}
        return {
            "status": "ok",
            "data": {
                "audio": base64.b64encode(path.read_bytes()).decode("ascii"),
                "mime": "audio/wav",
            },
        }
