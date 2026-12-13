"""语音服务 provider 抽象层。

一个插件支持多种语音 API，每种实现成一个 Provider。

已内置三种：
  breezeblue   BreezeBlue（官方，xi-api-key 头 + /v1/text-to-speech/{id}）
  openai       OpenAI 兼容（/v1/audio/speech，兼容绝大多数自建服务）
  custom       自定义（用户填完整 URL 和请求体模板）

要加新 provider：继承 BaseProvider，实现 synthesize()，然后注册到 PROVIDERS。
"""

from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote, urljoin, urlsplit

import asyncio
import aiohttp

MAX_AUDIO_BYTES = 25 * 1024 * 1024
REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
MAX_REDIRECTS = 3


class ProviderError(Exception):
    """provider 层的错误，统一带上可读信息。"""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


def _origin(url: str) -> tuple[str, str, int]:
    parsed = urlsplit(url)
    scheme = parsed.scheme.lower()
    try:
        port = parsed.port
    except ValueError:
        port = None
    if port is None:
        port = {"http": 80, "https": 443}.get(scheme, 0)
    return scheme, (parsed.hostname or "").lower(), port


async def _request_same_origin(
    session: aiohttp.ClientSession,
    method: str,
    url: str,
    base_url: str,
    *,
    headers: dict[str, str],
    params: dict[str, Any] | None = None,
    json_body: Any = None,
    data: Any = None,
) -> tuple[int, Any, bytes]:
    """发请求，重定向只跟随同源，防止 API Key 被带到别的域名。"""
    allowed = _origin(base_url)
    cur_method, cur_url = method, url
    cur_params, cur_body, cur_data = params, json_body, data

    for _ in range(MAX_REDIRECTS + 1):
        async with session.request(
            cur_method,
            cur_url,
            params=cur_params,
            json=cur_body,
            data=cur_data,
            headers=headers,
            allow_redirects=False,
        ) as resp:
            body = await resp.read()
            location = resp.headers.get("Location")
            if resp.status not in REDIRECT_STATUSES or not location:
                return resp.status, resp.headers, body

            next_url = urljoin(str(resp.url), location)
            if _origin(next_url) != allowed:
                raise ProviderError(
                    f"服务返回了跨站重定向（{_origin(next_url)[1]}），"
                    "为保护密钥已拒绝跟随。请检查 base_url 配置。"
                )
            cur_params = None
            if resp.status == 303 or (
                resp.status in (301, 302) and cur_method != "GET"
            ):
                cur_method, cur_body, cur_data = "GET", None, None
            cur_url = next_url

    raise ProviderError("服务返回了过多重定向，已停止。")


def _looks_like_audio(body: bytes) -> bool:
    """粗判是不是音频。只看文件头，最少 8 字节。"""
    if not body or len(body) < 8:
        return False
    head = body[:12]
    return (
        head[:4] in (b"RIFF", b"RF64")   # wav
        or head[:3] == b"ID3"            # mp3 with id3
        or head[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2")  # mp3 frame
        or head[:4] == b"OggS"           # ogg
        or head[:4] == b"fLaC"           # flac
        or head[4:8] == b"ftyp"          # m4a/mp4
    )


@dataclass(slots=True)
class TtsRequest:
    """一次合成请求的通用参数。"""

    text: str
    voice: str
    model: str | None = None
    language: str | None = None
    instructions: str | None = None
    speed: float = 1.0
    guidance_scale: float = 1.0


class BaseProvider:
    """所有 provider 的基类。"""

    name = "base"
    label = "未命名"
    # 这个 provider 需要哪些配置项
    requires = ("api_key",)

    def __init__(self, config: Any, session: aiohttp.ClientSession) -> None:
        self.config = config
        self.session = session

    def _get(self, key: str, default: Any = None) -> Any:
        try:
            value = self.config.get(key, default)
        except AttributeError:
            value = default
        return default if value is None else value

    @property
    def base_url(self) -> str:
        return str(self._get("api_base", "") or "").strip().rstrip("/")

    @property
    def api_key(self) -> str:
        return str(self._get("api_key", "") or "").strip()

    def missing_config(self) -> str | None:
        """返回缺失的配置项名称，齐全则返回 None。"""
        for key in self.requires:
            if not str(self._get(key, "") or "").strip():
                return key
        return None

    async def synthesize(self, req: TtsRequest, *, timeout: float = 60) -> bytes:
        raise NotImplementedError

    @staticmethod
    def friendly(exc: ProviderError) -> str:
        """把错误翻译成人话。"""
        status = exc.status
        if status == 401:
            return "认证失败（401）：请检查 API Key 是否正确或已失效。"
        if status == 403:
            return "拒绝访问（403）：请检查账号权限。"
        if status == 404:
            return "找不到接口或音色（404）：请检查 base_url 和音色 ID。"
        if status == 429:
            wait = f"，请约 {int(exc.retry_after)} 秒后重试" if exc.retry_after else ""
            return f"请求过于频繁（429）{wait}。"
        if status in (500, 502, 503, 504):
            return f"服务暂时不可用（{status}），请稍后再试。"
        return f"语音合成失败：{str(exc)[:200]}"


# --------------------------------------------------------------------- BreezeBlue


class BreezeBlueProvider(BaseProvider):
    """BreezeBlue 官方接口。

    POST {base}/v1/text-to-speech/{voice_id}?output_format=wav
    Header: xi-api-key
    """

    name = "breezeblue"
    label = "BreezeBlue（官方）"
    requires = ("api_key",)

    @property
    def base_url(self) -> str:
        return str(self._get("api_base", "https://api.breeze.blue") or "").strip().rstrip("/")

    async def synthesize(self, req: TtsRequest, *, timeout: float = 60) -> bytes:
        url = f"{self.base_url}/v1/text-to-speech/{quote(req.voice, safe='')}"
        payload: dict[str, Any] = {"text": req.text}
        if req.model:
            payload["model_id"] = req.model
        if req.language:
            payload["language_code"] = req.language
        if req.instructions:
            payload["instructions"] = req.instructions

        settings: dict[str, Any] = {}
        if abs(req.speed - 1.0) > 1e-6:
            settings["speed"] = req.speed
        if abs(req.guidance_scale - 1.0) > 1e-6:
            settings["guidance_scale"] = req.guidance_scale
        if settings:
            payload["voice_settings"] = settings

        status, headers, body = await _request_same_origin(
            self.session,
            "POST",
            url,
            self.base_url,
            headers={"xi-api-key": self.api_key, "accept": "audio/*"},
            params={"output_format": "wav", "delivery": "sync"},
            json_body=payload,
        )
        if status != 200:
            raise self._error(status, headers, body)
        return self._validate(body)

    async def list_voices(self, search: str = "", limit: int = 20) -> dict[str, Any]:
        params: dict[str, Any] = {"page_size": max(1, min(limit, 100))}
        if search:
            params["search"] = search
        status, headers, body = await _request_same_origin(
            self.session,
            "GET",
            f"{self.base_url}/v1/voices",
            self.base_url,
            headers={"xi-api-key": self.api_key, "accept": "application/json"},
            params=params,
        )
        if status != 200:
            raise self._error(status, headers, body)
        try:
            data = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProviderError("返回了无法解析的响应。") from exc
        if not isinstance(data, dict):
            raise ProviderError("返回了无法解析的语音列表。")
        return data

    async def balance(self) -> float | None:
        try:
            status, _, body = await _request_same_origin(
                self.session,
                "GET",
                f"{self.base_url}/v1/balance",
                self.base_url,
                headers={"xi-api-key": self.api_key},
            )
            if status != 200:
                return None
            data = json.loads(body.decode("utf-8"))
            value = data.get("balance") if isinstance(data, dict) else None
            return float(value) if value is not None else None
        except Exception:
            return None

    @staticmethod
    def _error(status: int, headers: Any, body: bytes) -> ProviderError:
        detail = ""
        try:
            data = json.loads(body.decode("utf-8")) if body else None
            if isinstance(data, dict):
                parts = []
                for key in ("error", "detail", "message"):
                    value = data.get(key)
                    if not value:
                        continue
                    parts.append(
                        value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
                    )
                detail = " - ".join(dict.fromkeys(parts))
            elif body:
                detail = body.decode("utf-8", "ignore")
        except Exception:
            detail = ""
        detail = " ".join(detail.split())[:300]
        message = f"HTTP {status}" + (f"：{detail}" if detail else "")
        retry_after = None
        raw = headers.get("Retry-After") if headers else None
        if raw:
            try:
                retry_after = float(raw)
            except (TypeError, ValueError):
                pass
        return ProviderError(message, status=status, retry_after=retry_after)

    @staticmethod
    def _validate(body: bytes) -> bytes:
        if not body:
            raise ProviderError("服务返回了空音频。", status=200)
        if len(body) > MAX_AUDIO_BYTES:
            raise ProviderError("返回的音频过大，已丢弃。")
        if not _looks_like_audio(body):
            preview = body[:80].decode("utf-8", "ignore")
            raise ProviderError(f"返回的不是音频（{preview}）")
        return body


# --------------------------------------------------------------------- OpenAI 兼容


class OpenAIProvider(BaseProvider):
    """OpenAI 兼容接口。

    POST {base}/v1/audio/speech
    Header: Authorization: Bearer {key}
    Body: {"model": ..., "input": ..., "voice": ..., "response_format": "wav"}

    绝大多数自建服务（one-api、new-api、LocalAI、GPT-SoVITS 的 openai 兼容层、
    Edge-TTS 转发、Fish-Speech 等）都用这个格式。
    """

    name = "openai"
    label = "OpenAI 兼容（通用）"
    requires = ("api_key", "api_base", "model")

    @property
    def default_voice(self) -> str:
        return str(self._get("voice_id", "") or "").strip() or "alloy"

    async def synthesize(self, req: TtsRequest, *, timeout: float = 60) -> bytes:
        base = self.base_url
        if not base:
            raise ProviderError("请先填写 api_base（如 https://api.openai.com）")

        # 兼容用户把 /v1 也写进 base_url 的情况
        url = base + ("/audio/speech" if base.endswith("/v1") else "/v1/audio/speech")

        payload: dict[str, Any] = {
            "model": req.model or str(self._get("model", "tts-1") or "tts-1"),
            "input": req.text,
            "voice": req.voice or self.default_voice,
            "response_format": "wav",
        }
        if abs(req.speed - 1.0) > 1e-6:
            payload["speed"] = req.speed
        # instructions 不是标准字段，但部分服务支持；只在用户显式开启时发
        if req.instructions and str(self._get("send_instructions", False)).lower() in (
            "1", "true", "yes", "on",
        ):
            payload["instructions"] = req.instructions

        status, headers, body = await _request_same_origin(
            self.session,
            "POST",
            url,
            base,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "accept": "audio/*",
                "content-type": "application/json",
            },
            json_body=payload,
        )
        if status != 200:
            raise BreezeBlueProvider._error(status, headers, body)
        return BreezeBlueProvider._validate(body)

    async def list_voices(self, search: str = "", limit: int = 20) -> dict[str, Any]:
        """OpenAI 兼容接口通常没有 /voices，返回内置的常用音色名。"""
        common = ["alloy", "echo", "fable", "onyx", "nova", "shimmer", "coral", "sage"]
        voices = [
            {"voice_id": name, "name": name, "preview_url": ""}
            for name in common
            if not search or search.lower() in name
        ][:limit]
        return {"voices": voices, "total": len(voices), "builtin": True}

    async def balance(self) -> float | None:
        return None  # 标准 OpenAI 接口没有余额查询


# --------------------------------------------------------------------- 自定义


class CustomProvider(BaseProvider):
    """自定义接口：用户自己填 URL、请求体模板、响应类型。

    模板里可以用这些占位符：
        {text}   {voice}   {model}   {language}   {instructions}
    """

    name = "custom"
    label = "自定义 HTTP"
    requires = ("api_base", "custom_body")

    async def synthesize(self, req: TtsRequest, *, timeout: float = 60) -> bytes:
        base = self.base_url
        if not base:
            raise ProviderError("请先填写 api_base（完整请求地址）")

        raw_template = str(self._get("custom_body", "") or "").strip()
        if not raw_template:
            raise ProviderError("请先填写 custom_body（请求体模板）")

        # 先做占位符替换，再解析 JSON；这样值里有引号也不会把 JSON 弄坏
        safe = {
            "{text}": json.dumps(req.text, ensure_ascii=False)[1:-1],
            "{voice}": json.dumps(req.voice, ensure_ascii=False)[1:-1],
            "{model}": json.dumps(req.model or "", ensure_ascii=False)[1:-1],
            "{language}": json.dumps(req.language or "", ensure_ascii=False)[1:-1],
            "{instructions}": json.dumps(req.instructions or "", ensure_ascii=False)[1:-1],
        }
        rendered = raw_template
        for key, value in safe.items():
            rendered = rendered.replace(key, value)

        try:
            payload = json.loads(rendered)
        except json.JSONDecodeError as exc:
            raise ProviderError(f"custom_body 不是合法 JSON：{exc}") from exc

        headers: dict[str, str] = {"content-type": "application/json"}
        header_template = str(self._get("custom_headers", "") or "").strip()
        if header_template:
            try:
                extra = json.loads(header_template.replace("{api_key}", self.api_key))
                if isinstance(extra, dict):
                    headers.update({str(k): str(v) for k, v in extra.items()})
            except json.JSONDecodeError as exc:
                raise ProviderError(f"custom_headers 不是合法 JSON：{exc}") from exc
        elif self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        status, resp_headers, body = await _request_same_origin(
            self.session,
            "POST",
            base,
            base,
            headers=headers,
            json_body=payload,
        )
        if status != 200:
            raise BreezeBlueProvider._error(status, resp_headers, body)

        # 响应可能是直接音频，也可能是 JSON 里带 base64
        if _looks_like_audio(body):
            return body
        try:
            data = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProviderError("响应既不是音频也不是 JSON。") from exc

        encoded = None
        if isinstance(data, dict):
            for key in ("audio", "audio_base64", "data", "base64", "content"):
                value = data.get(key)
                if isinstance(value, str) and len(value) > 32:
                    encoded = value
                    break
        if not encoded:
            raise ProviderError("JSON 响应里找不到音频字段（试过 audio/audio_base64/data/base64/content）。")
        try:
            return base64.b64decode(encoded)
        except Exception as exc:
            raise ProviderError("base64 解码失败。") from exc

    async def list_voices(self, search: str = "", limit: int = 20) -> dict[str, Any]:
        return {"voices": [], "total": 0, "note": "自定义接口不支持自动列出音色，请手动填 voice_id"}


PROVIDERS: dict[str, type[BaseProvider]] = {
    BreezeBlueProvider.name: BreezeBlueProvider,
    OpenAIProvider.name: OpenAIProvider,
    CustomProvider.name: CustomProvider,
}


async def synthesize_with_fallback(
    primary: BaseProvider,
    request: "TtsRequest",
    *,
    timeout: float = 60,
    retries: int = 1,
    retry_delay: float = 1.0,
    fallback: BaseProvider | None = None,
    fallback_request: "TtsRequest | None" = None,
) -> tuple[bytes, str]:
    """合成音频，带降级链：主服务失败 → 重试 → 备用服务。

    返回 (音频字节, "primary"|"fallback")；全部失败抛最后一个异常。
    纯调度逻辑，方便单测。
    """
    last_exc: Exception | None = None
    attempts = max(1, int(retries) + 1)
    for i in range(attempts):
        try:
            # wait_for 兜底超时：配置里的 timeout 才真正生效
            audio = await asyncio.wait_for(
                primary.synthesize(request, timeout=timeout), timeout=timeout
            )
            return audio, "primary"
        except Exception as exc:  # noqa: BLE001 - 任何失败都进降级
            last_exc = exc
            if i < attempts - 1:
                await asyncio.sleep(max(0.0, retry_delay))
    if fallback is not None:
        try:
            audio = await asyncio.wait_for(
                fallback.synthesize(fallback_request or request, timeout=timeout),
                timeout=timeout,
            )
            return audio, "fallback"
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
    assert last_exc is not None
    raise last_exc


def build_provider(name: str, config: Any, session: aiohttp.ClientSession) -> BaseProvider:
    """按名字造一个 provider，名字不认识就回退 BreezeBlue。"""
    cls = PROVIDERS.get(str(name or "").strip().lower(), BreezeBlueProvider)
    return cls(config, session)


def provider_list() -> list[dict[str, str]]:
    """给面板用的 provider 清单。"""
    return [
        {"name": cls.name, "label": cls.label, "requires": list(cls.requires)}
        for cls in PROVIDERS.values()
    ]
