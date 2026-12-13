"""BreezeBlue 网站积分：查额度 + 每日签到。

从旧插件 astrbot_plugin_breeze_claim 移植核心逻辑，去掉了网页控制台那套。
只做四件事：
  1. 导入/校验登录 Cookie（breeze_blue_session）
  2. 查积分余额（/api/credits/summary）
  3. 手动/自动签到（/api/credits/daily-claim）
  4. 每天定时跑一次，失败重试

安全约定：
- Cookie 只存本机，文件权限设为仅当前用户可读
- 只发给 breezeblue.ai 这个域名，不跟随跨站重定向
- 日志里不打印 Cookie 内容（只打印 sha256 前 8 位用于区分账号）
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx

BASE = "https://breezeblue.ai"
DEFAULT_CLAIM_TIME = "08:10"
DEFAULT_TIMEZONE = "Asia/Shanghai"
MAX_ATTEMPTS_PER_DAY = 3
RETRY_INTERVAL = 900  # 15 分钟


class ClaimError(Exception):
    """签到相关的错误。"""


# --------------------------------------------------------------------- Cookie


def normalize_cookies(value: Any) -> list[dict[str, Any]]:
    """把用户输入的 Cookie 规范化。

    支持三种输入：
      - 一段 session 字符串
      - 完整的 Cookie 请求头（a=1; b=2）
      - JSON 数组（浏览器导出的格式）
    """
    if isinstance(value, str):
        text = value.strip()
        if len(text) > 65536:
            raise ClaimError("Cookie 内容不能超过 64 KiB")
        if text.startswith(("[", "{")):
            try:
                value = json.loads(text)
            except ValueError:
                raise ClaimError("Cookie JSON 格式无效") from None
        elif "=" in text:
            value = [
                {"name": part.strip().split("=", 1)[0],
                 "value": part.strip().split("=", 1)[1]}
                for part in text.removeprefix("Cookie:").strip().split(";")
                if "=" in part
            ]
        else:
            value = [{"name": "breeze_blue_session", "value": text}]

    if isinstance(value, dict):
        value = value.get("cookies")
    if not isinstance(value, list) or len(value) > 100:
        raise ClaimError("请输入 session 值、Cookie 请求头或 Cookie JSON")

    cookies: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, dict):
            raise ClaimError("Cookie 项必须是对象")
        domain = item.get("domain", "breezeblue.ai")
        if not isinstance(domain, str):
            raise ClaimError("Cookie 域名无效")
        domain = domain.lstrip(".").lower()
        # 只接受 breezeblue.ai 及其子域，防止把别的站 Cookie 发过来
        if domain != "breezeblue.ai" and not domain.endswith(".breezeblue.ai"):
            continue
        name, val = item.get("name"), item.get("value")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_\-]+", name):
            raise ClaimError("Cookie 名称无效")
        if (not isinstance(val, str) or not val
                or any(ord(c) < 33 or ord(c) > 126 or c == ";" for c in val)):
            raise ClaimError("Cookie 值无效")
        expires = item.get("expires", -1)
        if not isinstance(expires, (int, float)):
            raise ClaimError("Cookie 到期时间无效")
        cookies.append({
            "name": name,
            "value": val,
            "domain": "." + domain,
            "path": "/",
            "secure": True,
            "httpOnly": True,
            "expires": expires,
        })

    if not any(
        c["name"] == "breeze_blue_session" and c["domain"] == ".breezeblue.ai"
        for c in cookies
    ):
        raise ClaimError("缺少 breeze_blue_session 登录 Cookie")
    return cookies


def session_key(cookies: list[dict[str, Any]]) -> str | None:
    """给 Cookie 算个指纹，只用于日志区分账号，不打印原文。"""
    try:
        normalized = normalize_cookies(cookies)
    except (ClaimError, TypeError, AttributeError):
        return None
    for cookie in normalized:
        if (cookie["name"] == "breeze_blue_session"
                and cookie["domain"] == ".breezeblue.ai"):
            return hashlib.sha256(cookie["value"].encode("ascii")).hexdigest()[:8]
    return None


# --------------------------------------------------------------------- 客户端


class BreezeWebClient:
    """只访问 breezeblue.ai 的网页接口。"""

    def __init__(self, cookie_path: Path) -> None:
        self.cookie_path = cookie_path
        self.http = httpx.AsyncClient(
            timeout=45,
            follow_redirects=False,  # 绝不跨站跟随
            headers={
                "Origin": BASE,
                "Referer": BASE + "/app/home",
                "User-Agent": "Mozilla/5.0",
                "Accept": "application/json",
            },
        )

    def has_session(self) -> bool:
        return self.cookie_path.is_file()

    def read_cookies(self) -> list[dict[str, Any]]:
        try:
            raw = json.loads(self.cookie_path.read_text("utf-8"))
        except (OSError, ValueError):
            return []
        try:
            return normalize_cookies(raw)
        except ClaimError:
            return []

    def save_cookies(self, cookies: list[dict[str, Any]]) -> None:
        """写入并收紧权限（Windows 上 chmod 可能无效，忽略即可）。"""
        normalized = normalize_cookies(cookies)
        self.cookie_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cookie_path.with_suffix(".json.tmp")
        with tmp.open("w", encoding="utf-8") as handle:
            try:
                os.chmod(tmp, 0o600)
            except OSError:
                pass
            json.dump(normalized, handle, ensure_ascii=False, indent=1)
        tmp.replace(self.cookie_path)

    def clear(self) -> None:
        self.cookie_path.unlink(missing_ok=True)

    async def request(self, path: str, method: str = "GET") -> dict[str, Any]:
        """发请求。只发送适用于本域且未过期的 Cookie。"""
        cookies = self.read_cookies()
        if not cookies:
            return {"ok": False, "needLogin": True, "message": "请先导入登录 Cookie"}

        now = time.time()
        header = "; ".join(
            f"{c['name']}={c['value']}"
            for c in cookies
            if c["domain"].lstrip(".") == "breezeblue.ai"
            and (c["expires"] == -1 or c["expires"] > now)
        )
        try:
            response = await self.http.request(
                method,
                BASE + path,
                headers={"Cookie": header},
                **({"json": {}} if method == "POST" else {}),
            )
            if response.status_code != 200:
                code = response.status_code
                return {
                    "ok": False,
                    "needLogin": code in (401, 403),
                    "message": f"Breeze 请求失败 HTTP {code}",
                }
            data = response.json()
            if not isinstance(data, dict):
                raise ValueError
        except httpx.HTTPError:
            return {"ok": False, "message": "Breeze 网络请求失败，请稍后重试"}
        except ValueError:
            return {"ok": False, "message": "Breeze 返回了无效的 JSON 数据"}

        result: dict[str, Any] = {
            "ok": True,
            "available": data.get("daily_claim_available"),
            "amount": data.get("daily_claim_amount"),
            "nextResetAt": data.get("daily_claim_next_reset_at"),
        }
        # 查余额接口才有的字段
        if "balance" in data:
            result["balance"] = data.get("balance")
        if "daily_claim_claimed_today" in data:
            result["claimedToday"] = data.get("daily_claim_claimed_today")

        if method == "POST":
            got = bool(data.get("claimed"))
            result.update(
                claimed=got,
                credits=data.get("credits_issued", 0),
                message="领取成功" if got else "今天已领取或暂不可领取",
            )
        return result

    async def status(self) -> dict[str, Any]:
        return await self.request("/api/credits/summary", "GET")

    async def claim(self) -> dict[str, Any]:
        return await self.request("/api/credits/daily-claim", "POST")

    async def close(self) -> None:
        await self.http.aclose()


# --------------------------------------------------------------------- 服务


class ClaimService:
    """签到调度 + 状态持久化。"""

    def __init__(self, root: Path, config: dict[str, Any]) -> None:
        self.root = root
        self.client = BreezeWebClient(root / "cookies.json")
        self.state_path = root / "claim_state.json"
        self.config = config
        self.state: dict[str, Any] = self._read()
        self.lock = asyncio.Lock()
        self._task: asyncio.Task | None = None
        self._stopping = False

    def _read(self) -> dict[str, Any]:
        try:
            data = json.loads(self.state_path.read_text("utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, ValueError):
            pass
        return {}

    def _save(self) -> None:
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_suffix(".json.tmp")
            tmp.write_text(
                json.dumps(self.state, ensure_ascii=False, indent=1), encoding="utf-8"
            )
            tmp.replace(self.state_path)
        except OSError:
            pass

    def _now(self) -> datetime:
        tz = str(self.config.get("timezone", DEFAULT_TIMEZONE) or DEFAULT_TIMEZONE)
        try:
            return datetime.now(ZoneInfo(tz))
        except (ZoneInfoNotFoundError, ValueError):
            return datetime.now()

    def _completed(self, now: datetime) -> bool:
        """今天是否已经签到成功（含服务端给的重置时间）。

        重置时间带时区、now 可能不带（测试或旧调用），比较前统一成 naive 的 UTC。
        """
        reset = self.state.get("successResetAt")
        if reset:
            try:
                at = datetime.fromisoformat(reset)
                if at.tzinfo is not None:
                    at = at.astimezone(ZoneInfo("UTC")).replace(tzinfo=None)
                cmp = now if now.tzinfo is None else now.astimezone(ZoneInfo("UTC")).replace(tzinfo=None)
                if cmp < at:
                    return True
            except (ValueError, TypeError):
                pass
        return self.state.get("successDay") == now.date().isoformat()

    def snapshot(self) -> dict[str, Any]:
        """给面板/指令看的快照。"""
        now = self._now()
        key = session_key(self.client.read_cookies()) if self.client.has_session() else None
        summary = self.state.get("summary") or {}
        today = now.date().isoformat()

        if not self.client.has_session():
            auth = "unbound"
        elif summary.get("needLogin"):
            auth = "expired"
        elif summary.get("ok") and key and self.state.get("accountKey") == key:
            auth = "logged_in"
        else:
            auth = "bound"

        attempts = (
            self.state.get("attempts", 0)
            if self.state.get("attemptDay") == today else 0
        )

        # 算出下次自动签到的时间，方便面板显示
        try:
            hour, minute = map(int, str(self.config.get("claim_time", DEFAULT_CLAIM_TIME)).split(":"))
        except (ValueError, AttributeError):
            hour, minute = 8, 10
        target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if self._completed(now) or attempts >= MAX_ATTEMPTS_PER_DAY:
            target += timedelta(days=1)
        elif target <= now:
            retry = datetime.fromtimestamp(
                self.state.get("lastAttempt", 0) + RETRY_INTERVAL, now.tzinfo
            )
            target = max(now + timedelta(seconds=60), retry)

        return {
            "hasSession": self.client.has_session(),
            "auth": auth,
            "accountKey": key,
            "today": today,
            "claimedToday": self._completed(now),
            "attempts": attempts,
            "maxAttempts": MAX_ATTEMPTS_PER_DAY,
            "nextRunAt": target.isoformat() if self.client.has_session() else None,
            "balance": summary.get("balance"),
            "lastResult": self.state.get("lastResult"),
            "history": self.state.get("history", [])[:20],
            "claimTime": self.config.get("claim_time", DEFAULT_CLAIM_TIME),
            "timezone": str(self.config.get("timezone", DEFAULT_TIMEZONE)),
        }

    async def import_cookies(self, raw: Any) -> dict[str, Any]:
        cookies = normalize_cookies(raw)
        # 先存再验，验证失败就删掉，避免留下坏 Cookie
        self.client.save_cookies(cookies)
        result = await self.client.status()
        if not result.get("ok"):
            self.client.clear()
            return {
                "ok": False,
                "message": result.get("message") or "登录态验证失败，请检查 Cookie",
            }
        self.client.save_cookies(cookies)
        self.state["accountKey"] = session_key(cookies)
        self.state.pop("successDay", None)
        self.state.pop("successResetAt", None)
        self.state["attempts"] = 0
        self.state["summary"] = {**result, "at": self._now().isoformat()}
        self._save()
        return {
            "ok": True,
            "message": "登录态已验证并保存",
            "accountKey": self.state["accountKey"],
            "balance": result.get("balance"),
        }

    def start(self) -> None:
        """启动定时循环。"""
        if self._task and not self._task.done():
            return
        self._stopping = False
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        self._stopping = True
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        await self.client.close()

    async def _loop(self) -> None:
        """每 60 秒检查一次是否到点。"""
        while not self._stopping:
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception:
                # 签到失败不能影响主流程
                pass
            await asyncio.sleep(self._next_check_delay())

    def _next_check_delay(self) -> float:
        """算下一次该检查的时间（秒），限制在 60 ~ 3600 之间。

        今天已完成 / 尝试次数用完 → 睡到明天签到点；
        过了签到点还没领成 → 按 15 分钟重试间隔睡；
        没到签到点 → 睡到签到点。
        """
        now = self._now()
        try:
            hour, minute = map(
                int, str(self.config.get("claim_time", DEFAULT_CLAIM_TIME)).split(":")
            )
        except (ValueError, AttributeError):
            hour, minute = 8, 10
        target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        today = now.date().isoformat()
        attempts = (
            self.state.get("attempts", 0) if self.state.get("attemptDay") == today else 0
        )
        if self._completed_or_expired(now) or attempts >= MAX_ATTEMPTS_PER_DAY:
            target += timedelta(days=1)
        elif target <= now:
            retry_at = datetime.fromtimestamp(
                self.state.get("lastAttempt", 0) + RETRY_INTERVAL, now.tzinfo
            )
            target = max(now + timedelta(seconds=60), retry_at)
        delay = (target - now).total_seconds()
        return min(3600.0, max(60.0, delay))

    async def tick(self, *, force: bool = False) -> dict[str, Any] | None:
        """到点就签到。force=True 忽略时间判断（面板手动触发）。"""
        if not force and not self.client.has_session():
            return None

        async with self.lock:
            now = self._now()
            if not force:
                # 今天已完成（或服务端说不用领）就跳过；未领取才继续走下面的签到流程
                if self._completed_or_expired(now):
                    return None
                try:
                    hour, minute = map(
                        int, str(self.config.get("claim_time", DEFAULT_CLAIM_TIME)).split(":")
                    )
                except (ValueError, AttributeError):
                    hour, minute = 8, 10
                if now.strftime("%H:%M") < f"{hour:02d}:{minute:02d}":
                    return None

                today = now.date().isoformat()
                if self.state.get("attemptDay") != today:
                    self.state.update(attemptDay=today, attempts=0, lastAttempt=0)
                attempts = self.state.get("attempts", 0)
                if attempts >= MAX_ATTEMPTS_PER_DAY:
                    return None
                if now.timestamp() - self.state.get("lastAttempt", 0) < RETRY_INTERVAL:
                    return None
                self.state["attempts"] = attempts + 1
                self.state["lastAttempt"] = now.timestamp()
            else:
                today = now.date().isoformat()
                if self.state.get("attemptDay") != today:
                    self.state.update(attemptDay=today, attempts=0)

            result = await self.client.claim()

            # 无论成败都刷新一次概览，余额、是否领取以服务端为准
            summary = await self.client.status()
            if summary.get("ok") or summary.get("needLogin"):
                self.state["summary"] = {**summary, "at": now.isoformat()}

            complete = result.get("ok") and (
                result.get("claimed")
                or result.get("claimedToday")
                or summary.get("claimedToday")
            )
            if complete:
                self.state["successDay"] = today
                self.state["successResetAt"] = summary.get("nextResetAt") or result.get(
                    "nextResetAt"
                )

            record = {
                "at": now.isoformat(),
                "source": "手动" if force else "自动",
                "ok": bool(result.get("ok")),
                "message": result.get("message", ""),
                "credits": result.get("credits", 0),
            }
            self.state["lastResult"] = record
            self.state["history"] = [record, *self.state.get("history", [])][:50]
            self._save()
            return result

    def _completed_or_expired(self, now: datetime) -> bool:
        """今天已完成，或服务端说不用领（也都算完成）。

        注意：summary 里的 claimedToday 是抓取时刻的快照，只在当天有效；
        跨天后必须忽略，否则会一直误判“已领”而跳过自动签到。
        """
        summary = self.state.get("summary") or {}
        if self._completed(now):
            return True
        if summary.get("claimedToday") and (
            str(summary.get("at") or "")[:10] == now.date().isoformat()
        ):
            return True
        return False

    def clear_session(self) -> dict[str, Any]:
        self.client.clear()
        for key in ("accountKey", "account", "verifiedAt", "successDay", "successResetAt"):
            self.state.pop(key, None)
        self._save()
        return {"ok": True, "message": "登录 Cookie 已删除"}
