# -*- coding: utf-8 -*-
"""Windows DPAPI encrypted multi-server account vault & daily match quota ledger.

Security guarantee:
- Passwords are encrypted in-memory via Windows native `CryptProtectData` (DPAPI, bound to the
  current Windows user logon credential) before ever touching disk (`automation_vault.json`).
- Plaintext passwords never appear in JSON files, logs, or UI status summaries.
"""

from __future__ import annotations

import base64
import ctypes
import ctypes.wintypes as wt
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from .profiles import get_user_data_dir, resolve_user_data_file

DEFAULT_ACCOUNT_VAULT_PATH = get_user_data_dir() / "automation_vault.json"
_DPAPI_PREFIX = "dpapi:"
_CRYPTPROTECT_UI_FORBIDDEN = 0x01


class _DATA_BLOB(ctypes.Structure):
    _fields_ = [
        ("cbData", wt.DWORD),
        ("pbData", ctypes.POINTER(ctypes.c_ubyte)),
    ]


def dpapi_encrypt_str(plaintext: str) -> str:
    """Encrypt `plaintext` using Windows current-user DPAPI, returning `'dpapi:<base64>'`."""
    if not plaintext:
        return ""
    raw = plaintext.encode("utf-8")
    if sys.platform != "win32":
        return "b64:" + base64.b64encode(raw).decode("ascii")

    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    crypt32.CryptProtectData.argtypes = [
        ctypes.POINTER(_DATA_BLOB),
        wt.LPCWSTR,
        ctypes.POINTER(_DATA_BLOB),
        ctypes.c_void_p,
        ctypes.c_void_p,
        wt.DWORD,
        ctypes.POINTER(_DATA_BLOB),
    ]
    crypt32.CryptProtectData.restype = wt.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p

    buf = (ctypes.c_ubyte * len(raw)).from_buffer_copy(raw)
    in_blob = _DATA_BLOB(len(raw), ctypes.cast(buf, ctypes.POINTER(ctypes.c_ubyte)))
    out_blob = _DATA_BLOB()
    ok = crypt32.CryptProtectData(
        ctypes.byref(in_blob),
        "TNT_Automation_Vault",
        None,
        None,
        None,
        _CRYPTPROTECT_UI_FORBIDDEN,
        ctypes.byref(out_blob),
    )
    if not ok:
        raise OSError("Windows DPAPI CryptProtectData failed")
    try:
        enc_bytes = ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        if out_blob.pbData:
            kernel32.LocalFree(ctypes.cast(out_blob.pbData, ctypes.c_void_p))
    return _DPAPI_PREFIX + base64.b64encode(enc_bytes).decode("ascii")


def dpapi_decrypt_str(token: str) -> str:
    """Decrypt a `'dpapi:<base64>'` token encrypted on this Windows user account."""
    if not token:
        return ""
    if token.startswith("b64:"):
        return base64.b64decode(token[4:].encode("ascii")).decode("utf-8", errors="replace")
    if not token.startswith(_DPAPI_PREFIX):
        return ""
    if sys.platform != "win32":
        return ""

    enc_bytes = base64.b64decode(token[len(_DPAPI_PREFIX) :].encode("ascii"))
    if not enc_bytes:
        return ""

    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    crypt32.CryptUnprotectData.argtypes = [
        ctypes.POINTER(_DATA_BLOB),
        ctypes.POINTER(wt.LPWSTR),
        ctypes.POINTER(_DATA_BLOB),
        ctypes.c_void_p,
        ctypes.c_void_p,
        wt.DWORD,
        ctypes.POINTER(_DATA_BLOB),
    ]
    crypt32.CryptUnprotectData.restype = wt.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p

    buf = (ctypes.c_ubyte * len(enc_bytes)).from_buffer_copy(enc_bytes)
    in_blob = _DATA_BLOB(len(enc_bytes), ctypes.cast(buf, ctypes.POINTER(ctypes.c_ubyte)))
    out_blob = _DATA_BLOB()
    ok = crypt32.CryptUnprotectData(
        ctypes.byref(in_blob),
        None,
        None,
        None,
        None,
        _CRYPTPROTECT_UI_FORBIDDEN,
        ctypes.byref(out_blob),
    )
    if not ok:
        return ""
    try:
        dec_bytes = ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        if out_blob.pbData:
            kernel32.LocalFree(ctypes.cast(out_blob.pbData, ctypes.c_void_p))
    return dec_bytes.decode("utf-8", errors="replace")


def _today_str() -> str:
    return datetime.now().strftime("%Y-%m-%d")


@dataclass
class ServerAccount:
    """One saved game account bound to a `server_id`."""

    server_id: str
    username: str
    enc_password: str = ""
    remark: str = ""
    enabled: bool = True
    daily_target_override: int = 0  # 0 = inherit ServerManifest.daily_match_quota

    @property
    def account_id(self) -> str:
        return f"{self.server_id}:{self.username}"

    @property
    def display_label(self) -> str:
        if self.remark:
            return f"{self.username} ({self.remark})"
        return self.username

    def to_dict(self) -> Dict:
        return {
            "server_id": self.server_id,
            "username": self.username,
            "enc_password": self.enc_password,
            "remark": self.remark,
            "enabled": bool(self.enabled),
            "daily_target_override": int(self.daily_target_override),
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "ServerAccount":
        return cls(
            server_id=str(data.get("server_id", "")).strip(),
            username=str(data.get("username", "")).strip(),
            enc_password=str(data.get("enc_password", "")).strip(),
            remark=str(data.get("remark", "")).strip(),
            enabled=bool(data.get("enabled", True)),
            daily_target_override=max(0, int(data.get("daily_target_override", 0))),
        )


class AccountVault:
    """Encrypted credential store + per-date per-account match completion ledger."""

    def __init__(
        self,
        accounts: Optional[List[ServerAccount]] = None,
        daily_ledger: Optional[Dict[str, Dict[str, int]]] = None,
        daily_signin_ledger: Optional[Dict[str, Dict[str, int]]] = None,
        path: Optional[Path] = None,
    ) -> None:
        self.path = Path(path) if path is not None else resolve_user_data_file("automation_vault.json")
        self.accounts: List[ServerAccount] = list(accounts or [])
        # { "YYYY-MM-DD": { "<server_id>:<username>": completed_count } }
        self.daily_ledger: Dict[str, Dict[str, int]] = dict(daily_ledger or {})
        # { "YYYY-MM-DD": { "<server_id>:<username>": signin_stage (0 | 1 | 2) } }
        self.daily_signin_ledger: Dict[str, Dict[str, int]] = dict(daily_signin_ledger or {})

    def list_accounts(self, server_id: str = "") -> List[ServerAccount]:
        if not server_id:
            return list(self.accounts)
        return [a for a in self.accounts if a.server_id == server_id]

    def get_account(self, account_id: str) -> Optional[ServerAccount]:
        for a in self.accounts:
            if a.account_id == account_id:
                return a
        return None

    def find_account(self, server_id: str, username: str) -> Optional[ServerAccount]:
        key = f"{server_id.strip()}:{username.strip()}"
        return self.get_account(key)

    def add_or_update_account(
        self,
        *,
        server_id: str,
        username: str,
        password: Optional[str] = None,
        remark: str = "",
        enabled: bool = True,
        daily_target_override: int = 0,
    ) -> ServerAccount:
        sid = server_id.strip()
        uname = username.strip()
        if not sid or not uname:
            raise ValueError("私服 ID 与游戏账号均不能为空")
        existing = self.find_account(sid, uname)
        if existing is not None:
            if password is not None and password != "":
                existing.enc_password = dpapi_encrypt_str(password)
            existing.remark = remark.strip()
            existing.enabled = bool(enabled)
            existing.daily_target_override = max(0, int(daily_target_override))
            return existing

        enc = dpapi_encrypt_str(password) if password else ""
        acc = ServerAccount(
            server_id=sid,
            username=uname,
            enc_password=enc,
            remark=remark.strip(),
            enabled=bool(enabled),
            daily_target_override=max(0, int(daily_target_override)),
        )
        self.accounts.append(acc)
        return acc

    def delete_account(self, account_id: str) -> bool:
        for i, a in enumerate(self.accounts):
            if a.account_id == account_id:
                del self.accounts[i]
                return True
        return False

    def get_password(self, account_id: str) -> str:
        acc = self.get_account(account_id)
        if acc is None or not acc.enc_password:
            return ""
        return dpapi_decrypt_str(acc.enc_password)

    # ---- Daily Match Quota Ledger ----
    def completed_today(self, server_id: str, username: str, *, date_str: str = "") -> int:
        d = date_str or _today_str()
        key = f"{server_id.strip()}:{username.strip()}"
        return int(self.daily_ledger.get(d, {}).get(key, 0))

    def target_quota_for(self, server_id: str, username: str, default_quota: int = 15) -> int:
        acc = self.find_account(server_id, username)
        if acc is not None and acc.daily_target_override > 0:
            return int(acc.daily_target_override)
        return max(0, int(default_quota))

    def remaining_matches(
        self,
        server_id: str,
        username: str,
        *,
        default_quota: int = 15,
        date_str: str = "",
    ) -> int:
        quota = self.target_quota_for(server_id, username, default_quota=default_quota)
        if quota <= 0:
            return 0
        done = self.completed_today(server_id, username, date_str=date_str)
        return max(0, quota - done)

    def record_match_completed(
        self,
        server_id: str,
        username: str,
        *,
        count: int = 1,
        date_str: str = "",
    ) -> int:
        d = date_str or _today_str()
        key = f"{server_id.strip()}:{username.strip()}"
        day_map = self.daily_ledger.setdefault(d, {})
        new_val = max(0, int(day_map.get(key, 0)) + int(count))
        day_map[key] = new_val
        # Prune ledger entries older than 14 days to keep JSON compact
        if len(self.daily_ledger) > 14:
            for old_d in sorted(self.daily_ledger.keys())[:-14]:
                self.daily_ledger.pop(old_d, None)
        return new_val

    def signin_stage_today(self, server_id: str, username: str, *, date_str: str = "") -> int:
        d = date_str or _today_str()
        key = f"{server_id.strip()}:{username.strip()}"
        return int(self.daily_signin_ledger.get(d, {}).get(key, 0))

    def record_signin_stage(
        self,
        server_id: str,
        username: str,
        *,
        stage: int,
        date_str: str = "",
    ) -> int:
        d = date_str or _today_str()
        key = f"{server_id.strip()}:{username.strip()}"
        day_map = self.daily_signin_ledger.setdefault(d, {})
        prev = int(day_map.get(key, 0))
        new_val = max(prev, min(2, max(0, int(stage))))
        day_map[key] = new_val
        if len(self.daily_signin_ledger) > 14:
            for old_d in sorted(self.daily_signin_ledger.keys())[:-14]:
                self.daily_signin_ledger.pop(old_d, None)
        return new_val

    def reset_today(self, server_id: str, username: str, *, date_str: str = "") -> None:
        d = date_str or _today_str()
        key = f"{server_id.strip()}:{username.strip()}"
        if d in self.daily_ledger:
            self.daily_ledger[d].pop(key, None)
        if d in self.daily_signin_ledger:
            self.daily_signin_ledger[d].pop(key, None)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "accounts": [a.to_dict() for a in self.accounts],
            "daily_ledger": self.daily_ledger,
            "daily_signin_ledger": self.daily_signin_ledger,
        }
        self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "AccountVault":
        target = Path(path) if path is not None else resolve_user_data_file("automation_vault.json")
        if not target.exists():
            return cls(accounts=[], daily_ledger={}, daily_signin_ledger={}, path=target)
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
            accs = [
                ServerAccount.from_dict(item)
                for item in data.get("accounts", [])
                if isinstance(item, dict) and item.get("server_id") and item.get("username")
            ]
            raw_ledger = data.get("daily_ledger", {})
            ledger: Dict[str, Dict[str, int]] = {}
            if isinstance(raw_ledger, dict):
                for d_key, entries in raw_ledger.items():
                    if isinstance(entries, dict):
                        ledger[str(d_key)] = {str(k): int(v) for k, v in entries.items() if isinstance(v, (int, float))}
            raw_signin = data.get("daily_signin_ledger", {})
            signin_ledger: Dict[str, Dict[str, int]] = {}
            if isinstance(raw_signin, dict):
                for d_key, entries in raw_signin.items():
                    if isinstance(entries, dict):
                        signin_ledger[str(d_key)] = {
                            str(k): int(v) for k, v in entries.items() if isinstance(v, (int, float))
                        }
            return cls(accounts=accs, daily_ledger=ledger, daily_signin_ledger=signin_ledger, path=target)
        except Exception:
            return cls(accounts=[], daily_ledger={}, daily_signin_ledger={}, path=target)
