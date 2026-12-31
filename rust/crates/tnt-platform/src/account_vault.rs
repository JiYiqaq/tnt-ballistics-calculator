//! Windows DPAPI encrypted multi-server account vault & daily match quota ledger.
//!
//! Security guarantee:
//! - Passwords are encrypted via native Windows `CryptProtectData` (bound to the current
//!   Windows user logon credential) before ever touching disk (`automation_vault.json`).
//! - Format `"dpapi:<base64>"` is wire-compatible with the Python baseline while stored in
//!   Rust's isolated data directory (`%LOCALAPPDATA%\TNTBallisticsCalculatorRust`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine;
use chrono::Local;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tnt_core::profiles::resolve_rust_data_file;

const DPAPI_PREFIX: &str = "dpapi:";
const B64_PREFIX: &str = "b64:";

/// Errors emitted by [`AccountVault`] and DPAPI operations.
#[derive(Debug, Error)]
pub enum VaultError {
    #[error("私服 ID 与游戏账号均不能为空")]
    EmptyIdentity,
    #[error("Windows DPAPI CryptProtectData 加密失败: {0}")]
    DpapiProtectFailed(String),
    #[error("无法创建保险库目录 {path}: {source}")]
    CreateDir {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("无法写入保险库文件 {path}: {source}")]
    WriteFile {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("序列化保险库失败: {0}")]
    Serialize(#[from] serde_json::Error),
}

/// Encrypt `plaintext` using Windows current-user DPAPI, returning `"dpapi:<base64>"`.
pub fn dpapi_encrypt_str(plaintext: &str) -> Result<String, VaultError> {
    if plaintext.is_empty() {
        return Ok(String::new());
    }
    let raw = plaintext.as_bytes();

    #[cfg(windows)]
    {
        use windows::core::PCWSTR;
        use windows::Win32::Foundation::{HLOCAL, LocalFree};
        use windows::Win32::Security::Cryptography::{
            CryptProtectData, CRYPTPROTECT_UI_FORBIDDEN, CRYPT_INTEGER_BLOB,
        };

        let mut in_buf = raw.to_vec();
        let in_blob = CRYPT_INTEGER_BLOB {
            cbData: u32::try_from(in_buf.len())
                .map_err(|_| VaultError::DpapiProtectFailed("plaintext too large".into()))?,
            pbData: in_buf.as_mut_ptr(),
        };
        let mut out_blob = CRYPT_INTEGER_BLOB::default();
        let desc_wide: Vec<u16> = "TNT_Automation_Vault\0".encode_utf16().collect();

        // SAFETY: Valid pointers to stack-owned blobs and NUL-terminated UTF-16 description.
        let res = unsafe {
            CryptProtectData(
                &in_blob,
                PCWSTR(desc_wide.as_ptr()),
                None,
                None,
                None,
                CRYPTPROTECT_UI_FORBIDDEN,
                &mut out_blob,
            )
        };
        if let Err(err) = res {
            return Err(VaultError::DpapiProtectFailed(err.to_string()));
        }

        let enc_bytes = if !out_blob.pbData.is_null() && out_blob.cbData > 0 {
            // SAFETY: DPAPI allocated `cbData` readable bytes at `pbData`; copy then free via `LocalFree`.
            let slice =
                unsafe { std::slice::from_raw_parts(out_blob.pbData, out_blob.cbData as usize) };
            let copied = slice.to_vec();
            unsafe {
                let _ = LocalFree(HLOCAL(out_blob.pbData.cast()));
            }
            copied
        } else {
            if !out_blob.pbData.is_null() {
                unsafe {
                    let _ = LocalFree(HLOCAL(out_blob.pbData.cast()));
                }
            }
            return Err(VaultError::DpapiProtectFailed(
                "CryptProtectData returned empty buffer".into(),
            ));
        };

        Ok(format!("{DPAPI_PREFIX}{}", B64.encode(enc_bytes)))
    }

    #[cfg(not(windows))]
    {
        Ok(format!("{B64_PREFIX}{}", B64.encode(raw)))
    }
}

/// Decrypt a `"dpapi:<base64>"` token encrypted on this Windows user account.
pub fn dpapi_decrypt_str(token: &str) -> String {
    if token.is_empty() {
        return String::new();
    }
    if let Some(rest) = token.strip_prefix(B64_PREFIX) {
        return B64
            .decode(rest)
            .map(|b| String::from_utf8_lossy(&b).into_owned())
            .unwrap_or_default();
    }
    let Some(rest) = token.strip_prefix(DPAPI_PREFIX) else {
        return String::new();
    };

    #[cfg(windows)]
    {
        use windows::Win32::Foundation::{HLOCAL, LocalFree};
        use windows::Win32::Security::Cryptography::{
            CryptUnprotectData, CRYPTPROTECT_UI_FORBIDDEN, CRYPT_INTEGER_BLOB,
        };

        let Ok(mut enc_bytes) = B64.decode(rest) else {
            return String::new();
        };
        if enc_bytes.is_empty() {
            return String::new();
        }
        let Ok(cb_data) = u32::try_from(enc_bytes.len()) else {
            return String::new();
        };
        let in_blob = CRYPT_INTEGER_BLOB {
            cbData: cb_data,
            pbData: enc_bytes.as_mut_ptr(),
        };
        let mut out_blob = CRYPT_INTEGER_BLOB::default();

        // SAFETY: Valid input/output blobs; returned `pbData` is freed via `LocalFree`.
        let ok = unsafe {
            CryptUnprotectData(
                &in_blob,
                None,
                None,
                None,
                None,
                CRYPTPROTECT_UI_FORBIDDEN,
                &mut out_blob,
            )
        };
        if ok.is_err() || out_blob.pbData.is_null() {
            return String::new();
        }

        let dec = unsafe {
            let slice =
                std::slice::from_raw_parts(out_blob.pbData, out_blob.cbData as usize);
            let s = String::from_utf8_lossy(slice).into_owned();
            let _ = LocalFree(HLOCAL(out_blob.pbData.cast()));
            s
        };
        dec
    }

    #[cfg(not(windows))]
    {
        let _ = rest;
        String::new()
    }
}

fn today_str() -> String {
    Local::now().format("%Y-%m-%d").to_string()
}

/// One saved game account bound to a `server_id`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerAccount {
    pub server_id: String,
    pub username: String,
    pub enc_password: String,
    pub remark: String,
    pub enabled: bool,
    pub daily_target_override: u32,
}

impl Default for ServerAccount {
    fn default() -> Self {
        Self {
            server_id: String::new(),
            username: String::new(),
            enc_password: String::new(),
            remark: String::new(),
            enabled: true,
            daily_target_override: 0,
        }
    }
}

impl ServerAccount {
    pub fn account_id(&self) -> String {
        format!("{}:{}", self.server_id, self.username)
    }

    pub fn display_label(&self) -> String {
        if self.remark.is_empty() {
            self.username.clone()
        } else {
            format!("{} ({})", self.username, self.remark)
        }
    }
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct PersistedVaultPayload {
    #[serde(default)]
    accounts: Vec<ServerAccount>,
    #[serde(default)]
    daily_ledger: BTreeMap<String, BTreeMap<String, u32>>,
    #[serde(default)]
    daily_signin_ledger: BTreeMap<String, BTreeMap<String, u8>>,
}

/// Encrypted credential store + per-date per-account match completion & sign-in ledger.
#[derive(Debug, Clone)]
pub struct AccountVault {
    pub path: PathBuf,
    pub accounts: Vec<ServerAccount>,
    pub daily_ledger: BTreeMap<String, BTreeMap<String, u32>>,
    pub daily_signin_ledger: BTreeMap<String, BTreeMap<String, u8>>,
}

impl AccountVault {
    pub fn new(path: Option<PathBuf>) -> Self {
        Self {
            path: path.unwrap_or_else(|| resolve_rust_data_file("automation_vault.json")),
            accounts: Vec::new(),
            daily_ledger: BTreeMap::new(),
            daily_signin_ledger: BTreeMap::new(),
        }
    }

    pub fn list_accounts(&self, server_id: Option<&str>) -> Vec<&ServerAccount> {
        match server_id {
            Some(sid) if !sid.is_empty() => self
                .accounts
                .iter()
                .filter(|a| a.server_id == sid)
                .collect(),
            _ => self.accounts.iter().collect(),
        }
    }

    pub fn get_account(&self, account_id: &str) -> Option<&ServerAccount> {
        self.accounts.iter().find(|a| a.account_id() == account_id)
    }

    pub fn find_account(&self, server_id: &str, username: &str) -> Option<&ServerAccount> {
        let key = format!("{}:{}", server_id.trim(), username.trim());
        self.get_account(&key)
    }

    pub fn add_or_update_account(
        &mut self,
        server_id: &str,
        username: &str,
        password: Option<&str>,
        remark: &str,
        enabled: bool,
        daily_target_override: u32,
    ) -> Result<&ServerAccount, VaultError> {
        let sid = server_id.trim();
        let uname = username.trim();
        if sid.is_empty() || uname.is_empty() {
            return Err(VaultError::EmptyIdentity);
        }

        let target_id = format!("{sid}:{uname}");
        if let Some(idx) = self
            .accounts
            .iter()
            .position(|a| a.account_id() == target_id)
        {
            if let Some(pw) = password {
                if !pw.is_empty() {
                    self.accounts[idx].enc_password = dpapi_encrypt_str(pw)?;
                }
            }
            self.accounts[idx].remark = remark.trim().to_string();
            self.accounts[idx].enabled = enabled;
            self.accounts[idx].daily_target_override = daily_target_override;
            return Ok(&self.accounts[idx]);
        }

        let enc = match password {
            Some(pw) if !pw.is_empty() => dpapi_encrypt_str(pw)?,
            _ => String::new(),
        };
        self.accounts.push(ServerAccount {
            server_id: sid.to_string(),
            username: uname.to_string(),
            enc_password: enc,
            remark: remark.trim().to_string(),
            enabled,
            daily_target_override,
        });
        Ok(self.accounts.last().expect("just pushed"))
    }

    pub fn delete_account(&mut self, account_id: &str) -> bool {
        if let Some(idx) = self
            .accounts
            .iter()
            .position(|a| a.account_id() == account_id)
        {
            self.accounts.remove(idx);
            true
        } else {
            false
        }
    }

    pub fn get_password(&self, account_id: &str) -> String {
        match self.get_account(account_id) {
            Some(acc) if !acc.enc_password.is_empty() => dpapi_decrypt_str(&acc.enc_password),
            _ => String::new(),
        }
    }

    pub fn completed_today(&self, server_id: &str, username: &str, date_str: Option<&str>) -> u32 {
        let d = date_str
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(today_str);
        let key = format!("{}:{}", server_id.trim(), username.trim());
        self.daily_ledger
            .get(&d)
            .and_then(|m| m.get(&key))
            .copied()
            .unwrap_or(0)
    }

    pub fn target_quota_for(
        &self,
        server_id: &str,
        username: &str,
        default_quota: u32,
    ) -> u32 {
        if let Some(acc) = self.find_account(server_id, username) {
            if acc.daily_target_override > 0 {
                return acc.daily_target_override;
            }
        }
        default_quota
    }

    pub fn remaining_matches(
        &self,
        server_id: &str,
        username: &str,
        default_quota: u32,
        date_str: Option<&str>,
    ) -> u32 {
        let quota = self.target_quota_for(server_id, username, default_quota);
        if quota == 0 {
            return 0;
        }
        let done = self.completed_today(server_id, username, date_str);
        quota.saturating_sub(done)
    }

    pub fn record_match_completed(
        &mut self,
        server_id: &str,
        username: &str,
        count: i32,
        date_str: Option<&str>,
    ) -> u32 {
        let d = date_str
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(today_str);
        let key = format!("{}:{}", server_id.trim(), username.trim());
        let day_map = self.daily_ledger.entry(d).or_default();
        let prev = *day_map.get(&key).unwrap_or(&0) as i64;
        let new_val = (prev + i64::from(count)).max(0) as u32;
        day_map.insert(key, new_val);
        while self.daily_ledger.len() > 14 {
            if let Some(oldest) = self.daily_ledger.keys().next().cloned() {
                self.daily_ledger.remove(&oldest);
            } else {
                break;
            }
        }
        new_val
    }

    pub fn signin_stage_today(
        &self,
        server_id: &str,
        username: &str,
        date_str: Option<&str>,
    ) -> u8 {
        let d = date_str
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(today_str);
        let key = format!("{}:{}", server_id.trim(), username.trim());
        self.daily_signin_ledger
            .get(&d)
            .and_then(|m| m.get(&key))
            .copied()
            .unwrap_or(0)
    }

    pub fn record_signin_stage(
        &mut self,
        server_id: &str,
        username: &str,
        stage: u8,
        date_str: Option<&str>,
    ) -> u8 {
        let d = date_str
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(today_str);
        let key = format!("{}:{}", server_id.trim(), username.trim());
        let day_map = self.daily_signin_ledger.entry(d).or_default();
        let prev = *day_map.get(&key).unwrap_or(&0);
        let new_val = prev.max(stage.min(2));
        day_map.insert(key, new_val);
        while self.daily_signin_ledger.len() > 14 {
            if let Some(oldest) = self.daily_signin_ledger.keys().next().cloned() {
                self.daily_signin_ledger.remove(&oldest);
            } else {
                break;
            }
        }
        new_val
    }

    pub fn reset_today(&mut self, server_id: &str, username: &str, date_str: Option<&str>) {
        let d = date_str
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(today_str);
        let key = format!("{}:{}", server_id.trim(), username.trim());
        if let Some(m) = self.daily_ledger.get_mut(&d) {
            m.remove(&key);
        }
        if let Some(m) = self.daily_signin_ledger.get_mut(&d) {
            m.remove(&key);
        }
    }

    pub fn save(&self) -> Result<(), VaultError> {
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent).map_err(|source| VaultError::CreateDir {
                path: parent.to_path_buf(),
                source,
            })?;
        }
        let payload = PersistedVaultPayload {
            accounts: self.accounts.clone(),
            daily_ledger: self.daily_ledger.clone(),
            daily_signin_ledger: self.daily_signin_ledger.clone(),
        };
        let body = serde_json::to_string_pretty(&payload)?;
        fs::write(&self.path, body).map_err(|source| VaultError::WriteFile {
            path: self.path.clone(),
            source,
        })?;
        Ok(())
    }

    pub fn load(path: Option<&Path>) -> Self {
        let target = match path {
            Some(p) => p.to_path_buf(),
            None => resolve_rust_data_file("automation_vault.json"),
        };
        let Ok(raw) = fs::read_to_string(&target) else {
            return Self::new(Some(target));
        };
        let Ok(payload) = serde_json::from_str::<PersistedVaultPayload>(&raw) else {
            return Self::new(Some(target));
        };
        let accounts = payload
            .accounts
            .into_iter()
            .filter(|a| !a.server_id.trim().is_empty() && !a.username.trim().is_empty())
            .collect();
        Self {
            path: target,
            accounts,
            daily_ledger: payload.daily_ledger,
            daily_signin_ledger: payload.daily_signin_ledger,
        }
    }
}
