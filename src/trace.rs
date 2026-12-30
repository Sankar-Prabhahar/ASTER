use anyhow::Result;
use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeTrace {
    pub node_id: usize,
    pub kind: String,
    pub label: String,
    pub var: Option<String>,
    pub input_hash: String,
    pub output_hash: String,
    pub duration_ms: f64,
    pub prompt_tokens: Option<i64>,
    pub completion_tokens: Option<i64>,
    pub cache_status: String,
    pub error: Option<String>,
    pub output_type: String,
    #[serde(default)]
    pub prompt_ms: f64,
    #[serde(default)]
    pub schema_ms: f64,
    #[serde(default)]
    pub ttft_ms: f64,
    #[serde(default)]
    pub gen_ms: f64,
    #[serde(default)]
    pub validation_ms: f64,
    #[serde(default)]
    pub repair_attempts: i64,
    #[serde(default)]
    pub escalations: i64,
    #[serde(default)]
    pub cache_hit: bool,
    /// Content recording (opt-in ASTER_RECORD_CONTENT=1 only; privacy default is hashes).
    /// Required for trace compilation / rule learning.
    #[serde(default)]
    pub input_value: Option<serde_json::Value>,
    #[serde(default)]
    pub output_value: Option<serde_json::Value>,
    /// Verification provenance (always recorded, no content needed):
    /// schema validity is NOT semantic correctness — `confirmed` requires both
    /// schema validation and successful independent `verify` assertions.
    #[serde(default)]
    pub model_id: Option<String>,
    #[serde(default)]
    pub prompt_version: Option<String>,
    #[serde(default)]
    pub schema_version: Option<String>,
    #[serde(default)]
    pub schema_valid: Option<bool>,
    #[serde(default)]
    pub semantic_verified: Option<bool>,
    #[serde(default)]
    pub confirmed: Option<bool>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunTrace {
    pub run_id: String,
    pub workflow: String,
    pub workflow_version: String,
    pub started_at: String,
    pub duration_ms: f64,
    pub success: bool,
    pub model_calls: i64,
    pub prompt_tokens: Option<i64>,
    pub completion_tokens: Option<i64>,
    pub fallback: bool,
    pub fallback_reason: Option<String>,
    pub nodes: Vec<NodeTrace>,
    pub result_hash: String,
}
impl RunTrace {
    pub fn to_json_pretty(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_default()
    }
}

pub fn hash_value(v: &serde_json::Value) -> String {
    let canon = serde_json::to_string(v).unwrap_or_default();
    let mut h = Sha256::new();
    h.update(canon.as_bytes());
    hex::encode(h.finalize())
}
pub fn now_iso() -> String {
    // simple UTC-ish timestamp without chrono dependency: days since epoch from SystemTime
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format!("unix:{}", secs)
}
pub fn new_run_id() -> String {
    let n = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("run-{}-{}", n, std::process::id())
}

pub struct TraceStore {
    pub db_path: PathBuf,
    conn: std::sync::Mutex<Connection>,
    ephemeral_dir: Option<PathBuf>,
}
impl Drop for TraceStore {
    fn drop(&mut self) {
        if let Some(dir) = &self.ephemeral_dir {
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}
impl TraceStore {
    pub fn open(dir: &Path) -> Result<Self> {
        std::fs::create_dir_all(dir)?;
        let db_path = dir.join("traces.db");
        let conn = Connection::open(&db_path)?;
        // WAL + synchronous=NORMAL: measured 8.6ms -> 0.48ms per trace record
        // (18x) on this machine; the trace write was the daemon's dominant
        // per-request cost. Durability trade, stated honestly:
        // - application/process crash (the failure mode crash_eval.py tests):
        //   fully durable — committed transactions live in the WAL file.
        // - OS/power loss: the most recent un-fsynced trace tail (sub-second
        //   window) may be lost. Traces are observability/JIT input, not
        //   correctness state; act side-effect checkpoints use a separate
        //   atomic-rename + fsync path (runtime.rs) and are unaffected.
        // journal_mode is persistent in the DB file (existing delete-mode DBs
        // are migrated on first open); synchronous is per-connection.
        conn.execute_batch("PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;")?;
        conn.execute_batch("CREATE TABLE IF NOT EXISTS runs (run_id TEXT PRIMARY KEY, workflow TEXT, started_at TEXT, duration_ms REAL, success INTEGER, model_calls INTEGER, prompt_tokens INTEGER, completion_tokens INTEGER, fallback INTEGER, fallback_reason TEXT, trace_json TEXT);")?;
        Ok(Self {
            db_path,
            conn: std::sync::Mutex::new(conn),
            ephemeral_dir: None,
        })
    }
    /// Isolated ephemeral store: unique temp dir per instance (safe under parallel
    /// tests/processes), removed on drop.
    pub fn in_memory() -> Result<Self> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let n = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "aster-traces-mem-{}-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed),
            n
        ));
        let mut store = Self::open(&dir)?;
        store.ephemeral_dir = Some(dir);
        Ok(store)
    }
    pub fn record(&self, t: &RunTrace) -> Result<()> {
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "INSERT OR REPLACE INTO runs VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11)",
            params![
                t.run_id,
                t.workflow,
                t.started_at,
                t.duration_ms,
                if t.success { 1 } else { 0 },
                t.model_calls,
                t.prompt_tokens,
                t.completion_tokens,
                if t.fallback { 1 } else { 0 },
                t.fallback_reason,
                serde_json::to_string(t)?
            ],
        )?;
        Ok(())
    }
    pub fn list(&self, limit: usize) -> Result<Vec<RunTrace>> {
        let conn = self.conn.lock().unwrap();
        // rowid tie-break: started_at has 1-second resolution, so same-second runs
        // would otherwise come back in nondeterministic order.
        let mut stmt = conn
            .prepare("SELECT trace_json FROM runs ORDER BY started_at DESC, rowid DESC LIMIT ?1")?;
        let rows = stmt.query_map(params![limit as i64], |r| r.get::<_, String>(0))?;
        let mut out = Vec::new();
        for r in rows {
            let s = r?;
            if let Ok(t) = serde_json::from_str::<RunTrace>(&s) {
                out.push(t);
            }
        }
        Ok(out)
    }
    pub fn get(&self, run_id: &str) -> Result<Option<RunTrace>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare("SELECT trace_json FROM runs WHERE run_id=?1")?;
        let mut rows = stmt.query(params![run_id])?;
        if let Some(row) = rows.next()? {
            let s: String = row.get(0)?;
            Ok(serde_json::from_str(&s).ok())
        } else {
            Ok(None)
        }
    }
    pub fn for_workflow(&self, workflow: &str) -> Result<Vec<RunTrace>> {
        self.list(10000)
            .map(|v| v.into_iter().filter(|t| t.workflow == workflow).collect())
    }
    /// Export traces as JSONL to dir (for `aster optimize --traces`).
    pub fn export_jsonl(&self, dir: &Path) -> Result<usize> {
        std::fs::create_dir_all(dir)?;
        let runs = self.list(10000)?;
        let path = dir.join("traces.jsonl");
        let mut s = String::new();
        for r in &runs {
            s.push_str(&serde_json::to_string(r)?);
            s.push('\n');
        }
        std::fs::write(&path, s)?;
        Ok(runs.len())
    }
    pub fn db_file(&self) -> String {
        self.db_path.display().to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic guard for the WAL trace-store configuration (measured
    /// 18x faster trace writes than the default journal mode; see TraceStore::open).
    #[test]
    fn trace_store_uses_wal_journal_mode() {
        let store = TraceStore::in_memory().unwrap();
        let conn = store.conn.lock().unwrap();
        let mode: String = conn
            .query_row("PRAGMA journal_mode;", [], |r| r.get(0))
            .unwrap();
        assert_eq!(mode.to_lowercase(), "wal", "trace store must use WAL");
    }
}

pub fn load_traces_from_dir(dir: &Path) -> Vec<RunTrace> {
    let mut out = Vec::new();
    // Read-only: never create a trace DB in a foreign directory as a side
    // effect of reading it (the old code opened the store unconditionally,
    // leaving an empty traces.db behind in any dir passed to `optimize`).
    if dir.join("traces.db").exists() {
        if let Ok(store) = TraceStore::open(dir) {
            if let Ok(v) = store.list(10000) {
                out.extend(v);
            }
        }
    }
    // also JSONL files
    if let Ok(entries) = std::fs::read_dir(dir) {
        for e in entries.flatten() {
            let p = e.path();
            if p.extension().map(|x| x == "jsonl").unwrap_or(false) {
                if let Ok(txt) = std::fs::read_to_string(&p) {
                    for line in txt.lines() {
                        if let Ok(t) = serde_json::from_str::<RunTrace>(line) {
                            out.push(t);
                        }
                    }
                }
            }
        }
    }
    out
}
