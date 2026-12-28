//! Shared durable JSON recorder. No Python or framework dependency.
#[path = "recorder_platform.rs"]
mod platform;
#[derive(Debug)]
pub enum RecorderError { Invalid(String), Io(std::io::Error), Runtime(String) }
impl std::fmt::Display for RecorderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self { Self::Invalid(s) | Self::Runtime(s) => f.write_str(s), Self::Io(e) => e.fmt(f) }
    }
}
impl std::error::Error for RecorderError {}
fn invalid(value: impl Into<String>) -> RecorderError { RecorderError::Invalid(value.into()) }
fn runtime_error(value: impl Into<String>) -> RecorderError { RecorderError::Runtime(value.into()) }

#[cfg(test)]
mod tests {
    use super::*;
    struct TestDir(std::path::PathBuf);
    impl TestDir {
        fn path(&self) -> &std::path::Path {
            &self.0
        }
    }
    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    fn testdir() -> TestDir {
        let p = std::env::temp_dir().join(run_id());
        std::fs::create_dir(&p).unwrap();
        TestDir(p)
    }
    #[test]
    fn concurrent_close_drains_and_allows_immediate_reopen() {
        let dir = testdir();
        let r =
            Arc::new(Recorder::new(dir.path().to_str().unwrap().into(), 1024, 128, 16384).unwrap());
        for i in 0..100 {
            assert!(r.append(format!("{{\"n\":{i}}}")));
        }
        let a = r.clone();
        let b = r.clone();
        let t1 = thread::spawn(move || a.barrier(true));
        let t2 = thread::spawn(move || b.barrier(true));
        for result in [t1.join().unwrap(), t2.join().unwrap()] {
            let status: serde_json::Value = serde_json::from_str(&result).unwrap();
            assert_eq!(status["accepted"], 100);
            assert_eq!(status["durable"], 100);
            assert_eq!(status["closed"], true);
        }
        assert!(!r.append("{}".into()));
        let reopened = Recorder::new(dir.path().to_str().unwrap().into(), 4, 128, 16384).unwrap();
        assert_ne!(r.shared.run_id, reopened.shared.run_id);
        reopened.barrier(true);
    }
    #[test]
    fn invalid_record_and_capacity_failure_are_visible_and_sticky() {
        let dir = testdir();
        let r = Recorder::new(dir.path().to_str().unwrap().into(), 1, 128, 1024).unwrap();
        assert!(!r.append("[1,2]".into()));
        assert!(!r.append("{}".into()));
        assert!(
            serde_json::from_str::<serde_json::Value>(&r.status()).unwrap()["error"].is_string()
        );
        r.barrier(true);
        let r = Recorder::new(dir.path().to_str().unwrap().into(), 1, 128, 1024).unwrap();
        // Hold the outstanding reservation to deterministically exercise queue saturation.
        r.shared.state.lock().unwrap().outstanding = 1;
        assert!(!r.append("{}".into()));
        assert!(r.status().contains("capacity exhausted"));
        r.barrier(true);
    }
    #[test]
    fn retired_entry_disappearing_during_scan_is_not_storage_failure() {
        let dir = testdir();
        let file = dir.path().join("retired.log");
        std::fs::write(&file, b"sealed").unwrap();
        let entry = std::fs::read_dir(dir.path()).unwrap().next().unwrap().unwrap();
        std::fs::remove_file(file).unwrap();
        assert_eq!(entry_size_if_present(&entry).unwrap(), 0);
    }
    #[test]
    fn worker_retains_first_storage_error_after_later_queued_records() {
        let dir = testdir();
        let lock = std::fs::File::create(dir.path().join("lock")).unwrap();
        let shared = Arc::new(Shared { state: Mutex::new(State {
            error: Some("storage: original error".into()), outstanding: 1, accepted: 1,
            ..State::default()
        }), completion: Condvar::new(), run_id: run_id(), source_schema: SCHEMA_NATIVE_LOG });
        let (tx, rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        tx.send(Command::Record("{}".into(), 1, false)).unwrap();
        tx.send(Command::Close(done_tx)).unwrap();
        worker(dir.path().to_path_buf(), rx, shared.clone(), 128, 1024, lock);
        done_rx.recv().unwrap();
        assert_eq!(shared.state.lock().unwrap().error.as_deref(), Some("storage: original error"));
    }
    #[test]
    fn filesystem_failure_does_not_advance_durable() {
        let dir = testdir();
        let r = Recorder::new(dir.path().to_str().unwrap().into(), 4, 128, 1024).unwrap();
        std::fs::remove_dir_all(dir.path()).unwrap();
        assert!(r.append("{}".into()));
        let status: serde_json::Value = serde_json::from_str(&r.barrier(false)).unwrap();
        assert_eq!(status["durable"], 0);
        assert!(status["error"].is_string());
        r.barrier(true);
    }
    #[test]
    fn owned_records_become_sealed_durable_files() {
        let dir = testdir();
        let r = Recorder::new(dir.path().to_str().unwrap().into(), 4, 128, 1024).unwrap();
        assert!(r.append("{\"price\":\"1.00000001\"}".into()));
        let status: serde_json::Value = serde_json::from_str(&r.barrier(false)).unwrap();
        assert_eq!(status["durable"], 1);
        let logs: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .flatten()
            .filter(|e| e.path().extension().is_some_and(|s| s == "log"))
            .collect();
        assert_eq!(logs.len(), 1);
        assert_eq!(
            std::fs::read_to_string(logs[0].path()).unwrap(),
            "{\"price\":\"1.00000001\"}\n"
        );
        r.barrier(true);
    }
    #[test]
    fn disk_limit_is_sticky_and_never_claims_durability() {
        let dir = testdir();
        let r = Recorder::new(dir.path().to_str().unwrap().into(), 4, 128, 2).unwrap();
        assert!(r.append("{}".into()));
        let s: serde_json::Value = serde_json::from_str(&r.barrier(false)).unwrap();
        assert_eq!(s["durable"], 0);
        assert!(s["error"].is_string());
        assert!(!r.append("{}".into()));
        r.barrier(true);
    }
    #[test]
    fn capacity_flush_retries_original_batches_in_order_after_proven_retirement() {
        let dir = testdir();
        let r = Recorder::new(dir.path().to_str().unwrap().into(), 8, 128, 300).unwrap();
        let line = |n| format!("{{\"n\":{n},\"body\":\"{}\"}}", "x".repeat(80));
        let mut observed = Vec::new();
        let retire = |observed: &mut Vec<String>| {
            let mut logs = fs::read_dir(dir.path()).unwrap().flatten()
                .filter(|e| e.path().extension().is_some_and(|s| s == "log"))
                .map(|e| e.path()).collect::<Vec<_>>();
            logs.sort();
            assert_eq!(logs.len(), 1);
            let path = &logs[0];
            // The fixture verifies the complete sealed bytes before retiring them.
            observed.push(fs::read_to_string(path).unwrap());
            fs::remove_file(path).unwrap();
            fs::remove_file(path.with_extension("native-time.json")).unwrap();
        };
        assert!(r.append(line(1)));
        assert_eq!(serde_json::from_str::<serde_json::Value>(&r.flush()).unwrap()["durable"], 1);
        assert!(r.append(line(2)));
        assert!(r.append(line(3))); // Separate segment-sized batches, both already accepted.
        let failed: serde_json::Value = serde_json::from_str(&r.flush()).unwrap();
        assert_eq!(failed["accepted"], 3);
        assert_eq!(failed["durable"], 1);
        let outstanding = r.shared.state.lock().unwrap().outstanding;
        assert_eq!(outstanding, 2);
        assert!(!r.append(line(4)));
        retire(&mut observed);
        let partial: serde_json::Value = serde_json::from_str(&r.flush()).unwrap();
        assert_eq!(partial["durable"], 2);
        assert!(partial["error"].is_string()); // Later accepted batch still has no room.
        let outstanding = r.shared.state.lock().unwrap().outstanding;
        assert_eq!(outstanding, 1);
        r.flush(); // Repeated full-quota retry must not duplicate the durable batch.
        retire(&mut observed);
        let recovered: serde_json::Value = serde_json::from_str(&r.flush()).unwrap();
        assert_eq!(recovered["accepted"], 3);
        assert_eq!(recovered["durable"], 3);
        assert!(recovered["error"].is_null());
        let outstanding = r.shared.state.lock().unwrap().outstanding;
        assert_eq!(outstanding, 0);
        retire(&mut observed);
        assert_eq!(observed, (1..=3).map(|n| format!("{}\n", line(n))).collect::<Vec<_>>());
        assert!(r.append(line(4)));
        let closed: serde_json::Value = serde_json::from_str(&r.close()).unwrap();
        assert_eq!(closed["accepted"], 4);
        assert_eq!(closed["durable"], 4);
        assert!(closed["closed"].as_bool().unwrap());
    }
    #[test]
    fn capacity_close_without_room_keeps_gap_visible_and_creates_no_partial_source() {
        let dir = testdir();
        let r = Recorder::new(dir.path().to_str().unwrap().into(), 4, 128, 2).unwrap();
        assert!(r.append("{}".into()));
        let closed: serde_json::Value = serde_json::from_str(&r.close()).unwrap();
        assert_eq!(closed["accepted"], 1);
        assert_eq!(closed["durable"], 0);
        assert!(closed["error"].is_string());
        assert!(!fs::read_dir(dir.path()).unwrap().flatten().any(|e|
            e.path().extension().is_some_and(|s| s == "log" || s == "pending")));
    }
    #[cfg(unix)]
    #[test]
    fn native_capacity_retry_keeps_encoded_bytes_clock_and_sequence() {
        use std::os::unix::fs::PermissionsExt;
        use std::sync::atomic::{AtomicUsize, Ordering};
        let dir = testdir();
        fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o700)).unwrap();
        let root = fs::canonicalize(dir.path()).unwrap();
        let r = Recorder::new_native(root.to_str().unwrap().into(), 4, 128, 4400).unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let first = format!("{}\n", "a".repeat(80));
        let second = format!("{}\n", "b".repeat(80));
        for (line, clock) in [(first.clone(), 1793059200000000001), (second.clone(), 1793059200000000002)] {
            let calls = calls.clone();
            assert!(r.append_native(move || { calls.fetch_add(1, Ordering::SeqCst); line }, clock));
            r.flush();
        }
        let failed: serde_json::Value = serde_json::from_str(&r.status()).unwrap();
        assert_eq!(failed["durable"], 1);
        assert_eq!(failed["error"], DISK_BUDGET_ERROR);
        let name = format!("{}-00000000000000000000.log", r.shared.run_id);
        let source = root.join(format!("{name}.source.json"));
        let proof: serde_json::Value = serde_json::from_slice(&fs::read(&source).unwrap()).unwrap();
        assert_eq!(proof["sealed"], true);
        assert_eq!(fs::read_to_string(root.join(&name)).unwrap(), first);
        fs::remove_file(root.join(name)).unwrap();
        fs::remove_file(source).unwrap();
        let recovered: serde_json::Value = serde_json::from_str(&r.flush()).unwrap();
        assert_eq!(recovered["accepted"], 2);
        assert_eq!(recovered["durable"], 2);
        assert!(recovered["error"].is_null());
        assert_eq!(calls.load(Ordering::SeqCst), 2); // Formatter never runs again on retry.
        let name = format!("{}-00000000000000000001.log", r.shared.run_id);
        assert_eq!(fs::read_to_string(root.join(&name)).unwrap(), second);
        let source: serde_json::Value = serde_json::from_slice(&fs::read(root.join(format!("{name}.source.json"))).unwrap()).unwrap();
        assert_eq!(source["native_time_anchor"]["start_ts_ns"], 1793059200000000002u64);
        r.close();
    }
    #[test]
    fn partial_io_failure_never_retries_and_recovery_preserves_original_bytes() {
        let dir = testdir();
        let r = Recorder::new(dir.path().to_str().unwrap().into(), 4, 128, 65536).unwrap();
        let stem = format!("{}-00000000000000000000", r.shared.run_id);
        let final_path = dir.path().join(format!("{stem}.log"));
        // Force rename to fail after real anchor/pending writes and fsync.
        fs::create_dir(&final_path).unwrap();
        assert!(r.append("{\"original\":1}".into()));
        let failed: serde_json::Value = serde_json::from_str(&r.flush()).unwrap();
        assert_eq!(failed["durable"], 0);
        assert!(failed["error"].is_string());
        assert_ne!(failed["error"], DISK_BUDGET_ERROR);
        let pending = dir.path().join(format!("{stem}.pending"));
        let original = fs::read(&pending).unwrap();
        assert_eq!(original, b"{\"original\":1}\n");
        fs::remove_dir(&final_path).unwrap();
        let retried: serde_json::Value = serde_json::from_str(&r.flush()).unwrap();
        assert_eq!(retried["durable"], 0);
        assert_eq!(retried["error"], failed["error"]);
        assert_eq!(fs::read(&pending).unwrap(), original);
        assert!(!final_path.exists());
        r.close(); drop(r);
        // Existing startup recovery, rather than an unsafe write retry, promotes
        // the preserved pending bytes without claiming old accepted counts.
        let reopened = Recorder::new(dir.path().to_str().unwrap().into(), 4, 128, 65536).unwrap();
        assert_eq!(fs::read(final_path).unwrap(), original);
        let status: serde_json::Value = serde_json::from_str(&reopened.status()).unwrap();
        assert_eq!(status["accepted"], 0);
        assert_eq!(status["durable"], 0);
        reopened.close();
    }
    #[test]
    fn window_capacity_flush_retries_only_after_verified_sealed_retirement() {
        let dir = testdir();
        let r = Recorder::new_windowed(dir.path().to_str().unwrap().into(), 4,
            768, 9000, Duration::from_secs(300)).unwrap();
        let line = |n| format!("{{\"n\":{n},\"body\":\"{}\"}}", "x".repeat(680));
        assert!(r.append(line(1)));
        assert_eq!(serde_json::from_str::<serde_json::Value>(&r.flush()).unwrap()["durable"], 1);
        assert!(r.append(line(2)));
        let failed: serde_json::Value = serde_json::from_str(&r.flush()).unwrap();
        assert_eq!(failed["accepted"], 2);
        assert_eq!(failed["durable"], 1);
        assert_eq!(failed["error"], DISK_BUDGET_ERROR);
        let name = format!("{}-00000000000000000000.log", r.shared.run_id);
        let source = dir.path().join(format!("{name}.source.json"));
        let sealed: serde_json::Value = serde_json::from_slice(&fs::read(&source).unwrap()).unwrap();
        assert_eq!(sealed["sealed"], true);
        assert_eq!(fs::read_to_string(dir.path().join(&name)).unwrap(), format!("{}\n", line(1)));
        fs::remove_file(dir.path().join(&name)).unwrap();
        fs::remove_file(dir.path().join(&name).with_extension("native-time.json")).unwrap();
        fs::remove_file(source).unwrap();
        let recovered: serde_json::Value = serde_json::from_str(&r.flush()).unwrap();
        assert_eq!(recovered["accepted"], 2);
        assert_eq!(recovered["durable"], 2);
        assert!(recovered["error"].is_null());
        r.close();
        let name = format!("{}-00000000000000000001.log", r.shared.run_id);
        assert_eq!(fs::read_to_string(dir.path().join(&name)).unwrap(), format!("{}\n", line(2)));
        let sealed: serde_json::Value = serde_json::from_slice(&fs::read(dir.path().join(format!("{name}.source.json"))).unwrap()).unwrap();
        assert_eq!(sealed["sealed"], true);
    }
    #[test]
    fn recovery_preserves_sealed_and_unknown_unanchored_pending() {
        let dir = testdir();
        std::fs::write(dir.path().join("old-000.log"), "{}\n").unwrap();
        std::fs::write(dir.path().join("old-001.pending"), "{partial").unwrap();
        let r = Recorder::new(dir.path().to_str().unwrap().into(), 4, 128, 1024).unwrap();
        assert_eq!(
            std::fs::read_to_string(dir.path().join("old-000.log")).unwrap(),
            "{}\n"
        );
        assert_eq!(std::fs::read(dir.path().join("old-001.pending")).unwrap(), b"{partial");
        assert!(Recorder::new(dir.path().to_str().unwrap().into(), 4, 128, 1024).is_err());
        r.barrier(true);
    }
}

use std::{
    collections::VecDeque,
    fs::{self, File, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    path::PathBuf,
    sync::{Arc, Condvar, Mutex, mpsc},
    thread,
    time::{Duration, Instant},
};

#[derive(Default, Clone)]
struct State {
    accepted: u64,
    durable: u64,
    outstanding: usize,
    error: Option<String>,
    closed: bool,
    segments: Vec<String>,
}
const SCHEMA_NATIVE_LOG: &str = "native-log-file.v1";
const SCHEMAS: [&str; 2] = [SCHEMA_NATIVE_LOG, "backtest-summary.v1"];
struct Shared {
    state: Mutex<State>,
    completion: Condvar,
    run_id: String,
    // The anchor's ``source_schema`` of every file this recorder writes ("native-log-file.v1" unless a producer with its
    // own file kind, e.g. the backtest summary, asks for it).
    source_schema: &'static str,
}
enum Command {
    Record(String, u64, bool),
    Native(Box<dyn FnOnce() -> String + Send>, u64),
    InvalidNative,
    Barrier(mpsc::Sender<()>),
    Close(mpsc::Sender<()>),
}
struct Gate {
    tx: mpsc::Sender<Command>,
    closed: bool,
}
pub struct Recorder {
    shared: Arc<Shared>,
    gate: Mutex<Gate>,
    capacity: usize,
    segment_bytes: usize,
    native_text: bool,
}

impl Recorder {
    pub fn new(
        state_dir: String,
        capacity: usize,
        segment_bytes: usize,
        max_disk_bytes: u64,
    ) -> Result<Self, RecorderError> {
        Self::open(state_dir, capacity, segment_bytes, max_disk_bytes, false, None, SCHEMA_NATIVE_LOG)
    }
    pub fn new_native(state_dir: String, capacity: usize, segment_bytes: usize, max_disk_bytes: u64) -> Result<Self, RecorderError> {
        Self::open(state_dir, capacity, segment_bytes, max_disk_bytes, true, None, SCHEMA_NATIVE_LOG)
    }
    pub fn new_windowed(state_dir: String, capacity: usize, segment_bytes: usize, max_disk_bytes: u64, window: Duration) -> Result<Self, RecorderError> {
        Self::new_windowed_with_schema(state_dir, capacity, segment_bytes, max_disk_bytes, window, SCHEMA_NATIVE_LOG)
    }
    /// Windowed recorder whose files carry the given anchor ``source_schema`` (``native-log-file.v1`` or the backtest
    /// summary's ``backtest-summary.v1``); anything else is refused.
    pub fn new_windowed_with_schema(state_dir: String, capacity: usize, segment_bytes: usize, max_disk_bytes: u64, window: Duration, source_schema: &str) -> Result<Self, RecorderError> {
        if window.is_zero() { return Err(invalid("positive archive window required")); }
        let source_schema = SCHEMAS.iter().copied().find(|known| *known == source_schema).ok_or_else(|| invalid("unknown source schema"))?;
        Self::open(state_dir, capacity, segment_bytes, max_disk_bytes, false, Some(window), source_schema)
    }
    fn open(state_dir: String, capacity: usize, segment_bytes: usize, max_disk_bytes: u64, native_text: bool, window: Option<Duration>, source_schema: &'static str) -> Result<Self, RecorderError> {
        if capacity == 0 || segment_bytes < 3 || max_disk_bytes == 0 {
            return Err(invalid(
                "positive capacity/disk and segment_bytes >= 3 required",
            ));
        }
        let segment_bytes = if window.is_some() { segment_bytes.min(4 * 1024 * 1024) } else { segment_bytes };
        let path = PathBuf::from(state_dir);
        if native_text && (!path.is_absolute() || fs::canonicalize(&path).map_err(RecorderError::Io)? != path) {
            return Err(invalid("explicit existing canonical native source directory required"));
        }
        fs::create_dir_all(&path).map_err(RecorderError::Io)?;
        #[cfg(windows)] let path = fs::canonicalize(&path).map_err(RecorderError::Io)?;
        let lock = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(path.join("recorder.lock"))
            .map_err(RecorderError::Io)?;
        lock.try_lock()
            .map_err(|e| runtime_error(format!("state directory already locked: {e}")))?;
        #[cfg(unix)] if native_text {
            use std::os::unix::fs::PermissionsExt;
            let info = fs::symlink_metadata(&path).map_err(RecorderError::Io)?;
            if !info.is_dir() || info.permissions().mode() & 0o077 != 0 {
                return Err(invalid("private existing native source directory required"));
            }
        }
        let pin = path.join("recorder-format.json");
        let expected = if native_text { "native_text.v1" } else { "json_object.v1" };
        if native_text && !pin.exists() {
            for entry in fs::read_dir(&path).map_err(RecorderError::Io)? {
                let entry=entry.map_err(RecorderError::Io)?;
                if entry.path().file_stem().and_then(|s|s.to_str()).is_some_and(legal_segment_stem) {
                    return Err(invalid("existing recorder files without a format pin need explicit migration"));
                }
            }
        }
        match platform::create_new(&pin) {
            Ok(mut file) => {
                #[cfg(unix)] {use std::os::unix::fs::PermissionsExt;file.set_permissions(fs::Permissions::from_mode(0o600)).map_err(RecorderError::Io)?;}
                file.write_all(expected.as_bytes()).map_err(RecorderError::Io)?;
                file.sync_all().map_err(RecorderError::Io)?;
                #[cfg(unix)] platform::sync_directory(&path).map_err(RecorderError::Io)?;
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                let info=fs::symlink_metadata(&pin).map_err(RecorderError::Io)?;
                if !info.is_file() || info.len()>64 || fs::read(&pin).map_err(RecorderError::Io)? != expected.as_bytes() {
                    return Err(invalid("recorder format differs; explicit source migration required"));
                }
            }
            Err(error) => return Err(RecorderError::Io(error)),
        }
        if window.is_some() { recover_windowed(&path, source_schema).map_err(RecorderError::Io)?; }
        let mut segments = Vec::new();
        for entry in fs::read_dir(&path).map_err(RecorderError::Io)? {
            let entry = entry.map_err(RecorderError::Io)?;
            if entry.path().extension().is_some_and(|e| e == "pending") {
                let anchor=entry.path().with_extension("native-time.json");
                let stem=entry.path().file_stem().unwrap().to_string_lossy().into_owned();
                let legal=stem.len()==53 && stem.as_bytes()[32]==b'-' && stem.as_bytes()[..32].iter().copied().all(|c|c.is_ascii_hexdigit() && !c.is_ascii_uppercase()) && stem.as_bytes()[33..].iter().copied().all(|c|c.is_ascii_digit());
                if legal && anchor.is_file() {
                    let info=fs::symlink_metadata(&anchor).map_err(RecorderError::Io)?;
                    if !info.is_file() || info.len()>1024 {return Err(invalid("bounded regular native anchor required"));}
                    let mut raw=Vec::new();File::open(&anchor).map_err(RecorderError::Io)?.take(1025).read_to_end(&mut raw).map_err(RecorderError::Io)?;
                    if raw.len()>1024 {return Err(invalid("bounded native anchor required"));}
                    let value:serde_json::Value=serde_json::from_slice(&raw).map_err(|_|invalid("invalid native anchor"))?;
                    if value.as_object().is_none_or(|o|o.len()!=4 || ["schema_version","start_ts_ns","end_ts_ns","source_schema"].iter().any(|k|!o.contains_key(*k))) || value["source_schema"]!="native-log-file.v1" || value["schema_version"]!=1 || value["start_ts_ns"].as_u64().is_none_or(|n|n==0 || n>i64::MAX as u64) || !value["end_ts_ns"].is_null() {return Err(invalid("invalid native anchor"));}
                    platform::open_for_sync(&entry.path()).and_then(|f|f.sync_all()).map_err(RecorderError::Io)?;
                    let sealed=entry.path().with_extension("log");
                    if sealed.exists(){return Err(invalid("native recovery target exists"));}
                    platform::move_file(&entry.path(),&sealed,false).map_err(RecorderError::Io)?;#[cfg(unix)] platform::sync_directory(&path).map_err(RecorderError::Io)?;
                    if native_text {publish_native(&path,sealed.file_name().unwrap().to_str().unwrap(),&stem[..32],value["start_ts_ns"].as_u64().unwrap()).map_err(RecorderError::Io)?;}
                    segments.push(sealed.file_name().unwrap().to_string_lossy().into_owned());
                } // Unknown historical pending bytes are retained, never date-guessed or deleted.
            }
            if entry.path().extension().is_some_and(|e| e == "log") {
                if native_text {
                    let filename=entry.file_name().to_string_lossy().into_owned();
                    let stem=entry.path().file_stem().unwrap().to_string_lossy().into_owned();
                    if legal_segment_stem(&stem) {
                        let clock=native_publication_clock(&path,&filename).map_err(RecorderError::Io)?;
                        publish_native(&path,&filename,&stem[..32],clock).map_err(RecorderError::Io)?;
                    }
                }
                segments.push(entry.file_name().to_string_lossy().into_owned());
            }
        }
        #[cfg(unix)] platform::sync_directory(&path).map_err(RecorderError::Io)?;
        segments.sort();
        let shared = Arc::new(Shared {
            completion: Condvar::new(),
            state: Mutex::new(State {
                segments,
                ..State::default()
            }),
            run_id: run_id(),
            source_schema,
        });
        let (tx, rx) = mpsc::channel();
        let worker_shared = shared.clone();
        thread::Builder::new()
            .name("monitor-recorder".into())
            .spawn(move || {
                if let Some(window) = window { window_worker(path, rx, worker_shared, segment_bytes, max_disk_bytes, lock, window); }
                else { worker(path, rx, worker_shared, segment_bytes, max_disk_bytes, lock); }
            })
            .map_err(RecorderError::Io)?;
        Ok(Self {
            shared,
            gate: Mutex::new(Gate { tx, closed: false }),
            capacity,
            segment_bytes,
            native_text,
        })
    }
    pub fn append(&self, record_json: String) -> bool {
        let gate = self.gate.lock().unwrap();
        let mut s = self.shared.state.lock().unwrap();
        if gate.closed || s.error.is_some() {
            return false;
        }
        if self.native_text { s.error=Some("native recorder requires native payload".into()); return false; }
        let valid = !record_json.contains('\n')
            && !record_json.contains('\r')
            && serde_json::from_str::<serde_json::Value>(&record_json).is_ok_and(|v| v.is_object());
        if !valid || record_json.len() + 1 > self.segment_bytes {
            s.error = Some("invalid object JSON or record exceeds segment_bytes".into());
            return false;
        }
        if s.outstanding >= self.capacity {
            s.error = Some("recorder queue capacity exhausted".into());
            return false;
        }
        s.outstanding += 1;
        s.accepted += 1;
        if gate.tx.send(Command::Record(record_json, native_clock_ns(), false)).is_err() {
            s.error = Some("recorder worker disconnected".into());
            return false;
        }
        true
    }
    /// Enqueue an owned native formatter. It runs on this recorder's sole worker.
    /// `native_time` is captured by the producer before enqueue, never inferred.
    pub fn append_native(&self, render: impl FnOnce() -> String + Send + 'static, native_time: u64) -> bool {
        let gate=self.gate.lock().unwrap();let mut s=self.shared.state.lock().unwrap();
        if gate.closed || s.error.is_some() {return false;}
        if !self.native_text || native_time==0 || native_time>i64::MAX as u64 {
            s.error=Some("explicit native recorder and valid producer clock required".into());return false;
        }
        if s.outstanding>=self.capacity {s.error=Some("recorder queue capacity exhausted".into());return false;}
        s.outstanding+=1;s.accepted+=1;
        if gate.tx.send(Command::Native(Box::new(render),native_time)).is_err() {
            s.error=Some("recorder worker disconnected".into());return false;
        }
        true
    }
    pub fn check(&self) -> Result<(), RecorderError> {
        let state=self.shared.state.lock().unwrap();
        if let Some(error)=&state.error {return Err(runtime_error(error.clone()));}
        if state.closed {return Err(runtime_error("recorder closed"));}
        Ok(())
    }
    pub fn is_native_text(&self) -> bool { self.native_text }
    pub fn status(&self) -> String {
        self.snapshot()
    }
    pub fn flush(&self) -> String { self.barrier(false) }
    pub fn close(&self) -> String { self.barrier(true) }
}
impl Recorder {
    fn snapshot(&self) -> String {
        let s = self.shared.state.lock().unwrap().clone();
        serde_json::json!({"accepted":s.accepted,"durable":s.durable,"error":s.error,"run_id":self.shared.run_id,"segments":s.segments,"closed":s.closed}).to_string()
    }
    fn barrier(&self, close: bool) -> String {
        let (tx, rx) = mpsc::channel();
        {
            let mut gate = self.gate.lock().unwrap();
            // A second close still waits behind the first close via a completion flag.
            if gate.closed {
                drop(gate);
                let mut state = self.shared.state.lock().unwrap();
                while !state.closed {
                    state = self.shared.completion.wait(state).unwrap();
                }
                drop(state);
                return self.snapshot();
            }
            if close {
                gate.closed = true;
            }
            let cmd = if close {
                Command::Close(tx)
            } else {
                Command::Barrier(tx)
            };
            if gate.tx.send(cmd).is_err() {
                let mut s = self.shared.state.lock().unwrap();
                s.error.get_or_insert("recorder worker disconnected".into());
                s.closed = true;
                self.shared.completion.notify_all();
                return drop_and_snapshot(s, self);
            }
        }
        if rx.recv().is_err() {
            let mut s = self.shared.state.lock().unwrap();
            s.error.get_or_insert("recorder worker disconnected".into());
            s.closed = true;
            self.shared.completion.notify_all();
        }
        self.snapshot()
    }
}
fn drop_and_snapshot(s: std::sync::MutexGuard<'_, State>, r: &Recorder) -> String {
    drop(s);
    r.snapshot()
}
impl Drop for Recorder {
    fn drop(&mut self) {
        self.barrier(true);
    }
}
fn legal_segment_stem(stem: &str) -> bool {
    let bytes=stem.as_bytes();bytes.len()==53 && bytes[32]==b'-'
        && bytes[..32].iter().copied().all(|c|c.is_ascii_hexdigit()&&!c.is_ascii_uppercase())
        && bytes[33..].iter().copied().all(|c|c.is_ascii_digit())
}
fn read_native_anchor(path: &PathBuf) -> std::io::Result<u64> {
    let info=fs::symlink_metadata(path)?;
    if !info.is_file() || info.len()>1024 {return Err(std::io::Error::other("bounded regular native anchor required"));}
    let mut raw=Vec::new();File::open(path)?.take(1025).read_to_end(&mut raw)?;
    let value:serde_json::Value=serde_json::from_slice(&raw).map_err(std::io::Error::other)?;
    if raw.len()>1024 || value.as_object().is_none_or(|o|o.len()!=4)
        || value["schema_version"]!=1 || value["source_schema"]!="native-log-file.v1" || !value["end_ts_ns"].is_null()
        || value["start_ts_ns"].as_u64().is_none_or(|n|n==0 || n>i64::MAX as u64) {
        return Err(std::io::Error::other("invalid native anchor"));
    }
    Ok(value["start_ts_ns"].as_u64().unwrap())
}
fn regular_private(path: &std::path::Path) -> std::io::Result<bool> {
    let info=fs::symlink_metadata(path)?;
    if !info.is_file() || info.file_type().is_symlink() { return Ok(false); }
    #[cfg(unix)] { use std::os::unix::fs::PermissionsExt; if info.permissions().mode() & 0o777 != 0o600 { return Ok(false); } }
    Ok(true)
}

fn entry_size_if_present(entry: &fs::DirEntry) -> std::io::Result<u64> {
    let size = || -> std::io::Result<u64> {
        // Windows DirEntry metadata is enumeration-time WIN32_FIND_DATA. A
        // receipt-gated sender may already have retired that exact path.
        let current=fs::symlink_metadata(entry.path())?;
        if current.is_file() { Ok(current.len()) } else { Ok(0) }
    };
    match size() {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(0),
        result => result,
    }
}
fn disk_usage(path: &PathBuf) -> std::io::Result<u64> {
    let mut total = 0u64;
    for entry in fs::read_dir(path)? {
        let e = entry?;
        total = total
            .checked_add(entry_size_if_present(&e)?)
            .ok_or_else(|| std::io::Error::other("disk size overflow"))?;
    }
    Ok(total)
}
fn persist(
    path: &PathBuf,
    shared: &Shared,
    sequence: u64,
    records: &[String],
    max_disk: u64,
    native_start: u64,
    native_text: bool,
) -> std::io::Result<String> {
    let size: u64 = records.iter().map(|r| r.len() as u64 + 1).sum();
    let stem = format!("{}-{sequence:020}", shared.run_id);
    if native_start == 0 || native_start > i64::MAX as u64 {return Err(std::io::Error::other("invalid native producer clock"));}
    // Native enqueue-time is persisted before creating or writing raw bytes.
    let anchor = serde_json::json!({"schema_version":1,"start_ts_ns":native_start,"end_ts_ns":null,"source_schema":"native-log-file.v1"}).to_string();
    if disk_usage(path)?.saturating_add(size).saturating_add(anchor.len() as u64).saturating_add(if native_text {4096} else {0})>max_disk {return Err(disk_budget_exceeded());}
    let mut metadata=platform::create_new(&path.join(format!("{stem}.native-time.json")))?;
    #[cfg(unix)] {use std::os::unix::fs::PermissionsExt;metadata.set_permissions(fs::Permissions::from_mode(0o600))?;}
    metadata.write_all(anchor.as_bytes())?;metadata.sync_all()?;#[cfg(unix)] platform::sync_directory(path)?;
    let pending = path.join(format!("{stem}.pending"));
    let name = format!("{stem}.log");
    let mut file = platform::create_new(&pending)?;
    #[cfg(unix)] if native_text {use std::os::unix::fs::PermissionsExt;file.set_permissions(fs::Permissions::from_mode(0o600))?;}
    for r in records {
        file.write_all(r.as_bytes())?;
        file.write_all(b"\n")?;
    }
    file.sync_all()?;
    platform::move_file(&pending, &path.join(&name), false)?;
    #[cfg(unix)] platform::sync_directory(path)?;
    if native_text { publish_native(path, &name, &shared.run_id, native_start)?; }
    Ok(name)
}

fn native_publication_clock(path: &PathBuf, name: &str) -> std::io::Result<u64> {
    let sidecar=path.join(format!("{name}.source.json"));
    match fs::symlink_metadata(&sidecar) {
        Ok(info)=>{
            if !regular_private(&sidecar)? || info.len()>4096 {return Err(std::io::Error::other("private bounded native publication required"));}
            let mut raw=Vec::new();File::open(sidecar)?.take(4097).read_to_end(&mut raw)?;
            let value:serde_json::Value=serde_json::from_slice(&raw).map_err(|_|std::io::Error::other("invalid native publication"))?;
            value["native_time_anchor"]["start_ts_ns"].as_u64().filter(|n|*n>0 && *n<=i64::MAX as u64).ok_or_else(||std::io::Error::other("invalid native publication clock"))
        }
        Err(error) if error.kind()==std::io::ErrorKind::NotFound=>read_native_anchor(&path.join(name).with_extension("native-time.json")),
        Err(error)=>Err(error),
    }
}

#[derive(Clone)]
struct Sha256 {
    state: [u32; 8],
    buffer: [u8; 64],
    buffer_len: usize,
    total_len: u64,
}

impl Sha256 {
    fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            buffer: [0u8; 64],
            buffer_len: 0,
            total_len: 0,
        }
    }

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        const K: [u32; 64] = [
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
            0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
            0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
            0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
        ];
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([block[4*i], block[4*i+1], block[4*i+2], block[4*i+3]]);
        }
        for i in 16..64 {
            let s0 = w[i-15].rotate_right(7) ^ w[i-15].rotate_right(18) ^ (w[i-15] >> 3);
            let s1 = w[i-2].rotate_right(17) ^ w[i-2].rotate_right(19) ^ (w[i-2] >> 10);
            w[i] = w[i-16].wrapping_add(s0).wrapping_add(w[i-7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            h = g; g = f; f = e; e = d.wrapping_add(temp1);
            d = c; c = b; b = a; a = temp1.wrapping_add(temp2);
        }
        for (s, v) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *s = s.wrapping_add(v);
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.saturating_add(data.len() as u64);
        if self.buffer_len > 0 {
            let take = (64 - self.buffer_len).min(data.len());
            self.buffer[self.buffer_len..self.buffer_len + take].copy_from_slice(&data[..take]);
            self.buffer_len += take;
            data = &data[take..];
            if self.buffer_len == 64 {
                let block = self.buffer;
                Self::compress(&mut self.state, &block);
                self.buffer_len = 0;
            }
        }
        while data.len() >= 64 {
            let block: &[u8; 64] = data[..64].try_into().unwrap();
            Self::compress(&mut self.state, block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buffer[..data.len()].copy_from_slice(data);
            self.buffer_len = data.len();
        }
    }

    fn finalize_hex(mut self) -> String {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buffer[self.buffer_len] = 0x80;
        self.buffer_len += 1;
        if self.buffer_len > 56 {
            self.buffer[self.buffer_len..64].fill(0);
            let block = self.buffer;
            Self::compress(&mut self.state, &block);
            self.buffer_len = 0;
        }
        self.buffer[self.buffer_len..56].fill(0);
        self.buffer[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buffer;
        Self::compress(&mut self.state, &block);
        self.state.iter().map(|w| format!("{w:08x}")).collect()
    }
}

fn sha256_prefix(file: &mut File, len: u64) -> std::io::Result<String> {
    file.seek(SeekFrom::Start(0))?;
    let mut hasher = Sha256::new();
    let mut remaining = len;
    let mut buf = [0u8; 16384];
    while remaining > 0 {
        let want = remaining.min(buf.len() as u64) as usize;
        file.read_exact(&mut buf[..want])?;
        hasher.update(&buf[..want]);
        remaining -= want as u64;
    }
    Ok(hasher.finalize_hex())
}

fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn publish_native(path: &PathBuf, name: &str, generation: &str, native_start: u64) -> std::io::Result<()> {
    {
        let info=fs::symlink_metadata(path.join(name))?;
        if !regular_private(&path.join(name))? {return Err(std::io::Error::other("private native file required"));}
        let mut file=platform::open_for_sync(&path.join(name))?;
        let (_,inode,links)=platform::identity(&file)?;
        if links!=1 {return Err(std::io::Error::other("native source must have one hard link"));}
        let published_sha256=sha256_prefix(&mut file, info.len())?;
        let expected=serde_json::json!({"schema_version":2,"path":name,"owner_generation":generation,
            "inode":inode,"published_length":info.len(),"published_sha256":published_sha256,
            "publication_sequence":1,"sealed":true,"native_time_anchor":{
                "schema_version":1,"start_ts_ns":native_start,"end_ts_ns":null,"source_schema":"native-log-file.v1"}});
        let sidecar=path.join(format!("{name}.source.json"));
        match fs::symlink_metadata(&sidecar) {
            Ok(meta)=>{
                if !regular_private(&sidecar)? || meta.len()>4096 {return Err(std::io::Error::other("private bounded native publication required"));}
                let mut raw=Vec::new();File::open(&sidecar)?.take(4097).read_to_end(&mut raw)?;
                let actual:serde_json::Value=serde_json::from_slice(&raw).map_err(|_|std::io::Error::other("invalid native publication"))?;
                if actual!=expected {return Err(std::io::Error::other("native publication contract changed"));}
            }
            Err(error) if error.kind()==std::io::ErrorKind::NotFound=>{
                let temporary=path.join(format!("{name}.source.pending"));
                let mut file=platform::create_new(&temporary)?;
                file.write_all(expected.to_string().as_bytes())?;file.sync_all()?;
                // Atomic no-overwrite publication; a crash exposes either no sidecar
                // or the complete fsynced inode, never a partial public document.
                #[cfg(unix)] fs::hard_link(&temporary,&sidecar)?;
                #[cfg(windows)] platform::move_file(&temporary,&sidecar,false)?;#[cfg(unix)] platform::sync_directory(path)?;
                #[cfg(unix)] fs::remove_file(temporary)?;#[cfg(unix)] platform::sync_directory(path)?;
            }
            Err(error)=>return Err(error),
        }
        let anchor=path.join(name).with_extension("native-time.json");
        match fs::symlink_metadata(&anchor) {
            Ok(_)=>{if read_native_anchor(&anchor)?!=native_start {return Err(std::io::Error::other("native anchor changed during publication"));}fs::remove_file(anchor)?;#[cfg(unix)] platform::sync_directory(path)?;}
            Err(error) if error.kind()==std::io::ErrorKind::NotFound=>{},
            Err(error)=>return Err(error),
        }
        Ok(())
    }
}

fn materialize(command: Command, segment_bytes: usize) -> Command {
    match command {
        Command::Native(render, clock) => {
            let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(render));
            match result {
                Ok(mut line) if line.ends_with('\n') && line.len()<=segment_bytes && line.len()<=96*1024 => {
                    line.pop();
                    if line.is_empty() || line.contains(['\n','\r']) {Command::InvalidNative}
                    else {Command::Record(line, clock, true)}
                }
                _ => Command::InvalidNative,
            }
        }
        other => other,
    }
}
// Only this typed pre-write quota rejection is retryable. In particular an
// ENOSPC/IO error after creating an anchor or writing bytes is never retried.
const DISK_BUDGET_ERROR: &str = "storage: recorder disk limit exceeded";
#[derive(Debug)]
struct DiskBudgetExceeded;
impl std::fmt::Display for DiskBudgetExceeded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("recorder disk limit exceeded")
    }
}
impl std::error::Error for DiskBudgetExceeded {}
fn disk_budget_exceeded() -> std::io::Error { std::io::Error::other(DiskBudgetExceeded) }
struct RetainedBatch {
    records: Vec<String>,
    native_start: u64,
    native_text: bool,
    sequence: u64,
    started: Instant,
}
fn storage_error(shared: &Shared, error: &std::io::Error) {
    let mut state = shared.state.lock().unwrap();
    if !state.error.as_ref().is_some_and(|e| e.starts_with("storage:") && e != DISK_BUDGET_ERROR) {
        state.error = Some(format!("storage: {error}"));
    }
}
fn drain_retained(
    batches: &mut VecDeque<RetainedBatch>,
    shared: &Shared,
    mut write: impl FnMut(&RetainedBatch) -> std::io::Result<Option<String>>,
) {
    if shared.state.lock().unwrap().error.as_ref()
        .is_some_and(|e| e.starts_with("storage:") && e != DISK_BUDGET_ERROR) { return; }
    while let Some(batch) = batches.front() {
        match write(batch) {
            Ok(name) => {
                let count = batch.records.len();
                batches.pop_front();
                let mut state = shared.state.lock().unwrap();
                state.outstanding -= count;
                state.durable += count as u64;
                if let Some(name) = name { state.segments.push(name); }
            }
            Err(error) => {
                // Retain the encoded bytes, sequence and producer clock. Keep
                // their capacity reservations until actual persistence succeeds.
                let retryable = error.get_ref().is_some_and(|e| e.is::<DiskBudgetExceeded>());
                storage_error(shared, &error);
                if !retryable {
                    // Even an identical error message from another IO site must
                    // not accidentally authorize replay of a possibly partial write.
                    let mut state = shared.state.lock().unwrap();
                    if state.error.as_deref() == Some(DISK_BUDGET_ERROR) {
                        state.error = Some("storage: non-retryable persistence failure".into());
                    }
                }
                return;
            }
        }
    }
    let mut state = shared.state.lock().unwrap();
    if state.error.as_deref() == Some(DISK_BUDGET_ERROR) { state.error = None; }
}
fn worker(
    path: PathBuf,
    rx: mpsc::Receiver<Command>,
    shared: Arc<Shared>,
    segment_bytes: usize,
    max_disk: u64,
    lock: File,
) {
    let mut lock = Some(lock);
    let mut sequence = 0;
    let mut pending = None;
    let mut retained = VecDeque::new();
    loop {
        let command = pending.take().map(Ok).unwrap_or_else(|| rx.recv()).map(|c|materialize(c,segment_bytes));
        match command {
            Ok(Command::Record(first, native_start, native_text)) => {
                let mut size = first.len() + 1;
                let mut records = vec![first];
                // Records frequently arrive just after the previous record
                // was written. Bound the batching window from the first
                // record so those bursts share one durable source file. A
                // barrier or close remains an immediate batch boundary.
                let batch_deadline = Instant::now() + Duration::from_secs(1);
                loop {
                    let next = match rx.recv_timeout(batch_deadline.saturating_duration_since(Instant::now())) {
                        Ok(next) => next,
                        Err(_) => break,
                    };
                    match materialize(next,segment_bytes) {
                        Command::Record(r, _, native) if native==native_text && size + r.len() < segment_bytes => {
                            size += r.len() + 1;
                            records.push(r);
                        }
                        other => {
                            pending = Some(other);
                            break;
                        }
                    }
                }
                retained.push_back(RetainedBatch { records, native_start, native_text,
                    sequence, started: Instant::now() });
                sequence += 1;
                // Once quota-blocked, later accepted commands stay behind that
                // batch. Only an explicit flush/close retries after sender GC.
                if shared.state.lock().unwrap().error.as_deref() != Some(DISK_BUDGET_ERROR) {
                    drain_retained(&mut retained, &shared, |batch| persist(&path, &shared,
                        batch.sequence, &batch.records, max_disk, batch.native_start,
                        batch.native_text).map(Some));
                }
            }
            Ok(Command::InvalidNative) => {
                let mut state=shared.state.lock().unwrap();state.outstanding-=1;
                state.error=Some("storage: native formatter failed, panicked or exceeded the exact line bound".into());
            }
            Ok(Command::Native(_, _)) => unreachable!("native payload is materialized once by this worker"),
            Ok(Command::Barrier(done)) => {
                drain_retained(&mut retained, &shared, |batch| persist(&path, &shared,
                    batch.sequence, &batch.records, max_disk, batch.native_start,
                    batch.native_text).map(Some));
                let _ = done.send(());
            }
            Ok(Command::Close(done)) => {
                drain_retained(&mut retained, &shared, |batch| persist(&path, &shared,
                    batch.sequence, &batch.records, max_disk, batch.native_start,
                    batch.native_text).map(Some));
                drop(lock.take());
                shared.state.lock().unwrap().closed = true;
                shared.completion.notify_all();
                let _ = done.send(());
                break;
            }
            Err(_) => {
                shared.state.lock().unwrap().closed = true;
                shared.completion.notify_all();
                break;
            }
        }
    }
}
fn run_id() -> String {
    let mut bytes = [0u8; 16];
    platform::random(&mut bytes).expect("OS entropy unavailable");
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn native_clock_ns()->u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).ok().and_then(|d|u64::try_from(d.as_nanos()).ok()).filter(|n|*n<=i64::MAX as u64).unwrap_or(0)
}

fn window_publication(path: &PathBuf, name: &str, file: &File, generation: &str, anchor: u64, seq: u64, sealed: bool, published_sha256: &str, schema: &str) -> std::io::Result<()> {
    let info=file.metadata()?;
    let (_,inode,_)=platform::identity(file)?;
    let value=serde_json::json!({"schema_version":2,"path":name,"owner_generation":generation,"inode":inode,"published_length":info.len(),"published_sha256":published_sha256,"publication_sequence":seq,"sealed":sealed,"native_time_anchor":{"schema_version":1,"start_ts_ns":anchor,"end_ts_ns":null,"source_schema":schema}});
    let tmp=path.join(format!(".{name}.{}.source.tmp",run_id()));
    let mut output=platform::create_new(&tmp)?;
    output.write_all(value.to_string().as_bytes())?;output.sync_all()?;
    platform::move_file(&tmp,&path.join(format!("{name}.source.json")),true)?;
    #[cfg(unix)] platform::sync_directory(path)?;
    Ok(())
}

// Recovery runs under the recorder lock, before a new generation can write.
fn recover_windowed(path: &PathBuf, schema: &str) -> std::io::Result<()> {
    for entry in fs::read_dir(path)? {
        let entry=entry?;let side=entry.path();let filename=entry.file_name().to_string_lossy().into_owned();
        let Some(name)=filename.strip_suffix(".source.json") else {continue};
        let Some(stem)=name.strip_suffix(".log") else {continue};
        if !legal_segment_stem(stem) {continue}
        let meta=fs::symlink_metadata(&side)?;
        if !regular_private(&side)? || meta.len()>4096 {return Err(std::io::Error::other("invalid window publication file"));}
        let doc:serde_json::Value=serde_json::from_slice(&fs::read(&side)?).map_err(std::io::Error::other)?;
        let schema_version=doc["schema_version"].as_u64().ok_or_else(||std::io::Error::other("invalid window identity"))?;
        let sealed=doc["sealed"].as_bool().ok_or_else(||std::io::Error::other("invalid window seal"))?;
        let anchor=doc["native_time_anchor"]["start_ts_ns"].as_u64().filter(|n|*n>0 && *n<=i64::MAX as u64).ok_or_else(||std::io::Error::other("invalid window anchor"))?;
        let expected_anchor=serde_json::json!({"schema_version":1,"start_ts_ns":anchor,"end_ts_ns":null,"source_schema":schema});
        let seq=doc["publication_sequence"].as_u64().filter(|n|*n>0).ok_or_else(||std::io::Error::other("invalid window sequence"))?;
        let length=doc["published_length"].as_u64().ok_or_else(||std::io::Error::other("invalid window length"))?;
        if doc.as_object().is_none_or(|o|o.len()!=9) || doc["path"]!=name || doc["owner_generation"]!=&stem[..32] || doc["native_time_anchor"]!=expected_anchor {return Err(std::io::Error::other("invalid window identity"));}
        let expected_sha=match schema_version {
            2 => Some(doc["published_sha256"].as_str().filter(|s|is_sha256_hex(s)).ok_or_else(||std::io::Error::other("invalid window identity"))?.to_string()),
            1 => { doc["device"].as_u64().ok_or_else(||std::io::Error::other("invalid window identity"))?; None }
            _ => return Err(std::io::Error::other("invalid window identity")),
        };
        let final_path=path.join(name);let pending=path.join(format!("{stem}.pending"));
        if sealed && !final_path.exists() && !pending.exists() {continue} // Source may already have been proof-retired by the sender.
        let actual=if final_path.exists() {if pending.exists(){return Err(std::io::Error::other("duplicate window source"));} final_path.clone()} else {pending.clone()};
        let info=fs::symlink_metadata(&actual)?;
        let mut file=platform::open_for_sync(&actual)?;
        let (_,inode,links)=platform::identity(&file)?;
        if !regular_private(&actual)? || links!=1 || doc["inode"].as_u64()!=Some(inode) || length>info.len() || (sealed && length!=info.len()) {return Err(std::io::Error::other("window source identity or length changed"));}
        if let Some(expected_sha)=expected_sha {
            if sha256_prefix(&mut file,length)?!=expected_sha {return Err(std::io::Error::other("window source identity or length changed"));}
        }
        file.sync_all()?;
        if !sealed || schema_version==1 {
            let full_sha=sha256_prefix(&mut file,info.len())?;
            let next_seq=if sealed {seq} else {seq.checked_add(1).ok_or_else(||std::io::Error::other("publication sequence overflow"))?};
            window_publication(path,name,&file,&stem[..32],anchor,next_seq,true,&full_sha,schema)?;
        }
        if actual==pending {platform::move_file(&pending,&final_path,false)?;#[cfg(unix)] platform::sync_directory(path)?;}
        match fs::remove_file(path.join(format!("{stem}.window"))) {Ok(())=>{#[cfg(unix)] platform::sync_directory(path)?;},Err(e) if e.kind()==std::io::ErrorKind::NotFound=>{},Err(e)=>return Err(e)}
    }
    // A crash before the first publication leaves the explicit window marker,
    // anchor and possibly a partial pending file. Publish before making it visible.
    for entry in fs::read_dir(path)? {
        let entry=entry?;let filename=entry.file_name().to_string_lossy().into_owned();
        let Some(stem)=filename.strip_suffix(".pending") else {continue};
        if !legal_segment_stem(stem) || !path.join(format!("{stem}.window")).exists() {continue}
        let name=format!("{stem}.log");
        if path.join(format!("{name}.source.json")).exists() {return Err(std::io::Error::other("unresolved window publication"));}
        if !regular_private(&entry.path())? || platform::identity(&platform::open_for_sync(&entry.path())?)?.2!=1 {return Err(std::io::Error::other("invalid pending window"));}
        let anchor=read_native_anchor(&path.join(format!("{stem}.native-time.json")))?;
        let mut file=platform::open_for_sync(&entry.path())?;file.sync_all()?;
        let file_len=file.metadata()?.len();
        let sha=sha256_prefix(&mut file,file_len)?;
        window_publication(path,&name,&file,&stem[..32],anchor,1,true,&sha,schema)?;
        platform::move_file(&entry.path(),&path.join(name),false)?;#[cfg(unix)] platform::sync_directory(path)?;
        fs::remove_file(path.join(format!("{stem}.window")))?;#[cfg(unix)] platform::sync_directory(path)?;
    }
    Ok(())
}


struct WindowFile { file: File, name: String, anchor: u64, seq: u64, started: Instant, hasher: Sha256 }
fn window_seal(path:&PathBuf, shared:&Shared, active:&mut Option<WindowFile>) -> std::io::Result<()> {
    if let Some(mut a)=active.take() {
        a.file.sync_all()?;a.seq=a.seq.checked_add(1).ok_or_else(||std::io::Error::other("publication sequence overflow"))?;
        let sha=a.hasher.finalize_hex();
        window_publication(path,&a.name,&a.file,&shared.run_id,a.anchor,a.seq,true,&sha,shared.source_schema)?;
        let stem=a.name.strip_suffix(".log").ok_or_else(||std::io::Error::other("invalid window name"))?;
        fs::remove_file(path.join(format!("{stem}.window")))?;#[cfg(unix)] platform::sync_directory(path)?;
    }
    Ok(())
}
fn persist_window_batch(path: &PathBuf, shared: &Shared, active: &mut Option<WindowFile>,
    sequence: &mut u64, segment_bytes: usize, max_disk: u64,
    batch: &RetainedBatch) -> std::io::Result<()> {
    let records = &batch.records;
    let clock = batch.native_start;
    let size: usize = records.iter().map(|r| r.len()+1).sum();
    let batch_start = batch.started;
    if clock==0 || clock>i64::MAX as u64 {return Err(std::io::Error::other("invalid producer clock"));}
    if active.as_ref().is_some_and(|a|a.anchor/86_400_000_000_000!=clock/86_400_000_000_000 || a.file.metadata().map_or(true,|m|m.len()+size as u64>segment_bytes as u64)) {window_seal(path,shared,active)?;}
    if disk_usage(path)?.saturating_add(size as u64).saturating_add(8192)>max_disk {return Err(disk_budget_exceeded());}
    if active.is_none() {
        let stem=format!("{}-{:020}",shared.run_id,*sequence);*sequence+=1;let name=format!("{stem}.log");
        let marker=platform::create_new(&path.join(format!("{stem}.window")))?;
        marker.sync_all()?;#[cfg(unix)] platform::sync_directory(path)?;
        let anchor_path=path.join(format!("{stem}.native-time.json"));
        let mut anchor_file=platform::create_new(&anchor_path)?;
        anchor_file.write_all(serde_json::json!({"schema_version":1,"start_ts_ns":clock,"end_ts_ns":null,"source_schema":shared.source_schema}).to_string().as_bytes())?;
        anchor_file.sync_all()?;#[cfg(unix)] platform::sync_directory(path)?;
        let temp=path.join(format!("{stem}.pending"));let mut file=platform::create_new(&temp)?;
        let mut hasher=Sha256::new();
        for r in records {file.write_all(r.as_bytes())?;file.write_all(b"\n")?;hasher.update(r.as_bytes());hasher.update(b"\n");}file.sync_all()?;
        let sha=hasher.clone().finalize_hex();
        window_publication(path,&name,&file,&shared.run_id,clock,1,false,&sha,shared.source_schema)?;
        platform::move_file(&temp,&path.join(&name),false)?;#[cfg(unix)] platform::sync_directory(path)?;
        shared.state.lock().unwrap().segments.push(name.clone());
        *active=Some(WindowFile{file,name,anchor:clock,seq:1,started:batch_start,hasher});
    } else {
        let a=active.as_mut().unwrap();for r in records {a.file.write_all(r.as_bytes())?;a.file.write_all(b"\n")?;a.hasher.update(r.as_bytes());a.hasher.update(b"\n");}a.file.sync_all()?;
        a.seq=a.seq.checked_add(1).ok_or_else(||std::io::Error::other("publication sequence overflow"))?;
        let sha=a.hasher.clone().finalize_hex();
        window_publication(path,&a.name,&a.file,&shared.run_id,a.anchor,a.seq,false,&sha,shared.source_schema)?;
    }
    if active.as_ref().is_some_and(|a|a.seq>=192 || a.file.metadata().map_or(true,|m|m.len()>=segment_bytes as u64)) {window_seal(path,shared,active)?;}Ok(())
}
fn window_worker(path:PathBuf,rx:mpsc::Receiver<Command>,shared:Arc<Shared>,segment_bytes:usize,max_disk:u64,lock:File,window:Duration) {
    let mut active:Option<WindowFile>=None;let mut sequence=0u64;let mut clean=Instant::now();let mut pending=None;let mut held_lock=Some(lock);
    let mut retained = VecDeque::new();
    loop {
        let timeout=active.as_ref().map(|a|window.saturating_sub(a.started.elapsed()).min(Duration::from_secs(1))).unwrap_or(Duration::from_secs(1));
        let cmd=match pending.take() {Some(c)=>Ok(c),None=>rx.recv_timeout(timeout)};
        if clean.elapsed()>=Duration::from_secs(60) {shared.state.lock().unwrap().segments.retain(|n|path.join(n).is_file());clean=Instant::now();}
        if active.as_ref().is_some_and(|a|a.started.elapsed()>=window || native_clock_ns()/86_400_000_000_000>a.anchor/86_400_000_000_000) {
            if let Err(e)=window_seal(&path,&shared,&mut active) {storage_error(&shared, &e);}
        }
        match cmd {
            Ok(Command::Record(first,clock,false)) => {
                let mut records=vec![first];let mut size=records[0].len()+1;
                let batch_start=Instant::now();
                let batch_deadline=batch_start+Duration::from_secs(1).min(window);
                while let Ok(next)=rx.recv_timeout(batch_deadline.saturating_duration_since(Instant::now())) {
                    match next {Command::Record(line,t,false) if t/86_400_000_000_000==clock/86_400_000_000_000 && size+line.len()+1<=segment_bytes=>{size+=line.len()+1;records.push(line);}, other=>{pending=Some(other);break}}
                }
                retained.push_back(RetainedBatch { records, native_start: clock,
                    native_text: false, sequence: 0, started: batch_start });
                if shared.state.lock().unwrap().error.as_deref() != Some(DISK_BUDGET_ERROR) {
                    drain_retained(&mut retained, &shared, |batch| persist_window_batch(
                        &path, &shared, &mut active, &mut sequence, segment_bytes, max_disk, batch).map(|()| None));
                }
            }
            Ok(Command::Barrier(done)) => {
                drain_retained(&mut retained, &shared, |batch| persist_window_batch(
                    &path, &shared, &mut active, &mut sequence, segment_bytes, max_disk, batch).map(|()| None));
                let _=done.send(());
            }
            Ok(Command::Close(done)) => {
                drain_retained(&mut retained, &shared, |batch| persist_window_batch(
                    &path, &shared, &mut active, &mut sequence, segment_bytes, max_disk, batch).map(|()| None));
                if let Err(e)=window_seal(&path,&shared,&mut active){storage_error(&shared, &e);}drop(active.take());drop(held_lock.take());shared.state.lock().unwrap().closed=true;shared.completion.notify_all();let _=done.send(());break;}
            Ok(_) => {shared.state.lock().unwrap().error.get_or_insert("storage: invalid window command".into());}
            Err(mpsc::RecvTimeoutError::Timeout)=>{},
            Err(mpsc::RecvTimeoutError::Disconnected)=>{let _=window_seal(&path,&shared,&mut active);shared.state.lock().unwrap().closed=true;shared.completion.notify_all();break;}
        }
    }
}

#[cfg(test)]
mod window_tests {
    use super::*;
    #[test]
    fn batch_crossing_utc_day_rotates_at_record_boundary() {
        let path=std::env::temp_dir().join(run_id());fs::create_dir(&path).unwrap();
        let lock=File::create(path.join("lock")).unwrap();let shared=Arc::new(Shared{state:Mutex::new(State{accepted:2,outstanding:2,..State::default()}),completion:Condvar::new(),run_id:run_id(),source_schema:SCHEMA_NATIVE_LOG});
        let (tx,rx)=mpsc::channel();let (done,finished)=mpsc::channel();
        let day=native_clock_ns()/86_400_000_000_000;
        tx.send(Command::Record("{\"a\":1}".into(),day*86_400_000_000_000+1,false)).unwrap();
        tx.send(Command::Record("{\"b\":2}".into(),(day+1)*86_400_000_000_000+1,false)).unwrap();tx.send(Command::Close(done)).unwrap();
        window_worker(path.clone(),rx,shared,1024,65536,lock,Duration::from_secs(300));finished.recv().unwrap();
        let mut logs=fs::read_dir(&path).unwrap().flatten().filter(|e|e.path().extension().is_some_and(|v|v=="log")).map(|e|fs::read_to_string(e.path()).unwrap()).collect::<Vec<_>>();logs.sort();assert_eq!(logs,vec!["{\"a\":1}\n","{\"b\":2}\n"]);fs::remove_dir_all(path).unwrap();
    }
}

#[cfg(test)]
mod schema_tests {
    use super::*;
    use std::time::Duration;

    fn drive(schema: Option<&str>, name: &str) -> (String, String) {
        let dir = std::env::temp_dir().join(format!("tl-schema-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        #[cfg(unix)] { use std::os::unix::fs::PermissionsExt; fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap(); }
        let state = dir.to_str().unwrap().to_string();
        let recorder = match schema {
            Some(s) => Recorder::new_windowed_with_schema(state, 8, 4096, 1 << 20, Duration::from_secs(300), s).unwrap(),
            None => Recorder::new_windowed(state, 8, 4096, 1 << 20, Duration::from_secs(300)).unwrap(),
        };
        assert!(recorder.append("{\"a\":1}".into()));
        recorder.close();
        let mut anchor = String::new();
        let mut sidecar = String::new();
        for entry in fs::read_dir(&dir).unwrap().flatten() {
            let file = entry.file_name().to_string_lossy().into_owned();
            if file.ends_with(".native-time.json") { anchor = fs::read_to_string(entry.path()).unwrap(); }
            if file.ends_with(".source.json") { sidecar = fs::read_to_string(entry.path()).unwrap(); }
        }
        let _ = fs::remove_dir_all(&dir);
        (anchor, sidecar)
    }

    #[test]
    fn the_default_windowed_recorder_keeps_the_native_log_schema() {
        let (anchor, sidecar) = drive(None, "default");
        assert!(anchor.contains("\"source_schema\":\"native-log-file.v1\""), "{anchor}");
        assert!(sidecar.contains("\"source_schema\":\"native-log-file.v1\""), "{sidecar}");
    }

    #[test]
    fn a_backtest_summary_recorder_writes_its_own_schema_into_anchor_and_sidecar() {
        let (anchor, sidecar) = drive(Some("backtest-summary.v1"), "backtest");
        assert!(anchor.contains("\"source_schema\":\"backtest-summary.v1\""), "{anchor}");
        assert!(sidecar.contains("\"source_schema\":\"backtest-summary.v1\""), "{sidecar}");
    }

    #[test]
    fn an_unknown_schema_is_refused() {
        let dir = std::env::temp_dir().join(format!("tl-schema-{}-unknown", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        assert!(Recorder::new_windowed_with_schema(dir.to_str().unwrap().into(), 8, 4096, 1 << 20, Duration::from_secs(300), "other.v1").is_err());
        let _ = fs::remove_dir_all(&dir);
    }
}
