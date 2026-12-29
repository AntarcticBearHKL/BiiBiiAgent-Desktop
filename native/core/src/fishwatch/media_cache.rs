//! Shared HTTP Range block cache + loopback proxy for agent media reads.
//!
//! Mobile `watch_clip` caches 512 KB remote byte ranges in memory and on disk
//! so repeated clips and sidebar preview frames reuse downloaded blocks instead
//! of re-fetching from the CDN. The desktop engine decodes with ffmpeg, so the
//! equivalent is a tiny loopback HTTP server: ffmpeg reads `http://127.0.0.1`
//! ranges and the proxy fulfils them from the shared cache, fetching only
//! missing blocks from the signed CDN URL.
//!
//! Order of preference in callers: cached range proxy -> direct remote URL ->
//! full movie download. If the CDN answers `Range` with HTTP 200, starting the
//! proxy fails quickly and callers fall back without reading the whole body.

use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, BufReader, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, bail, Context, Result};

use crate::bilibili::MediaRangeFetcher;
use crate::fish::runtime;

pub const MEDIA_RANGE_BLOCK: u64 = 512 * 1024;
const MEDIA_RANGE_MEM_BLOCKS: usize = 24;
const MEDIA_RANGE_DISK_MAX_FILES: usize = 140;
const MEDIA_RANGE_DISK_KEEP_FILES: usize = 100;
const RANGE_PRUNE_INTERVAL: Duration = Duration::from_secs(60);

/// One video track to expose through the range cache. `quality` keeps streams
/// of different resolutions in separate block folders because their byte
/// layouts differ even for the same `bvid`/`cid`.
#[derive(Clone, Debug)]
pub struct MediaOrigin {
    pub bvid: String,
    pub cid: u64,
    pub quality: String,
    pub url: String,
    pub referer: String,
}

impl MediaOrigin {
    pub fn new(bvid: &str, cid: u64, quality: impl Into<String>, url: &str, referer: &str) -> Self {
        Self {
            bvid: bvid.trim().to_string(),
            cid,
            quality: quality.into(),
            url: url.trim().to_string(),
            referer: referer.to_string(),
        }
    }

    pub fn cache_key(&self) -> String {
        format!("{}-{}-{}", safe_bvid(&self.bvid), self.cid, self.quality)
    }

    pub fn cache_dir(&self) -> PathBuf {
        crate::paths::root()
            .join("cache")
            .join("agent_media_range")
            .join(self.cache_key())
    }
}

fn safe_bvid(bvid: &str) -> String {
    let cleaned: String = bvid
        .trim()
        .chars()
        .map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '_' })
        .take(40)
        .collect();
    if cleaned.is_empty() {
        "video".to_string()
    } else {
        cleaned
    }
}

#[derive(Default)]
struct MemoryBlocks {
    map: HashMap<(String, u64), Vec<u8>>,
    order: VecDeque<(String, u64)>,
}

impl MemoryBlocks {
    fn get(&mut self, key: &(String, u64)) -> Option<Vec<u8>> {
        let value = self.map.get(key)?.clone();
        if let Some(position) = self.order.iter().position(|item| item == key) {
            self.order.remove(position);
        }
        self.order.push_back(key.clone());
        Some(value)
    }

    fn put(&mut self, key: (String, u64), bytes: Vec<u8>) {
        self.map.insert(key.clone(), bytes);
        if let Some(position) = self.order.iter().position(|item| item == &key) {
            self.order.remove(position);
        }
        self.order.push_back(key);
        while self.map.len() > MEDIA_RANGE_MEM_BLOCKS {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            self.map.remove(&oldest);
        }
    }
}

fn memory_blocks() -> &'static Mutex<MemoryBlocks> {
    static BLOCKS: OnceLock<Mutex<MemoryBlocks>> = OnceLock::new();
    BLOCKS.get_or_init(|| Mutex::new(MemoryBlocks::default()))
}

fn memory_get(key: &(String, u64)) -> Option<Vec<u8>> {
    memory_blocks()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get(key)
}

fn memory_put(key: (String, u64), bytes: Vec<u8>) {
    memory_blocks()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .put(key, bytes);
}

fn block_lock(dir_key: &str, block: u64) -> Arc<Mutex<()>> {
    static LOCKS: OnceLock<Mutex<HashMap<(String, u64), Arc<Mutex<()>>>>> = OnceLock::new();
    let mut map = LOCKS
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    map.entry((dir_key.to_string(), block))
        .or_insert_with(|| Arc::new(Mutex::new(())))
        .clone()
}

fn stamp() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0)
}

fn write_atomic(target: &Path, data: &[u8]) -> Result<()> {
    if let Some(parent) = target.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let name = target
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or("block");
    let tmp = target.with_file_name(format!(".{name}.{}-{}.tmp", std::process::id(), stamp()));
    std::fs::write(&tmp, data).with_context(|| format!("写入缓存临时文件失败：{}", tmp.display()))?;
    if std::fs::rename(&tmp, target).is_err() {
        let _ = std::fs::remove_file(target);
        if let Err(error) = std::fs::rename(&tmp, target) {
            let _ = std::fs::remove_file(&tmp);
            return Err(error).with_context(|| format!("写入缓存文件失败：{}", target.display()));
        }
    }
    Ok(())
}

fn read_size_file(dir: &Path) -> Option<u64> {
    let text = std::fs::read_to_string(dir.join("size.txt")).ok()?;
    text.trim().parse::<u64>().ok().filter(|value| *value > 0)
}

fn ensure_size(fetcher: &MediaRangeFetcher, origin: &MediaOrigin, dir: &Path) -> Result<u64> {
    if let Some(size) = read_size_file(dir) {
        return Ok(size);
    }
    let dir_key = origin.cache_key();
    let lock = block_lock(&dir_key, 0);
    let _guard = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(size) = read_size_file(dir) {
        return Ok(size);
    }
    let response = runtime()
        .block_on(fetcher.fetch(0, MEDIA_RANGE_BLOCK - 1))
        .context("探测视频流长度失败")?;
    if response.status == 200 {
        let size = response
            .total
            .map(|value| format!("，{value} 字节"))
            .unwrap_or_default();
        bail!("视频流不支持 Range（HTTP 200{size}）");
    }
    if response.status != 206 {
        bail!("读取视频流 Range 失败：HTTP {}", response.status);
    }
    let total = response
        .total
        .ok_or_else(|| anyhow!("视频流缺少总长度"))?;
    let expected = total.min(MEDIA_RANGE_BLOCK) as usize;
    if response.bytes.len() != expected {
        bail!(
            "视频流首段长度不符：期望 {expected}，实际 {}",
            response.bytes.len()
        );
    }
    std::fs::create_dir_all(dir)?;
    write_atomic(&dir.join("size.txt"), total.to_string().as_bytes())?;
    write_atomic(&dir.join("b0.bin"), &response.bytes)?;
    memory_put((dir_key, 0), response.bytes);
    prune_if_needed();
    Ok(total)
}

fn block_bytes(
    fetcher: &MediaRangeFetcher,
    dir_key: &str,
    dir: &Path,
    total: u64,
    block_index: u64,
) -> Result<Vec<u8>> {
    let start = block_index.saturating_mul(MEDIA_RANGE_BLOCK);
    if start >= total {
        return Ok(Vec::new());
    }
    let expected = (total - start).min(MEDIA_RANGE_BLOCK) as usize;
    let key = (dir_key.to_string(), block_index);
    if let Some(bytes) = memory_get(&key) {
        if bytes.len() == expected {
            return Ok(bytes);
        }
    }
    let block_path = dir.join(format!("b{block_index}.bin"));
    if let Ok(meta) = std::fs::metadata(&block_path) {
        if meta.len() == expected as u64 {
            if let Ok(bytes) = std::fs::read(&block_path) {
                if bytes.len() == expected {
                    memory_put(key, bytes.clone());
                    return Ok(bytes);
                }
            }
        }
    }
    let lock = block_lock(dir_key, block_index);
    let _guard = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(bytes) = memory_get(&key) {
        if bytes.len() == expected {
            return Ok(bytes);
        }
    }
    if let Ok(bytes) = std::fs::read(&block_path) {
        if bytes.len() == expected {
            memory_put(key, bytes.clone());
            return Ok(bytes);
        }
    }
    let end = (start + MEDIA_RANGE_BLOCK - 1).min(total - 1);
    let response = runtime()
        .block_on(fetcher.fetch(start, end))
        .with_context(|| format!("读取视频分块 {block_index} 失败"))?;
    if response.status != 206 {
        bail!("视频流分块 {block_index} 返回 HTTP {}", response.status);
    }
    if response.bytes.len() != expected {
        bail!(
            "视频流分块 {block_index} 长度不符：期望 {expected}，实际 {}",
            response.bytes.len()
        );
    }
    let _ = write_atomic(&block_path, &response.bytes);
    memory_put(key, response.bytes.clone());
    prune_if_needed();
    Ok(response.bytes)
}

fn collect_block_files(dir: &Path, out: &mut Vec<(SystemTime, PathBuf)>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_block_files(&path, out);
        } else if path
            .extension()
            .and_then(|extension| extension.to_str())
            == Some("bin")
        {
            let modified = entry
                .metadata()
                .ok()
                .and_then(|meta| meta.modified().ok())
                .unwrap_or(SystemTime::UNIX_EPOCH);
            out.push((modified, path));
        }
    }
}

fn prune_if_needed() {
    static LAST_PRUNE: OnceLock<Mutex<Option<Instant>>> = OnceLock::new();
    {
        let mut last = LAST_PRUNE
            .get_or_init(|| Mutex::new(None))
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let now = Instant::now();
        if let Some(previous) = *last {
            if now.duration_since(previous) < RANGE_PRUNE_INTERVAL {
                return;
            }
        }
        *last = Some(now);
    }
    let root = crate::paths::root().join("cache").join("agent_media_range");
    let mut files = Vec::new();
    collect_block_files(&root, &mut files);
    if files.len() <= MEDIA_RANGE_DISK_MAX_FILES {
        return;
    }
    files.sort_by(|left, right| left.0.cmp(&right.0));
    let remove = files.len().saturating_sub(MEDIA_RANGE_DISK_KEEP_FILES);
    for (_, path) in files.into_iter().take(remove) {
        let _ = std::fs::remove_file(path);
    }
}

struct ProxyState {
    fetcher: MediaRangeFetcher,
    dir_key: String,
    dir: PathBuf,
    total: u64,
}

/// A loopback HTTP server backed by the shared range-block cache. The caller
/// passes [`RangeProxy::url`] to ffmpeg and keeps the guard alive until the
/// ffmpeg process exits.
pub struct RangeProxy {
    addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    join: Option<std::thread::JoinHandle<()>>,
}

impl RangeProxy {
    pub fn start(fetcher: MediaRangeFetcher, origin: MediaOrigin) -> Result<Self> {
        let dir = origin.cache_dir();
        std::fs::create_dir_all(&dir)
            .with_context(|| format!("创建视频分块缓存目录失败：{}", dir.display()))?;
        let total = ensure_size(&fetcher, &origin, &dir)?;
        let state = Arc::new(ProxyState {
            fetcher,
            dir_key: origin.cache_key(),
            dir,
            total,
        });
        let listener = TcpListener::bind("127.0.0.1:0").context("启动视频 Range 代理失败")?;
        listener.set_nonblocking(true)?;
        let addr = listener.local_addr()?;
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = shutdown.clone();
        let join = std::thread::Builder::new()
            .name("bibi-range-proxy".to_string())
            .spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((stream, _)) => {
                            let state = state.clone();
                            let _ = std::thread::Builder::new()
                                .name("bibi-range-io".to_string())
                                .spawn(move || {
                                    // ffmpeg closes connections as soon as it has
                                    // read enough frames, so a write error here is
                                    // expected; real block-fetch errors are logged
                                    // in serve_connection.
                                    let _ = serve_connection(stream, &state);
                                });
                        }
                        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(8));
                        }
                        Err(_) => std::thread::sleep(Duration::from_millis(25)),
                    }
                }
            })
            .context("启动视频 Range 代理线程失败")?;
        Ok(Self {
            addr,
            shutdown,
            join: Some(join),
        })
    }

    pub fn url(&self) -> String {
        format!("http://{}/media", self.addr)
    }
}

impl Drop for RangeProxy {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        let _ = TcpStream::connect(self.addr);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

fn serve_connection(mut stream: TcpStream, state: &ProxyState) -> Result<()> {
    // On Windows an accepted socket can inherit the listener's non-blocking
    // flag; blocking mode plus timeouts keeps BufReader/write_all predictable.
    stream.set_nonblocking(false)?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line)? == 0 {
        return Ok(());
    }
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_ascii_uppercase();
    let _target = parts.next().unwrap_or("/");
    let mut range_header: Option<String> = None;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((name, value)) = trimmed.split_once(':') {
            if name.trim().eq_ignore_ascii_case("range") {
                range_header = Some(value.trim().to_string());
            }
        }
    }
    drop(reader);
    if method != "GET" && method != "HEAD" {
        stream.write_all(
            b"HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 18\r\nConnection: close\r\n\r\nMethod Not Allowed",
        )?;
        return Ok(());
    }
    let total = state.total;
    let (start, end, partial) = match range_header.as_deref() {
        Some(value) => match parse_byte_range(value, total) {
            Some((start, end)) => (start, end, true),
            None => {
                let head = format!(
                    "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Range: bytes */{total}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                );
                stream.write_all(head.as_bytes())?;
                return Ok(());
            }
        },
        None => (0, total.saturating_sub(1), false),
    };
    let length = end.saturating_sub(start).saturating_add(1);
    let headers = if partial {
        format!(
            "HTTP/1.1 206 Partial Content\r\nContent-Type: video/mp4\r\nAccept-Ranges: bytes\r\nContent-Range: bytes {start}-{end}/{total}\r\nContent-Length: {length}\r\nConnection: close\r\n\r\n"
        )
    } else {
        format!(
            "HTTP/1.1 200 OK\r\nContent-Type: video/mp4\r\nAccept-Ranges: bytes\r\nContent-Length: {length}\r\nConnection: close\r\n\r\n"
        )
    };
    stream.write_all(headers.as_bytes())?;
    if method == "HEAD" {
        return Ok(());
    }
    let mut position = start;
    while position <= end {
        let block_index = position / MEDIA_RANGE_BLOCK;
        let block_start = block_index.saturating_mul(MEDIA_RANGE_BLOCK);
        let block = match block_bytes(
            &state.fetcher,
            &state.dir_key,
            &state.dir,
            total,
            block_index,
        ) {
            Ok(block) => block,
            Err(error) => {
                crate::debug_log(&format!(
                    "media range proxy block failed key={} block={} err={error:#}",
                    state.dir_key, block_index
                ));
                return Err(error);
            }
        };
        let offset = (position - block_start) as usize;
        if offset >= block.len() {
            break;
        }
        let available = block.len() - offset;
        let take = available.min((end - position + 1) as usize);
        stream.write_all(&block[offset..offset + take])?;
        position += take as u64;
    }
    let _ = stream.flush();
    Ok(())
}

/// Parse one HTTP `Range` header value into inclusive byte offsets clamped to
/// `total`. Returns `None` for malformed or unsatisfiable ranges.
fn parse_byte_range(value: &str, total: u64) -> Option<(u64, u64)> {
    if total == 0 {
        return None;
    }
    let spec = value.trim().strip_prefix("bytes=")?;
    let first = spec.split(',').next()?.trim();
    let (start_text, end_text) = first.split_once('-')?;
    if start_text.trim().is_empty() {
        let suffix = end_text.trim().parse::<u64>().ok()?;
        if suffix == 0 {
            return None;
        }
        let start = total.saturating_sub(suffix);
        return Some((start, total - 1));
    }
    let start = start_text.trim().parse::<u64>().ok()?;
    if start >= total {
        return None;
    }
    let end = if end_text.trim().is_empty() {
        total - 1
    } else {
        end_text.trim().parse::<u64>().ok()?.min(total - 1)
    };
    if end < start {
        return None;
    }
    Some((start, end))
}


