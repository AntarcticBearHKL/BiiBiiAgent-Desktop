//!  首页与视频：信息流、分区、排行、视频详情、播放地址(playurl)、画质档位与 CDN 选路。

use super::*;
use serde::{Deserialize, Deserializer, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};

/// The hover/feed prefetch and the native player ask for the same two
/// responses; a feed card can stay on screen for a couple of minutes before
/// the click, so keep the resolved playurl/view longer than a hover. Signed
/// media URLs stay valid for roughly an hour, so three minutes is safe and
/// removes the 200–500 ms resolve round-trip on an already prefetched card.
const SOURCE_CACHE_TTL: Duration = Duration::from_secs(180);
/// Signed media URLs stay reusable for five minutes, matching the mobile
/// watch_clip cache so repeated clips and preview frames skip playurl.
const PLAYURL_CACHE_TTL: Duration = Duration::from_secs(300);
const SOURCE_CACHE_MAX: usize = 16;

/// Upper bound for `BILI_FEED_PAGES` (each page is one signed request).
const MAX_FEED_PAGES: usize = 8;

/// Bilibili's image CDN accepts a `@WxH` resize suffix; request a small webp
/// thumbnail instead of the full-size cover.
const THUMB_SUFFIX: &str = "@480w_270h_1c.webp";

/// Hard cap on thumbnails fetched for one list, so a very long view cannot
/// spawn an unbounded number of image requests.
pub const THUMB_MAX_PER_VIEW: usize = 120;

// -- 收藏推荐 caching ---------------------------------------------------------

/// Counts thumbnails that had to fall back from the small CDN variant to the
/// raw URL (diagnostic only, surfaced through `BILI_DEBUG_LOG`).
static THUMB_FALLBACKS: AtomicU64 = AtomicU64::new(0);

pub fn thumb_fallbacks() -> u64 {
    THUMB_FALLBACKS.load(Ordering::Relaxed)
}

// -- f216: cover request telemetry -------------------------------------------
//
// One counter per outcome bucket plus the timing of the whole `fetch_thumb`
// call (both CDN attempts included). The per-second QA watchdog prints the
// deltas, so "every cover stops appearing" can be told apart from "the CDN
// started answering 403" without guessing.

/// HTTP 2xx answers, HTTP 3xx, 4xx and 5xx, transport/timeout errors and
/// decode failures. `THUMB_REQ_*` sum to the requests started.
pub static THUMB_REQ_2XX: AtomicU64 = AtomicU64::new(0);

pub static THUMB_REQ_3XX: AtomicU64 = AtomicU64::new(0);

pub static THUMB_REQ_4XX: AtomicU64 = AtomicU64::new(0);

pub static THUMB_REQ_5XX: AtomicU64 = AtomicU64::new(0);

pub static THUMB_REQ_NET: AtomicU64 = AtomicU64::new(0);

pub static THUMB_DECODE_FAIL: AtomicU64 = AtomicU64::new(0);

/// Total wall time and worst single call of `fetch_thumb`, in ms.
pub static THUMB_MS_TOTAL: AtomicU64 = AtomicU64::new(0);

pub static THUMB_MS_MAX: AtomicU64 = AtomicU64::new(0);

/// `fetch_thumb` calls that returned `Ok`.
pub static THUMB_OK: AtomicU64 = AtomicU64::new(0);

fn thumb_note_status(status: u16) {
    match status {
        200..=299 => THUMB_REQ_2XX.fetch_add(1, Ordering::Relaxed),
        300..=399 => THUMB_REQ_3XX.fetch_add(1, Ordering::Relaxed),
        400..=499 => THUMB_REQ_4XX.fetch_add(1, Ordering::Relaxed),
        _ => THUMB_REQ_5XX.fetch_add(1, Ordering::Relaxed),
    };
}

/// One cover request's outcome, printed per second by the QA watchdog.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct ThumbStats {
    pub ok: u64,
    pub req_2xx: u64,
    pub req_3xx: u64,
    pub req_4xx: u64,
    pub req_5xx: u64,
    pub net_err: u64,
    pub decode_fail: u64,
    pub ms_total: u64,
    pub ms_max: u64,
}

pub fn thumb_stats() -> ThumbStats {
    ThumbStats {
        ok: THUMB_OK.load(Ordering::Relaxed),
        req_2xx: THUMB_REQ_2XX.load(Ordering::Relaxed),
        req_3xx: THUMB_REQ_3XX.load(Ordering::Relaxed),
        req_4xx: THUMB_REQ_4XX.load(Ordering::Relaxed),
        req_5xx: THUMB_REQ_5XX.load(Ordering::Relaxed),
        net_err: THUMB_REQ_NET.load(Ordering::Relaxed),
        decode_fail: THUMB_DECODE_FAIL.load(Ordering::Relaxed),
        ms_total: THUMB_MS_TOTAL.load(Ordering::Relaxed),
        ms_max: THUMB_MS_MAX.load(Ordering::Relaxed),
    }
}

/// How many feed pages one batch spans. Overridable with `BILI_FEED_PAGES`
/// (clamped to `1..=MAX_FEED_PAGES`); defaults to [`DEFAULT_FEED_PAGES`].
pub fn feed_pages() -> usize {
    std::env::var("BILI_FEED_PAGES")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .map(|pages| pages.clamp(1, MAX_FEED_PAGES))
        .unwrap_or(DEFAULT_FEED_PAGES)
}

/// Pages a single 换一换 advances the recommendation feed by.
pub fn feed_batch() -> u64 {
    feed_pages() as u64
}

/// Largest page size the list endpoints are asked for. The paged sections fetch
/// with `ps = list_page_size` so one API page is exactly one screen; a larger
/// request (or a non-positive one) is out of range and the endpoint keeps its
/// own default instead.
pub const MAX_PAGE_SIZE: i64 = 50;

/// The `ps` value to send for a client-chosen page size: `None` when `size`
/// falls outside `1..=MAX_PAGE_SIZE`, in which case the caller omits `ps` and
/// the endpoint applies its own default.
pub fn page_size_param(size: i64) -> Option<i64> {
    (1..=MAX_PAGE_SIZE).contains(&size).then_some(size)
}

impl Session {
    /// One video's related list (the 相关推荐 the player shows), filtered to
    /// real archive entries: ads carry no `bvid` and/or a non-`av` `goto`.
    /// Cached for [`FAV_RELATED_TTL`] per `bvid`.
    ///
    /// **No paging**: `archive/related` ignores `pn`, `ps` and `page` (probed
    /// 2026-11-10: `?pn=2` and `?ps=50` returned the byte-identical 53 KB
    /// payload as the bare request). The endpoint answers its whole list in one
    /// response, so the 详情 page shows every item it receives and has no
    /// load-more request to make.
    ///
    /// Safe to call from several tasks at once: the cache is only locked for the
    /// lookup and the store, never across the request.
    pub async fn related(&self, bvid: &str) -> Result<Vec<FeedVideo>> {
        let bvid = bvid.trim();
        if bvid.is_empty() {
            bail!("获取相关视频失败：bvid 为空");
        }
        if let Some(cached) = fav_related_cached(bvid) {
            return Ok(cached);
        }
        let referer = format!("https://www.bilibili.com/video/{bvid}");
        let resp: RelatedResp = self
            .client
            .get(RELATED_URL)
            .query(&[("bvid", bvid)])
            .header(REFERER, referer)
            .send()
            .await?
            .json()
            .await?;
        if resp.code != 0 {
            return Err(fav_error("获取相关视频失败", resp.code, &resp.message));
        }
        let items = related_from(resp.data.unwrap_or_default());
        crate::debug_log(&format!("related bvid={bvid} n={}", items.len()));
        fav_related_store(bvid, &items);
        Ok(items)
    }
}

impl Session {
    /// Full metadata for one video (WBI-signed, one retry).
    pub async fn video_view(&self, bvid: &str) -> Result<VideoDetail> {
        self.video_view_params(vec![("bvid".to_string(), bvid.to_string())])
            .await
    }

    /// The same view endpoint accepts the old numeric `aid`; used by the
    /// clipboard share parser for `av` links.
    pub async fn video_view_aid(&self, aid: u64) -> Result<VideoDetail> {
        self.video_view_params(vec![("aid".to_string(), aid.to_string())])
            .await
    }

    async fn video_view_params(&self, params: Vec<(String, String)>) -> Result<VideoDetail> {
        let cache_key = params
            .iter()
            .map(|(key, value)| format!("{key}={value}"))
            .collect::<Vec<_>>()
            .join("&");
        if let Ok(cache) = self.sources.view.lock() {
            if let Some((at, detail)) = cache.get(&cache_key) {
                if at.elapsed() < SOURCE_CACHE_TTL {
                    return Ok(detail.clone());
                }
            }
        }
        let mut resp: ViewResp = self.wbi_call(VIEW_URL, &params, false).await?.1;
        if resp.code != 0 {
            resp = self.wbi_call(VIEW_URL, &params, true).await?.1;
        }
        if resp.code != 0 {
            let zone = if matches!(resp.code, -403 | -404 | -10403) {
                self.current_zone().await
            } else {
                None
            };
            bail!(
                "{}",
                video_view_error(resp.code, &resp.message, zone.as_deref())
            );
        }
        let data = resp
            .data
            .ok_or_else(|| anyhow!("获取视频详情失败：响应缺少 data"))?;
        // The upload's own resolution is the only evidence `playurl` cannot see
        // (it reports what this account may play, not what the source has), so
        // it is kept for the tier fallback of the very next `playurl` call.
        remember_native_height(
            &data.bvid,
            data.dimension.as_ref().map(|size| size.height).unwrap_or(0),
        );
        let detail = detail_from_view(data);
        if let Ok(mut cache) = self.sources.view.lock() {
            if cache.len() >= SOURCE_CACHE_MAX {
                cache.clear();
            }
            cache.insert(cache_key, (Instant::now(), detail.clone()));
        }
        Ok(detail)
    }
}

/// Turn the view endpoint's permanent visibility codes into wording a viewer
/// can act on. A deleted or private video is not a transient network fault, so
/// the player should not keep saying "code=-404" while offering a retry.
///
/// Bilibili deliberately answers `-404` both for removed uploads and for
/// videos its licensing rules hide from this IP. When the egress IP is outside
/// mainland China the app says so instead of falsely claiming the upload was
/// deleted; `-10403` is always a region refusal.
const ZONE_URL: &str = "https://api.bilibili.com/x/web-interface/zone";

#[derive(Deserialize)]
struct ZoneResp {
    #[serde(default)]
    code: i64,
    #[serde(default)]
    data: Option<ZoneData>,
}

#[derive(Deserialize)]
struct ZoneData {
    #[serde(default)]
    country: String,
    #[serde(default)]
    province: String,
}

static IP_ZONE_CACHE: Mutex<Option<(String, Instant)>> = Mutex::new(None);
const IP_ZONE_TTL: Duration = Duration::from_secs(30 * 60);

impl Session {
    /// The current egress region exactly as Bilibili sees it. Cached for a
    /// short while because it is only needed on a failed video open.
    async fn current_zone(&self) -> Option<String> {
        if let Ok(cache) = IP_ZONE_CACHE.lock() {
            if let Some((zone, at)) = cache.as_ref() {
                if at.elapsed() < IP_ZONE_TTL {
                    return Some(zone.clone());
                }
            }
        }
        let resp: ZoneResp = self
            .client
            .get(ZONE_URL)
            .timeout(Duration::from_secs(4))
            .send()
            .await
            .ok()?
            .json()
            .await
            .ok()?;
        if resp.code != 0 {
            return None;
        }
        let data = resp.data?;
        let country = data.country.trim();
        if country.is_empty() {
            return None;
        }
        let province = data.province.trim();
        let zone = if province.is_empty() || province == country {
            country.to_string()
        } else {
            format!("{country}·{province}")
        };
        if let Ok(mut cache) = IP_ZONE_CACHE.lock() {
            *cache = Some((zone.clone(), Instant::now()));
        }
        crate::debug_log(&format!("ip zone={zone}"));
        Some(zone)
    }

    fn is_mainland_zone(zone: &str) -> bool {
        zone.starts_with("中国")
            && !zone.contains("香港")
            && !zone.contains("澳门")
            && !zone.contains("台湾")
    }
}

fn video_view_error(code: i64, message: &str, zone: Option<&str>) -> String {
    let raw = message.trim();
    let region_message = raw.contains("地区")
        || raw.contains("地域")
        || raw.contains("版权")
        || raw.contains("区域");
    let outside = zone
        .map(|zone| !Session::is_mainland_zone(zone))
        .unwrap_or(false);
    if code == -10403 || region_message {
        let at = zone
            .map(|zone| format!("（当前 IP 地区：{zone}）"))
            .unwrap_or_default();
        return if region_message && !raw.is_empty() {
            format!("该视频在当前地区受版权限制，无法播放{at}：{raw}")
        } else {
            format!("该视频在当前地区受版权限制，无法播放{at}")
        };
    }
    if code == -404 && outside {
        return format!(
            "该视频在当前 IP 地区（{}）受版权限制，无法播放",
            zone.unwrap_or("")
        );
    }
    let base = match code {
        -404 => "视频不存在或已被删除".to_string(),
        -403 => "视频不可见或无访问权限".to_string(),
        62002 => "稿件不可见，可能已被 UP 主删除或设为私密".to_string(),
        62004 => "稿件审核中，暂不可见".to_string(),
        62012 => "仅 UP 主自己可见".to_string(),
        _ => {
            if raw.is_empty() {
                format!("获取视频详情失败（B站 code={code}）")
            } else {
                format!("获取视频详情失败（B站 code={code}）：{raw}")
            }
        }
    };
    if raw.is_empty() || raw == "啥都木有" || raw == "请求错误" {
        base
    } else {
        format!("{base}（B站：{raw}）")
    }
}

impl Session {
    /// 进度条悬停预览的雪碧图 (storyboard)。
    ///
    /// B站 web 播放器 hover 进度条时显示的那张预览图就来自这里：一张
    /// `img_x_len x img_y_len`（实测 10x10）的格子图，每格 `img_x_size x
    /// img_y_size`（实测 480x270），`image` 给出 1..N 张 jpg，`index` 给出每格
    /// 的时间戳（秒）。未登录 / 视频没有切片时 `code != 0`，这里返回 `Err`，
    /// 调用方据此降级成“只显示时间”，不向用户报错。
    pub async fn videoshot(&self, bvid: &str, cid: u64) -> Result<VideoShot> {
        if bvid.trim().is_empty() || cid == 0 {
            bail!("videoshot: 缺少 bvid/cid");
        }
        let params: Vec<(&str, String)> = vec![
            ("bvid", bvid.trim().to_string()),
            ("cid", cid.to_string()),
            ("index", "1".to_string()),
        ];
        let referer = format!("https://www.bilibili.com/video/{}", bvid.trim());
        let resp: ShotResp = self
            .get_query_json(VIDEOSHOT_URL, &params, Some(&referer))
            .await?;
        if resp.code != 0 {
            let message = resp.message.trim();
            if message.is_empty() {
                bail!("videoshot 不可用（code={}）", resp.code);
            }
            bail!("videoshot 不可用：{message}（code={}）", resp.code);
        }
        let data = resp.data.unwrap_or_default();
        let shot = videoshot_from(data)?;
        crate::debug_log(&format!(
            "videoshot ok bvid={} cid={cid} sheets={} cols={} rows={} cell={}x{} tiles={}",
            bvid.trim(),
            shot.sheets.len(),
            shot.cols,
            shot.rows,
            shot.cell_w,
            shot.cell_h,
            shot.times.len()
        ));
        Ok(shot)
    }

    // -- 视频评论 (comments) ------------------------------------------------
}

impl Session {
    /// Resolve the playable media URLs for one `bvid`/`cid` pair.
    ///
    /// Every query parameter is WBI-signed. A non-zero `code` (e.g. a stale key
    /// signature) triggers exactly one retry after force-refreshing the WBI
    /// keys; if it still fails the API code and HTTP status are reported.
    pub async fn playurl(&self, bvid: &str, cid: u64) -> Result<PlayInfo> {
        let cache_key = (bvid.to_string(), cid);
        if let Ok(cache) = self.sources.playurl.lock() {
            if let Some((at, info)) = cache.get(&cache_key) {
                if at.elapsed() < PLAYURL_CACHE_TTL {
                    return Ok(info.clone());
                }
            }
        }
        let params = playurl_params(bvid, cid);
        let (mut status, mut body) = match self.playurl_request(&params, false).await {
            Ok(result) => result,
            Err(err) => {
                // A PGC episode (or a risk-controlled request) can answer the
                // WBI endpoint with a non-JSON 412. The plain endpoint takes the
                // same bvid/cid and is the path 番剧 playback is verified on.
                crate::debug_log(&format!("playurl wbi failed bvid={bvid} err={err:#}"));
                self.playurl_plain_request(&params).await?
            }
        };
        if body.code != 0 {
            let (retry_status, retry_body) = self.playurl_request(&params, true).await.unwrap_or((
                0,
                PlayUrlResp {
                    code: -1,
                    data: None,
                },
            ));
            if retry_body.code == 0 {
                status = retry_status;
                body = retry_body;
            }
        }
        if body.code != 0 {
            // PGC: `x/player/wbi/playurl` is refused for 番剧 episodes, while
            // the unsigned `x/player/playurl` answers with a real DASH tree.
            let (plain_status, plain_body) = self.playurl_plain_request(&params).await?;
            crate::debug_log(&format!(
                "playurl plain fallback bvid={bvid} wbi_code={} code={} http={plain_status}",
                body.code, plain_body.code
            ));
            status = plain_status;
            body = plain_body;
        }

        crate::debug_log(&format!("playurl code={} http={status}", body.code));

        if body.code != 0 {
            // A region refusal is the one failure where naming the viewer's
            // egress region is more useful than the raw Bilibili code.
            if body.code == -10403 {
                let zone = self.current_zone().await;
                if let Some(zone) = zone {
                    bail!(
                        "该视频在当前 IP 地区（{zone}）受版权限制，无法播放（code=-10403）"
                    );
                }
            }
            // Name the site's refusal in Chinese when the code has a known
            // meaning (-404 内容不存在, -10403 地区限制, 87007 大会员). The
            // player's toast shows this text verbatim.
            if let Some(reason) = pgc_reason(body.code) {
                bail!("{reason}（code={}）", body.code);
            }
            bail!("获取播放地址失败（code={}, HTTP {status}）", body.code);
        }
        let data = body
            .data
            .ok_or_else(|| anyhow!("获取播放地址失败：响应缺少 data"))?;
        // The tier lists are the whole truth about what the video offers: the
        // account's `dash.video[]` may be a strict subset (大会员 tiers are
        // dropped for a non-VIP account). Logged verbatim so a QA run can tell
        // "the video does not have 4K" from "this account may not play 4K".
        crate::debug_log(&format!(
            "playurl tiers accept_quality={:?} accept_description={:?} support_formats=[{}]",
            data.accept_quality,
            data.accept_description,
            data.support_formats
                .iter()
                .map(|format| format!(
                    "q={} new={} display={} codecs={}",
                    format.quality,
                    format.new_description,
                    format.display_desc,
                    format
                        .codecs
                        .as_deref()
                        .unwrap_or_default()
                        .join("|")
                ))
                .collect::<Vec<_>>()
                .join(",")
        ));
        let tiers = {
            // The response only names tiers this account can reach; when it names
            // nothing at all, the upload's own resolution is the remaining
            // evidence. `video_view` usually ran first and left it cached, so
            // this costs no request on the normal open path.
            let advertised = !data.accept_quality.is_empty() || !data.support_formats.is_empty();
            let mut native_height = native_height_for(bvid).unwrap_or(0);
            if !advertised && native_height == 0 {
                native_height = self
                    .video_view(bvid)
                    .await
                    .map(|view| view.height)
                    .unwrap_or(0);
            }
            build_quality_tiers(&data, native_height)
        };
        let info =
            build_play_info(data).ok_or_else(|| anyhow!("获取播放地址失败：未找到可用媒体流"))?;
        // Remember the full tier list for the 画质 menu: the playable stream
        // rows come from `info.qualities`, the locked 大会员 rows from this.
        if tiers_qa_bvid().as_deref() == Some(bvid) {
            log_tier_table(bvid, cid, &tiers);
        }
        remember_quality_tiers(bvid, cid, tiers);
        // Diagnostic only: every candidate's `qn`/`codecid`/`bandwidth`, so the
        // auto selection (smallest stream) can be checked against the others.
        crate::debug_log(&format!(
            "playurl tracks n={} list={}",
            info.video_tracks.len(),
            info.video_tracks
                .iter()
                .map(|track| format!("{}/{}/{}", track.id, track.codecid, track.bandwidth))
                .collect::<Vec<_>>()
                .join(",")
        ));
        crate::debug_log(&format!(
            "playurl qualities n={} fnval={} list={}",
            info.qualities.len(),
            quality_fnval(),
            info.qualities
                .iter()
                .map(|quality| {
                    format!(
                        "qn={} codec={} cid={} {}x{} {:.2}fps {}bps {} hdr={} dv={} 8k={} url={} backups={}",
                        quality.qn,
                        quality.codec,
                        quality.codecid,
                        quality.width,
                        quality.height,
                        quality.fps,
                        quality.bandwidth_bps,
                        quality.label,
                        quality.hdr,
                        quality.dolby_vision,
                        quality.eight_k,
                        quality.url.len(),
                        quality.backup_urls.len()
                    )
                })
                .collect::<Vec<_>>()
                .join(",")
        ));
        crate::debug_log(&format!(
            "playurl audio n={} list={}",
            info.audio_tracks.len(),
            info.audio_tracks
                .iter()
                .map(|track| format!(
                    "{}/{}/vip={}/dolby={}/hires={}",
                    track.id, track.bandwidth, track.vip, track.dolby, track.hi_res
                ))
                .collect::<Vec<_>>()
                .join(",")
        ));
        if let Ok(mut cache) = self.sources.playurl.lock() {
            if cache.len() >= SOURCE_CACHE_MAX {
                cache.clear();
            }
            cache.insert(cache_key, (Instant::now(), info.clone()));
        }
        Ok(info)
    }

    /// A low-quality progressive MP4 for the feed's hover preview. The preview
    /// is muted, never reports history and never writes local watch progress;
    /// it only needs a URL an HTML5 video can stream without MSE.
    pub async fn preview_url(&self, bvid: &str, cid: u64) -> Result<PreviewStream> {
        let bvid = bvid.trim();
        if bvid.is_empty() || cid == 0 {
            bail!("预览需要 bvid 和 cid");
        }
        let params = preview_params(bvid, cid);
        let (mut status, mut body) = match self.playurl_request(&params, false).await {
            Ok(result) => result,
            Err(err) => {
                crate::debug_log(&format!("preview playurl wbi failed bvid={bvid} err={err:#}"));
                self.playurl_plain_request(&params).await?
            }
        };
        if body.code != 0 {
            let (plain_status, plain_body) = self.playurl_plain_request(&params).await?;
            if plain_body.code == 0 {
                status = plain_status;
                body = plain_body;
            }
        }
        if body.code != 0 {
            bail!("获取预览地址失败：code={}, HTTP {status}", body.code);
        }
        let data = body
            .data
            .ok_or_else(|| anyhow!("获取预览地址失败：响应缺少 data"))?;
        let url = data
            .durl
            .as_deref()
            .unwrap_or_default()
            .iter()
            .map(|part| part.url.trim())
            .find(|url| !url.is_empty())
            .map(str::to_string)
            .ok_or_else(|| anyhow!("这条视频没有渐进式预览流"))?;
        Ok(PreviewStream {
            url,
            duration_ms: data.timelength,
        })
    }
}

impl Session {
    async fn playurl_request(
        &self,
        params: &[(String, String)],
        force: bool,
    ) -> Result<(u16, PlayUrlResp)> {
        let signed = self.sign(params.to_vec(), force).await?;
        let url = format!("{PLAYURL_URL}?{signed}");
        let resp = self.client.get(&url).send().await?;
        let status = resp.status().as_u16();
        let content_type = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .unwrap_or("?")
            .to_string();
        let text = resp.text().await?;
        crate::net::note_response_bytes(text.len() as u64);
        let cleaned = text.trim_start_matches('\u{feff}').trim();
        match serde_json::from_str::<PlayUrlResp>(cleaned) {
            Ok(body) => Ok((status, body)),
            Err(err) => {
                crate::debug_log(&format!(
                    "playurl parse fail http={status} ct={content_type} len={} starts_json={} err={err}",
                    text.len(),
                    cleaned.starts_with('{')
                ));
                bail!("播放地址响应解析失败（HTTP {status}）")
            }
        }
    }
}

impl Session {
    /// Unsigned `x/player/playurl`. Same params, no WBI signature: the path
    /// that answers for PGC episodes (their `bvid` + `cid` are real archive
    /// ids) when the WBI endpoint risk-controls the request.
    async fn playurl_plain_request(
        &self,
        params: &[(String, String)],
    ) -> Result<(u16, PlayUrlResp)> {
        let resp = self
            .client
            .get(PLAYURL_PLAIN_URL)
            .query(params)
            .send()
            .await?;
        let status = resp.status().as_u16();
        let text = resp.text().await?;
        crate::net::note_response_bytes(text.len() as u64);
        let cleaned = text.trim_start_matches('\u{feff}').trim();
        match serde_json::from_str::<PlayUrlResp>(cleaned) {
            Ok(body) => Ok((status, body)),
            Err(err) => {
                crate::debug_log(&format!(
                    "playurl plain parse fail http={status} len={} err={err}",
                    text.len()
                ));
                bail!("播放地址响应解析失败（HTTP {status}）")
            }
        }
    }

    // -- Danmaku ------------------------------------------------------------
}

impl Session {
    /// Fetch one 6-minute danmaku segment over `client`.
    ///
    /// `seg.so` is the plain-cookie endpoint (no WBI signing) and answers with
    /// raw protobuf, so the body is read as bytes and decoded by the
    /// hand-written reader in [`crate::danmaku`].
    async fn danmaku_segment(
        &self,
        client: &reqwest::Client,
        cid: u64,
        segment_index: u32,
    ) -> Result<Vec<crate::danmaku::Danmaku>> {
        let oid = cid.to_string();
        let index = segment_index.to_string();
        let response = client
            .get(DM_SEG_URL)
            .query(&[
                ("type", "1"),
                ("oid", oid.as_str()),
                ("segment_index", index.as_str()),
            ])
            .send()
            .await?
            .error_for_status()?;
        let bytes = response.bytes().await?;

        // Risk control / logged-out responses answer with a JSON error body
        // instead of protobuf; never decode those, and never log their content.
        if bytes.first() == Some(&b'{') {
            crate::debug_log(&format!(
                "danmaku seg={segment_index} json_body_len={}",
                bytes.len()
            ));
            bail!("弹幕接口返回错误响应");
        }

        Ok(crate::danmaku::decode_segment(&bytes))
    }
}

impl Session {
    /// Fetch every segment covering `duration_secs`, sorted by time.
    ///
    /// Best-effort: three consecutive segment failures stop the scan and
    /// whatever was decoded is returned.
    pub async fn danmaku_all(&self, cid: u64, duration_secs: u64) -> Vec<crate::danmaku::Danmaku> {
        if cid == 0 {
            return Vec::new();
        }
        let segments = (duration_secs.saturating_add(359) / 360).max(1);
        let mut all: Vec<crate::danmaku::Danmaku> = Vec::new();
        let mut consecutive_errors = 0u32;
        let mut index: u32 = 1;
        while (index as u64) <= segments {
            match self.danmaku_segment(&self.client, cid, index).await {
                Ok(list) => {
                    all.extend(list);
                    consecutive_errors = 0;
                }
                Err(err) => {
                    crate::debug_log(&format!("danmaku seg {index} failed: {err:#}"));
                    consecutive_errors += 1;
                    if consecutive_errors >= 3 {
                        break;
                    }
                }
            }
            index += 1;
        }

        all.sort_by_key(|item| item.progress_ms);
        all
    }

    /// Fetch only the 6-minute danmaku segments covering `[start_s, end_s]`,
    /// then keep the lines that actually fall inside the requested window.
    /// Best-effort: a failed segment is logged and skipped.
    pub async fn danmaku_range(
        &self,
        cid: u64,
        start_s: u64,
        end_s: u64,
    ) -> Vec<crate::danmaku::Danmaku> {
        if cid == 0 || end_s <= start_s {
            return Vec::new();
        }
        let first = (start_s / 360 + 1).max(1) as u32;
        let last = ((end_s.saturating_sub(1)) / 360 + 1).max(1) as u32;
        let mut all: Vec<crate::danmaku::Danmaku> = Vec::new();
        for index in first..=last {
            match self.danmaku_segment(&self.client, cid, index).await {
                Ok(list) => all.extend(list),
                Err(err) => {
                    crate::debug_log(&format!(
                        "danmaku range seg={index} start={start_s} failed: {err:#}"
                    ));
                }
            }
        }
        all.retain(|item| {
            let at = item.progress_ms as u64 / 1_000;
            at >= start_s && at <= end_s
        });
        all.sort_by_key(|item| item.progress_ms);
        all
    }
}

impl Session {
    /// Best-effort server-side AI danmaku filter toggle.
    ///
    /// Returns the API `code` verbatim (never an error for a non-zero code) so
    /// the UI can show exactly what the endpoint answered. Requires a live
    /// login: the `bili_jct` cookie supplies `csrf`.
    pub async fn danmaku_ai_config(&self, ai_switch: bool, ai_level: Option<u32>) -> Result<i64> {
        let csrf = self.csrf_cookie()?;
        let mut body = format!(
            "ai_switch={}&csrf={}",
            if ai_switch { 1 } else { 0 },
            encode_component(&csrf),
        );
        if let Some(level) = ai_level {
            body.push_str(&format!("&ai_level={}", level.min(10)));
        }
        let response = self
            .client
            .post(DM_AI_CONFIG_URL)
            .header(CONTENT_TYPE, "application/x-www-form-urlencoded")
            .header(REFERER, "https://www.bilibili.com/")
            .body(body)
            .send()
            .await?;
        let status = response.status().as_u16();
        let text = response.text().await?;
        let resp: CodeResp = serde_json::from_str(text.trim_start_matches('\u{feff}'))
            .map_err(|err| anyhow!("AI 屏蔽响应解析失败（HTTP {status}）：{err}"))?;
        crate::debug_log(&format!(
            "danmaku_ai_config ai_switch={ai_switch} ai_level={ai_level:?} http={status} code={} msg={}",
            resp.code, resp.message
        ));
        Ok(resp.code)
    }
}

impl Session {
    /// The dates (`YYYY-MM-DD`) that carry historical danmaku for `cid`.
    ///
    /// `history/index` requires a `month` (`YYYY-MM`), so the current month and
    /// up to 11 earlier ones are scanned and merged newest-first. A `-400` from
    /// any month aborts with the API code/message. Scanning stops early once at
    /// least one date was found and three consecutive months came back empty.
    pub async fn danmaku_history_dates(&self, cid: u64) -> Result<Vec<String>> {
        let oid = cid.to_string();
        let (mut year, mut month) = current_year_month();
        let mut dates: Vec<String> = Vec::new();
        let mut empty_streak = 0u32;

        for _ in 0..12 {
            let month_text = format!("{year:04}-{month:02}");
            let resp: HistoryIndexResp = self
                .client
                .get(DM_HISTORY_INDEX_URL)
                .query(&[
                    ("type", "1"),
                    ("oid", oid.as_str()),
                    ("month", month_text.as_str()),
                ])
                .send()
                .await?
                .json()
                .await?;
            if resp.code != 0 {
                crate::debug_log(&format!(
                    "dm history/index month={month_text} code={} msg={}",
                    resp.code, resp.message
                ));
                bail!(
                    "获取历史弹幕日期失败（code={}）：{}",
                    resp.code,
                    resp.message
                );
            }
            let found = resp.data.unwrap_or_default();
            if found.is_empty() {
                empty_streak += 1;
                if !dates.is_empty() && empty_streak >= 3 {
                    break;
                }
            } else {
                empty_streak = 0;
                dates.extend(found);
            }
            if month == 1 {
                month = 12;
                year -= 1;
            } else {
                month -= 1;
            }
        }

        dates.sort();
        dates.dedup();
        dates.reverse();
        crate::debug_log(&format!(
            "dm history/index cid={cid} months_scanned dates={}",
            dates.len()
        ));
        Ok(dates)
    }
}

impl Session {
    /// One day's historical danmaku for `cid`.
    ///
    /// The XML endpoint is tried first; when it yields no `<d>` entries (it now
    /// answers a `state=2` "弹幕功能已关闭" placeholder) the protobuf endpoint is
    /// used instead. A hard XML failure also falls back, so one broken endpoint
    /// cannot break the feature.
    pub async fn danmaku_history(&self, cid: u64, date: &str) -> Result<DanmakuHistory> {
        match self.danmaku_history_xml(cid, date).await {
            Ok(items) if !items.is_empty() => {
                crate::debug_log(&format!(
                    "dm history date={date} source=xml items={}",
                    items.len()
                ));
                return Ok(DanmakuHistory {
                    items,
                    source: "xml",
                });
            }
            Ok(_) => {
                crate::debug_log(&format!("dm history date={date} xml_empty -> protobuf"));
            }
            Err(err) => {
                crate::debug_log(&format!(
                    "dm history date={date} xml_err={err:#} -> protobuf"
                ));
            }
        }

        let items = self.danmaku_history_seg(cid, date).await?;
        crate::debug_log(&format!(
            "dm history date={date} source=protobuf items={}",
            items.len()
        ));
        Ok(DanmakuHistory {
            items,
            source: "protobuf",
        })
    }
}

impl Session {
    /// Fetch and parse the XML from `x/v2/dm/history`.
    ///
    /// The server always answers `Content-Encoding: deflate` (raw, which
    /// reqwest's own decoder rejects), so a decompression-disabled client reads
    /// the raw bytes and they are inflated here before parsing.
    async fn danmaku_history_xml(
        &self,
        cid: u64,
        date: &str,
    ) -> Result<Vec<crate::danmaku::Danmaku>> {
        let oid = cid.to_string();
        let response = self
            .raw_client
            .get(DM_HISTORY_URL)
            .query(&[("type", "1"), ("oid", oid.as_str()), ("date", date)])
            .send()
            .await?;
        let status = response.status().as_u16();
        let encoding = response
            .headers()
            .get(CONTENT_ENCODING)
            .and_then(|value| value.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();
        let bytes = response.bytes().await?;
        let body = match encoding.as_str() {
            "" | "identity" => bytes.to_vec(),
            "deflate" => inflate_deflate(&bytes)
                .ok_or_else(|| anyhow!("历史弹幕 deflate 解码失败（HTTP {status}）"))?,
            other => bail!("历史弹幕响应编码不支持：{other}（HTTP {status}）"),
        };

        let text = String::from_utf8_lossy(&body);
        let cleaned = text.trim_start_matches('\u{feff}').trim();
        if cleaned.starts_with('{') {
            let resp: CodeResp = serde_json::from_str(cleaned)
                .map_err(|err| anyhow!("历史弹幕响应解析失败（HTTP {status}）：{err}"))?;
            bail!(
                "获取历史弹幕失败（code={}, HTTP {status}）：{}",
                resp.code,
                resp.message
            );
        }
        Ok(crate::danmaku::parse_history_xml(cleaned))
    }
}

impl Session {
    async fn danmaku_history_seg(
        &self,
        cid: u64,
        date: &str,
    ) -> Result<Vec<crate::danmaku::Danmaku>> {
        let oid = cid.to_string();
        let response = self
            .client
            .get(DM_HISTORY_SEG_URL)
            .query(&[("type", "1"), ("oid", oid.as_str()), ("date", date)])
            .send()
            .await?
            .error_for_status()?;
        let bytes = response.bytes().await?;
        if bytes.first() == Some(&b'{') {
            let text = String::from_utf8_lossy(&bytes);
            let cleaned = text.trim_start_matches('\u{feff}').trim();
            let resp: CodeResp = serde_json::from_str(cleaned)
                .map_err(|err| anyhow!("历史弹幕响应解析失败：{err}"))?;
            bail!("获取历史弹幕失败（code={}）：{}", resp.code, resp.message);
        }
        Ok(crate::danmaku::decode_segment(&bytes))
    }
}

impl Session {
    /// Send one video danmaku. `progress_ms` is the appearance time, `mode` 1
    /// (scroll) / 4 (bottom) / 5 (top), `fontsize` 25 is the API default.
    ///
    /// The request is WBI-signed (`w_rid`/`wts` over `web_location` + `csrf`) and
    /// the `csrf` is repeated in the form body. Returns the API `code` and
    /// `message` verbatim; a non-zero code is not an `Err` because this account
    /// can be risk-controlled on writes.
    pub async fn danmaku_post(
        &self,
        cid: u64,
        bvid: &str,
        msg: &str,
        progress_ms: u64,
        mode: u32,
        fontsize: u32,
        color: u32,
        pool: u32,
    ) -> Result<(i64, String)> {
        let csrf = self.csrf_cookie()?;
        let signed = self
            .sign(
                vec![
                    ("web_location".to_string(), "1315873".to_string()),
                    ("csrf".to_string(), csrf.clone()),
                ],
                false,
            )
            .await?;
        let url = format!("{DM_POST_URL}?{signed}");
        let body = format!(
            "type=1&oid={cid}&bvid={}&msg={}&progress={progress_ms}&mode={mode}&fontsize={fontsize}&color={color}&pool={pool}&csrf={}",
            encode_component(bvid),
            encode_component(msg),
            encode_component(&csrf),
        );
        let referer = format!("https://www.bilibili.com/video/{bvid}");
        self.post_form_code("dm/post", &url, &referer, body).await
    }
}

impl Session {
    /// Report one danmaku. `reason` is the documented report-type code
    /// (1..=12); `content` is only honoured for `reason == 11` (其他).
    pub async fn danmaku_report(
        &self,
        cid: u64,
        dmid: &str,
        reason: u32,
        content: &str,
    ) -> Result<(i64, String)> {
        let csrf = self.csrf_cookie()?;
        let body = format!(
            "cid={cid}&dmid={}&reason={}&content={}&csrf={}",
            encode_component(dmid),
            reason,
            encode_component(content),
            encode_component(&csrf),
        );
        self.post_form_code(
            "dm/report/add",
            DM_REPORT_URL,
            "https://www.bilibili.com/",
            body,
        )
        .await
    }
}

impl Session {
    /// Like (`op = 1`) or un-like (`op = 2`) one danmaku.
    pub async fn danmaku_thumbup(&self, cid: u64, dmid: &str, op: u32) -> Result<(i64, String)> {
        let csrf = self.csrf_cookie()?;
        let op = if op == 2 { 2 } else { 1 };
        let body = format!(
            "dmid={}&oid={cid}&op={op}&platform=web_player&csrf={}",
            encode_component(dmid),
            encode_component(&csrf),
        );
        self.post_form_code(
            "dm/thumbup/add",
            DM_THUMBUP_URL,
            "https://www.bilibili.com/",
            body,
        )
        .await
    }

    // -- WBI signing --------------------------------------------------------
}

const FEED_PAGE_SIZE: usize = 30;
const FEED_SHOWLIST_LIMIT: usize = 240;
const FEED_CLICKLIST_LIMIT: usize = 50;
const FEED_FRESH_HOUR: Duration = Duration::from_secs(60 * 60);
const FEEDBACK_DISLIKE_URL: &str = "https://api.bilibili.com/x/web-interface/feedback/dislike";
const FEEDBACK_DISLIKE_CANCEL_URL: &str =
    "https://api.bilibili.com/x/web-interface/feedback/dislike/cancel";

/// Web homepage recommendation intents, matching the official `fresh_type`
/// values observed in the current laputa-home bundle.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FeedReason {
    /// First request of this account session (`fresh_type=0`).
    Init,
    /// 换一换 (`fresh_type=3`): resets the row cursor but keeps seen history.
    Change,
    /// Infinite-scroll / next page (`fresh_type=4`).
    #[default]
    LoadMore,
    /// Refresh button (`fresh_type=5`): resets rows, keeps seen history.
    Refresh,
}

impl FeedReason {
    pub fn parse(value: &str) -> Self {
        match value.trim().to_ascii_lowercase().as_str() {
            "init" | "first" => FeedReason::Init,
            "change" => FeedReason::Change,
            "refresh" => FeedReason::Refresh,
            _ => FeedReason::LoadMore,
        }
    }

    fn code(self) -> u8 {
        match self {
            FeedReason::Init => 0,
            FeedReason::Change => 3,
            FeedReason::LoadMore => 4,
            FeedReason::Refresh => 5,
        }
    }

    fn uses_refresh_brush(self) -> bool {
        matches!(self, FeedReason::Change | FeedReason::Refresh)
    }

    fn resets_fetch_row(self) -> bool {
        !matches!(self, FeedReason::LoadMore)
    }
}

/// Layout facts the renderer reports with each feed request. Zero/empty values
/// mean "keep the last known value" (helpers such as the watch-plan agent do
/// not render a grid).
#[derive(Clone, Debug, Default)]
pub struct FeedViewport {
    pub columns: usize,
    pub screen: String,
}

impl FeedViewport {
    pub fn new(columns: usize, screen: &str) -> Self {
        FeedViewport {
            columns,
            screen: screen.trim().to_string(),
        }
    }
}

/// Per-account state behind the Web homepage recommendation closed loop.
/// Mirrors the official page's counters and `feedReqCardList`:
/// - `fresh_idx` / `fresh_idx_1h` / `fetch_row` / `brush` advance per request;
/// - every response's cards are appended to a batch-keyed seen list and sent
///   back as `last_showlist=av_n_<aid>,...;av_n_<aid>,...`;
/// - card opens are sent as `last_clicklist=av_<aid>,...` (newest 50);
/// - local negative feedback suppresses cards immediately until undone.
pub(crate) struct FeedSessionState {
    initialized: bool,
    fresh_idx: i64,
    fresh_idx_1h: i64,
    next_fetch_row: i64,
    refresh_brush: i64,
    dropdown_brush: i64,
    last_request_at: Option<Instant>,
    uniq_id: String,
    screen: String,
    columns: usize,
    batches: VecDeque<FeedSeenBatch>,
    seen_ids: usize,
    clicked: VecDeque<String>,
    hidden_video_marks: HashMap<u64, HashSet<u8>>,
    hidden_bvid_marks: HashMap<String, HashSet<u8>>,
    hidden_up_marks: HashMap<i64, HashSet<u8>>,
}

#[derive(Clone, Debug)]
struct FeedSeenBatch {
    report_ids: Vec<String>,
}

#[derive(Clone, Debug)]
struct FeedRequestContext {
    reason: FeedReason,
    fresh_idx: i64,
    fresh_idx_1h: i64,
    brush: i64,
    fetch_row: i64,
}

impl FeedSessionState {
    pub(crate) fn new() -> Self {
        FeedSessionState {
            initialized: false,
            fresh_idx: -1,
            fresh_idx_1h: -1,
            next_fetch_row: 1,
            refresh_brush: -1,
            dropdown_brush: -1,
            last_request_at: None,
            uniq_id: build_uniq_id(),
            screen: "1920-1080".to_string(),
            columns: 4,
            batches: VecDeque::new(),
            seen_ids: 0,
            clicked: VecDeque::new(),
            hidden_video_marks: HashMap::new(),
            hidden_bvid_marks: HashMap::new(),
            hidden_up_marks: HashMap::new(),
        }
    }

    fn apply_viewport(&mut self, viewport: &FeedViewport) {
        if viewport.columns > 0 {
            self.columns = viewport.columns.clamp(1, 8);
        }
        if valid_screen(&viewport.screen) {
            self.screen = viewport.screen.trim().to_string();
        }
    }

    fn prepare_request(&mut self, requested: FeedReason) -> FeedRequestContext {
        let reason = if !self.initialized {
            self.initialized = true;
            FeedReason::Init
        } else if requested == FeedReason::Init {
            // A renderer reload or preload retry reuses the engine session; only
            // the first request of an account session is the Web `Init` sample.
            FeedReason::Refresh
        } else {
            requested
        };
        let now = Instant::now();
        if let Some(previous) = self.last_request_at {
            if now.duration_since(previous) > FEED_FRESH_HOUR {
                self.fresh_idx_1h = 0;
            }
        }
        self.last_request_at = Some(now);
        self.fresh_idx += 1;
        self.fresh_idx_1h += 1;
        if reason.uses_refresh_brush() {
            self.refresh_brush += 1;
        } else {
            self.dropdown_brush += 1;
        }
        let brush = if reason.uses_refresh_brush() {
            self.refresh_brush
        } else {
            self.dropdown_brush
        };
        let fetch_row = if reason.resets_fetch_row() {
            1
        } else {
            self.next_fetch_row.max(1)
        };
        FeedRequestContext {
            reason,
            fresh_idx: self.fresh_idx,
            fresh_idx_1h: self.fresh_idx_1h,
            brush,
            fetch_row,
        }
    }

    fn request_params(&self, context: &FeedRequestContext) -> Vec<(String, String)> {
        vec![
            ("web_location".into(), "1430650".into()),
            (
                "fresh_type".into(),
                context.reason.code().to_string(),
            ),
            ("feed_version".into(), "V8".into()),
            ("homepage_ver".into(), "1".into()),
            ("ps".into(), FEED_PAGE_SIZE.to_string()),
            ("fresh_idx".into(), context.fresh_idx.to_string()),
            ("fresh_idx_1h".into(), context.fresh_idx_1h.to_string()),
            ("brush".into(), context.brush.to_string()),
            ("fetch_row".into(), context.fetch_row.to_string()),
            ("y_num".into(), self.columns.to_string()),
            ("last_y_num".into(), self.columns.to_string()),
            ("screen".into(), self.screen.clone()),
            ("uniq_id".into(), self.uniq_id.clone()),
            ("last_showlist".into(), self.last_showlist()),
            ("last_clicklist".into(), self.last_clicklist()),
        ]
    }

    fn last_showlist(&self) -> String {
        let mut groups: Vec<String> = Vec::with_capacity(self.batches.len());
        for batch in &self.batches {
            if !batch.report_ids.is_empty() {
                groups.push(batch.report_ids.join(","));
            }
        }
        groups.join(";")
    }

    fn last_clicklist(&self) -> String {
        self.clicked
            .iter()
            .cloned()
            .collect::<Vec<_>>()
            .join(",")
    }

    fn record_response(&mut self, context: &FeedRequestContext, raw: &[FeedItem]) {
        let report_ids: Vec<String> = raw.iter().filter_map(feed_report_id).collect();
        if !report_ids.is_empty() {
            self.seen_ids += report_ids.len();
            self.batches.push_back(FeedSeenBatch { report_ids });
            self.trim_showlist();
        }
        let rows = if raw.is_empty() {
            1
        } else {
            raw.len().div_ceil(self.columns).max(1)
        };
        self.next_fetch_row = context.fetch_row + rows as i64;
    }

    fn trim_showlist(&mut self) {
        while self.seen_ids > FEED_SHOWLIST_LIMIT {
            let Some(front) = self.batches.front_mut() else {
                break;
            };
            let excess = self.seen_ids - FEED_SHOWLIST_LIMIT;
            let remove = excess.min(front.report_ids.len());
            front.report_ids.drain(..remove);
            self.seen_ids -= remove;
            if front.report_ids.is_empty() {
                self.batches.pop_front();
            }
        }
    }

    fn mark_clicked(&mut self, aid: u64) {
        if aid == 0 {
            return;
        }
        self.clicked.push_back(format!("av_{aid}"));
        while self.clicked.len() > FEED_CLICKLIST_LIMIT {
            self.clicked.pop_front();
        }
    }

    fn is_suppressed(&self, aid: u64, bvid: &str, owner_mid: i64) -> bool {
        (aid > 0 && self.hidden_video_marks.contains_key(&aid))
            || (!bvid.is_empty() && self.hidden_bvid_marks.contains_key(bvid))
            || (owner_mid > 0 && self.hidden_up_marks.contains_key(&owner_mid))
    }

    fn apply_feedback_local(
        &mut self,
        add: bool,
        reason_id: u8,
        aid: u64,
        bvid: &str,
        owner_mid: i64,
    ) {
        match reason_id {
            1 => {
                if aid > 0 {
                    update_feedback_mark(&mut self.hidden_video_marks, aid, reason_id, add);
                }
                if !bvid.is_empty() {
                    update_feedback_mark(
                        &mut self.hidden_bvid_marks,
                        bvid.to_string(),
                        reason_id,
                        add,
                    );
                }
            }
            4 => {
                if owner_mid > 0 {
                    update_feedback_mark(&mut self.hidden_up_marks, owner_mid, reason_id, add);
                } else if aid > 0 {
                    update_feedback_mark(&mut self.hidden_video_marks, aid, reason_id, add);
                }
            }
            _ => {}
        }
    }
}

fn update_feedback_mark<K: Eq + std::hash::Hash>(
    map: &mut HashMap<K, HashSet<u8>>,
    key: K,
    reason_id: u8,
    add: bool,
) {
    if add {
        map.entry(key).or_default().insert(reason_id);
        return;
    }
    let remove = if let Some(marks) = map.get_mut(&key) {
        marks.remove(&reason_id);
        marks.is_empty()
    } else {
        false
    };
    if remove {
        map.remove(&key);
    }
}

fn feed_report_id(item: &FeedItem) -> Option<String> {
    let goto = item.goto.trim();
    if goto.is_empty() || item.id == 0 {
        return None;
    }
    Some(format!("{goto}_n_{}", item.id))
}

fn valid_screen(screen: &str) -> bool {
    let screen = screen.trim();
    let Some((width, height)) = screen.split_once('-') else {
        return false;
    };
    let width_ok = !width.is_empty()
        && width.len() <= 5
        && width.bytes().all(|b| b.is_ascii_digit())
        && width.parse::<u32>().map(|v| v > 0).unwrap_or(false);
    let height_ok = !height.is_empty()
        && height.len() <= 5
        && height.bytes().all(|b| b.is_ascii_digit())
        && height.parse::<u32>().map(|v| v > 0).unwrap_or(false);
    width_ok && height_ok
}

fn build_uniq_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos() as u64)
        .unwrap_or(0);
    let mut seed = nanos
        ^ ((std::process::id() as u64).rotate_left(27))
        ^ 0xA076_1D64_78BD_642F;
    let value = 1_000_000_000_000_000u64 + splitmix64(&mut seed) % 9_000_000_000_000_000u64;
    value.to_string()
}

/// Result of a homepage feedback action. `ok` means the local filter state is
/// updated; `synced` says whether Bilibili accepted the write. A missing login
/// or network error keeps the local hide and reports `synced=false`.
#[derive(Clone, Debug, Default, Serialize)]
pub struct FeedFeedbackResult {
    pub ok: bool,
    pub synced: bool,
    pub message: String,
}

impl Session {
    async fn feed_page(&self, params: &[(String, String)], force: bool) -> Result<FeedResp> {
        let signed = self.sign(params.to_vec(), force).await?;
        let url = format!("{FEED_URL}?{signed}");
        let response = self.client.get(&url).send().await?;
        crate::debug_log(&format!("feed http={:?}", response.version()));
        let resp: FeedResp = response.json().await?;
        Ok(resp)
    }

    // -- Homepage recommendation feed ---------------------------------------
}

impl Session {
    /// Fetch `wanted` (0 = a normal batch) cards for the homepage refresh /
    /// initial path. The recommendation context is carried in `Session`, so
    /// this and [`Session::homepage_feed_page`] share one `last_showlist`,
    /// `last_clicklist`, row cursor and layout.
    pub async fn homepage_feed_home(
        &self,
        reason: FeedReason,
        wanted: usize,
        viewport: &FeedViewport,
        on_page: &(dyn Fn(u64, u64) + Send + Sync),
    ) -> Result<Vec<FeedVideo>> {
        let started = Instant::now();
        let pages = if wanted > 0 {
            MAX_FEED_PAGES
        } else {
            feed_pages()
        };
        let mut out: Vec<FeedVideo> = Vec::new();
        for page in 0..pages {
            let page_reason = if page == 0 {
                reason
            } else {
                FeedReason::LoadMore
            };
            let (items, raw_count, _) = match self
                .fetch_homepage_batch_page(page_reason, viewport)
                .await
            {
                Ok(result) => result,
                Err(error) if page == 0 => return Err(error),
                Err(error) => {
                    crate::debug_log(&format!("feed page={page} later page failed: {error:#}"));
                    break;
                }
            };
            if raw_count == 0 {
                break;
            }
            out.extend(items);
            on_page(page as u64 + 1, pages as u64);
            if wanted > 0 && out.len() >= wanted {
                break;
            }
        }
        crate::debug_log(&format!(
            "feed home reason={reason:?} wanted={wanted} total_ms={} items={}",
            started.elapsed().as_millis(),
            out.len()
        ));
        Ok(out)
    }

    /// Backwards-compatible batch fetch used by 养鱼 / agent tools. A fresh
    /// session's first call is always the Web `Init` request.
    pub async fn homepage_feed_from(
        &self,
        fresh_idx_start: u64,
        on_page: &(dyn Fn(u64, u64) + Send + Sync),
    ) -> Result<Vec<FeedVideo>> {
        let reason = if fresh_idx_start == 0 {
            FeedReason::Refresh
        } else {
            FeedReason::LoadMore
        };
        self.homepage_feed_home(reason, 0, &FeedViewport::default(), on_page)
            .await
    }

    /// Backwards-compatible count fetch used by 养鱼 / agent tools and the
    /// startup preloader.
    pub async fn homepage_feed_count(
        &self,
        fresh_idx_start: u64,
        wanted: usize,
        on_page: &(dyn Fn(u64, u64) + Send + Sync),
    ) -> Result<Vec<FeedVideo>> {
        let reason = if fresh_idx_start == 0 {
            FeedReason::Refresh
        } else {
            FeedReason::LoadMore
        };
        self.homepage_feed_home(reason, wanted, &FeedViewport::default(), on_page)
            .await
    }

    /// Exactly one homepage recommendation page, continuing the session's
    /// infinite-scroll cursor. Used by the desktop sliding-window feed.
    pub async fn homepage_feed_page(&self, viewport: &FeedViewport) -> Result<HomeFeedPage> {
        let (items, raw_count, next) = self
            .fetch_homepage_batch_page(FeedReason::LoadMore, viewport)
            .await?;
        Ok(HomeFeedPage {
            items,
            next: next.max(1) as u64,
            has_more: raw_count > 0,
        })
    }

    async fn fetch_homepage_batch_page(
        &self,
        requested_reason: FeedReason,
        viewport: &FeedViewport,
    ) -> Result<(Vec<FeedVideo>, usize, i64)> {
        let started = Instant::now();
        self.wbi_keys(false).await?;
        let mut state = self.feed.lock().await;
        state.apply_viewport(viewport);
        let context = state.prepare_request(requested_reason);
        let params = state.request_params(&context);
        let showlist_chars = params
            .iter()
            .find(|(key, _)| key == "last_showlist")
            .map(|(_, value)| value.len())
            .unwrap_or(0);
        let mut resp = self.feed_page(&params, false).await?;
        if resp.code != 0 {
            resp = self.feed_page(&params, true).await?;
        }
        if resp.code != 0 {
            let message = resp.message.trim();
            if message.is_empty() {
                bail!("获取首页推荐失败（code={}）", resp.code);
            }
            bail!("获取首页推荐失败（code={}）：{message}", resp.code);
        }
        let raw = resp.data.map(|data| data.item).unwrap_or_default();
        let raw_count = raw.len();
        state.record_response(&context, &raw);
        let mut items = Vec::new();
        for item in raw {
            if item.goto != "av" {
                continue;
            }
            let (owner, owner_mid) = match item.owner {
                Some(owner) => (owner.name, owner.mid),
                None => (String::new(), 0),
            };
            let bvid = item.bvid;
            let aid = item.id;
            if state.is_suppressed(aid, &bvid, owner_mid) {
                continue;
            }
            items.push(FeedVideo {
                bvid,
                cid: item.cid,
                aid,
                title: item.title,
                pic: item.pic,
                owner,
                owner_mid,
                view: item.stat.map(|stat| stat.view).unwrap_or(0),
                duration: item.duration,
                pub_ts: item.pubdate,
                track_id: item.track_id,
            });
        }
        let next = state.fresh_idx + 1;
        let saw_cards = state.seen_ids;
        drop(state);
        crate::debug_log(&format!(
            "feed page reason={:?} fresh_idx={} fresh_idx_1h={} fetch_row={} brush={} req_ms={} raw={} out={} show_chars={} seen={}",
            context.reason,
            context.fresh_idx,
            context.fresh_idx_1h,
            context.fetch_row,
            context.brush,
            started.elapsed().as_millis(),
            raw_count,
            items.len(),
            showlist_chars,
            saw_cards
        ));
        Ok((items, raw_count, next))
    }

    /// Record a homepage card click in the session's `last_clicklist`.
    pub async fn homepage_feed_click(&self, aid: u64) {
        let mut state = self.feed.lock().await;
        state.mark_clicked(aid);
    }

    /// Submit or undo the official Web "不感兴趣" feedback:
    /// `POST /x/web-interface/feedback/dislike` (or `/cancel`) with Cookie +
    /// CSRF. `reason_id=1` hides this video, `reason_id=4` hides this UP主.
    /// The local suppression is always updated immediately; the returned
    /// `synced` flag tells the renderer whether the server write succeeded.
    /// `action` is `add`, `cancel` (server + local) or `restore` (local only).
    #[allow(clippy::too_many_arguments)]
    pub async fn homepage_feedback(
        &self,
        action: &str,
        reason_id: u32,
        aid: u64,
        goto: &str,
        owner_mid: i64,
        track_id: &str,
        bvid: &str,
    ) -> Result<FeedFeedbackResult> {
        let reason = match reason_id {
            1 | 4 => reason_id as u8,
            _ => bail!("无效的反馈原因"),
        };
        let action = action.trim().to_ascii_lowercase();
        let (local_add, remote_url, label) = match action.as_str() {
            "add" => (true, Some(FEEDBACK_DISLIKE_URL), "feed dislike"),
            "cancel" => (
                false,
                Some(FEEDBACK_DISLIKE_CANCEL_URL),
                "feed dislike cancel",
            ),
            "restore" => (false, None, "feed feedback restore"),
            _ => bail!("无效的反馈操作"),
        };
        let goto = {
            let trimmed = goto.trim();
            if trimmed.is_empty() {
                "av"
            } else {
                trimmed
            }
        };
        if goto.len() > 16 || !goto.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
            bail!("无效的反馈目标类型");
        }
        if aid == 0 && goto == "av" {
            bail!("缺少视频 aid");
        }
        {
            let mut state = self.feed.lock().await;
            state.apply_feedback_local(local_add, reason, aid, bvid, owner_mid);
        }
        let mut result = FeedFeedbackResult {
            ok: true,
            synced: false,
            message: String::new(),
        };
        let Some(url) = remote_url else {
            result.synced = true;
            result.message = "已在本机恢复".to_string();
            return Ok(result);
        };
        let csrf = match self.csrf_cookie() {
            Ok(csrf) => csrf,
            Err(_) => {
                result.message = "未登录，无法同步到 B 站".to_string();
                return Ok(result);
            }
        };
        let body = format!(
            "app_id=100&platform=5&from_spmid=&spmid={}&goto={}&id={aid}&mid={owner_mid}&track_id={}&feedback_page=1&reason_id={reason}&csrf={}",
            encode_component("333.1007.0.0"),
            encode_component(goto),
            encode_component(track_id),
            encode_component(&csrf),
        );
        match self
            .post_form_code(label, url, "https://www.bilibili.com/", body)
            .await
        {
            Ok((0, _)) => {
                result.synced = true;
                result.message = if local_add {
                    "已反馈".to_string()
                } else {
                    "已撤销反馈".to_string()
                };
            }
            Ok((code, message)) => {
                result.message = if message.trim().is_empty() {
                    format!("B站反馈返回 code={code}")
                } else {
                    format!("B站反馈返回 code={code}：{message}")
                };
            }
            Err(error) => {
                result.message = format!("B站反馈请求失败：{error}");
            }
        }
        Ok(result)
    }

    // -- Discovery: 分区 / 排行 / 热搜 / 搜索建议 -------------------------
}

impl Session {
    /// One page of a region's latest videos. `pn` is 1-based; `ps` is the
    /// requested page size (out of range keeps the endpoint's own default).
    ///
    /// The documented `dynamic/region` endpoint currently answers `-404` for
    /// every caller, so `newlist` (identical `archives`/`page` payload) is the
    /// working fallback; both are tried in order.
    pub async fn region_latest(&self, rid: i64, pn: i64, ps: i64) -> Result<CardPage> {
        let pn = pn.max(1);
        let ps = page_size_param(ps).unwrap_or(20);
        let params = [
            ("rid", rid.to_string()),
            ("pn", pn.to_string()),
            ("ps", ps.to_string()),
        ];
        match self.archive_page(REGION_URL, &params).await {
            Ok(page) if !page.items.is_empty() => Ok(page),
            _ => self.archive_page(REGION_NEWLIST_URL, &params).await,
        }
    }
}

impl Session {
    async fn archive_page(&self, url: &str, params: &[(&str, String)]) -> Result<CardPage> {
        let body: ArchiveResp = self.get_query_json(url, params, None).await?;
        if body.code != 0 {
            bail!("获取分区视频失败（code={}）", body.code);
        }
        let data = body.data.unwrap_or_default();
        let page = data.page.as_ref().map(|p| p.num).unwrap_or(1).max(1);
        let size = data.page.as_ref().map(|p| p.size).unwrap_or(0).max(1);
        let items: Vec<VideoCard> = data.archives.into_iter().map(card_from).collect();
        let has_more = size > 1 && items.len() as i64 >= size;
        Ok(CardPage {
            page,
            has_more,
            items,
        })
    }
}

impl Session {
    /// The 全站 (`rid = 0`) or one region's ranking list (single page).
    pub async fn ranking(&self, rid: i64) -> Result<Vec<VideoCard>> {
        let params = [("rid", rid.to_string()), ("type", "all".to_string())];
        let body: RankingResp = self
            .get_query_json(RANKING_URL, &params, Some(RANK_REFERER))
            .await?;
        if body.code != 0 {
            bail!("获取排行榜失败（code={}）", body.code);
        }
        Ok(body
            .data
            .unwrap_or_default()
            .list
            .into_iter()
            .map(card_from)
            .collect())
    }
}

impl Session {
    /// Download and decode an image URL into raw RGBA8 pixels.
    pub async fn fetch_image(&self, url: &str) -> Result<(Vec<u8>, u32, u32)> {
        let bytes = self.get_bytes(url).await?;
        decode_rgba_blocking(bytes).await
    }

    /// Download an image and decode GIF frames when it is animated. Still
    /// images come back as a single frame with `delay_ms == 0`.
    pub async fn fetch_image_frames(&self, url: &str) -> Result<Vec<ImageFrame>> {
        let bytes = self.get_bytes(url).await?;
        crate::bilibili::wbi::decode_frames_blocking(bytes).await
    }

    /// Comment-grid thumbnail: ask the CDN for a 320 px-wide WebP variant,
    /// falling back to the original when the image host rejects the suffix.
    /// This keeps the comment list light; the full-size image is fetched only
    /// when the user opens the viewer page.
    pub async fn fetch_comment_thumb(&self, url: &str) -> Result<(Vec<u8>, u32, u32)> {
        let sized = comment_thumb_url(url);
        if sized != url {
            let bytes = self.get_bytes(&sized).await?;
            return decode_rgba_blocking(bytes).await;
        }
        self.fetch_image(url).await
    }
}

impl Session {
    /// Download and decode an image URL into raw RGBA8 pixels.
    pub async fn fetch_avatar(&self, url: &str) -> Result<(Vec<u8>, u32, u32)> {
        self.fetch_image(url).await
    }
}

impl Session {
    /// Like [`Session::fetch_image`] but requests the CDN's small webp variant
    /// (`@480w_270h_1c.webp`) and falls back to the raw URL when the CDN rejects
    /// the suffix or the variant cannot be decoded. Every attempt's status is
    /// counted for the f216 cover telemetry.
    pub async fn fetch_thumb(&self, url: &str) -> Result<(Vec<u8>, u32, u32)> {
        let started = Instant::now();
        let result = self.fetch_thumb_inner(url).await;
        let ms = started.elapsed().as_millis().min(u64::MAX as u128) as u64;
        THUMB_MS_TOTAL.fetch_add(ms, Ordering::Relaxed);
        THUMB_MS_MAX.fetch_max(ms, Ordering::Relaxed);
        if result.is_ok() {
            THUMB_OK.fetch_add(1, Ordering::Relaxed);
        }
        result
    }
}

impl Session {
    async fn fetch_thumb_inner(&self, url: &str) -> Result<(Vec<u8>, u32, u32)> {
        if url.is_empty() {
            bail!("empty image url");
        }
        if url.contains('@') {
            let (status, bytes) = self.get_bytes_status(url).await;
            match status {
                Some(status) => {
                    thumb_note_status(status);
                }
                None => {
                    THUMB_REQ_NET.fetch_add(1, Ordering::Relaxed);
                }
            }
            let bytes = bytes?;
            return match decode_rgba_blocking(bytes).await {
                Ok(pixels) => Ok(pixels),
                Err(err) => {
                    THUMB_DECODE_FAIL.fetch_add(1, Ordering::Relaxed);
                    Err(err)
                }
            };
        }
        let sized = format!("{url}{THUMB_SUFFIX}");
        let (status, bytes) = self.get_bytes_status(&sized).await;
        match status {
            Some(status) => {
                thumb_note_status(status);
            }
            None => {
                THUMB_REQ_NET.fetch_add(1, Ordering::Relaxed);
            }
        }
        if let Ok(bytes) = bytes {
            if !bytes.is_empty() {
                match decode_rgba_blocking(bytes).await {
                    Ok(pixels) => return Ok(pixels),
                    Err(_) => {
                        THUMB_DECODE_FAIL.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }
        THUMB_FALLBACKS.fetch_add(1, Ordering::Relaxed);
        let (status, bytes) = self.get_bytes_status(url).await;
        match status {
            Some(status) => {
                thumb_note_status(status);
            }
            None => {
                THUMB_REQ_NET.fetch_add(1, Ordering::Relaxed);
            }
        }
        let bytes = bytes?;
        match decode_rgba_blocking(bytes).await {
            Ok(pixels) => Ok(pixels),
            Err(err) => {
                THUMB_DECODE_FAIL.fetch_add(1, Ordering::Relaxed);
                Err(err)
            }
        }
    }
}

fn comment_thumb_url(url: &str) -> String {
    let (base, query) = url.split_once('?').unwrap_or((url, ""));
    if base.contains('@') || base.trim().is_empty() {
        return url.to_string();
    }
    let mut out = format!("{base}@240w.webp");
    if !query.is_empty() {
        out.push('?');
        out.push_str(query);
    }
    out
}

/// `fnval` is a bitmask of the DASH features the client understands. Asking for
/// a feature the account may not use is harmless: the API simply omits those
/// streams, so the mask can always request the full matrix.
const FNVAL_DASH: i64 = 16; // DASH

const FNVAL_HDR: i64 = 64; // HDR

const FNVAL_4K: i64 = 128; // 4K

const FNVAL_DOLBY_AUDIO: i64 = 256; // 杜比全景声

const FNVAL_DOLBY_VISION: i64 = 512; // 杜比视界

const FNVAL_8K: i64 = 1024; // 8K

const FNVAL_AV1: i64 = 2048; // AV1

/// Every documented DASH feature at once (`4048`): DASH + HDR + 4K + Dolby
/// audio + Dolby Vision + 8K + AV1. This is what a PC web client requests, and
/// it makes the response describe every stream the account is entitled to.
pub const FNVAL_ALL: i64 = FNVAL_DASH
    | FNVAL_HDR
    | FNVAL_4K
    | FNVAL_DOLBY_AUDIO
    | FNVAL_DOLBY_VISION
    | FNVAL_8K
    | FNVAL_AV1;

/// `fnval` sent with `playurl`. `BILI_QUALITY_FNVAL=<n>` overrides the mask so
/// the QA hook can compare the returned stream set against an older request
/// (e.g. `16` = DASH only); the default is always [`FNVAL_ALL`].
pub fn quality_fnval() -> i64 {
    std::env::var("BILI_QUALITY_FNVAL")
        .ok()
        .and_then(|value| value.trim().parse::<i64>().ok())
        .filter(|value| (0..=4095).contains(value))
        .unwrap_or(FNVAL_ALL)
}

/// The old progressive-MP4 response (`fnval=1`) at 360P, used only by the
/// feed's hover preview. It deliberately does not ask for DASH: an HTML5
/// video cannot attach to Bilibili's signed DASH segments.
fn preview_params(bvid: &str, cid: u64) -> Vec<(String, String)> {
    vec![
        ("bvid".into(), bvid.to_string()),
        ("cid".into(), cid.to_string()),
        ("qn".into(), "16".into()),
        ("fnval".into(), "1".into()),
        ("fnver".into(), "0".into()),
        ("fourk".into(), "0".into()),
        ("platform".into(), "pc".into()),
        ("otype".into(), "json".into()),
        ("high_quality".into(), "1".into()),
        ("web_location".into(), "1315873".into()),
    ]
}

fn playurl_params(bvid: &str, cid: u64) -> Vec<(String, String)> {
    vec![
        ("bvid".into(), bvid.to_string()),
        ("cid".into(), cid.to_string()),
        ("qn".into(), "80".into()),
        ("fnval".into(), quality_fnval().to_string()),
        ("fnver".into(), "0".into()),
        ("fourk".into(), "1".into()),
        ("platform".into(), "pc".into()),
        ("otype".into(), "json".into()),
        ("high_quality".into(), "1".into()),
        ("web_location".into(), "1315873".into()),
        ("dm_img_list".into(), "[]".into()),
        ("dm_img_str".into(), random_alnum(16, 64)),
        ("dm_cover_img_str".into(), random_alnum(16, 64)),
        (
            "dm_img_inter".into(),
            "{\"ds\":[],\"wh\":[0,0,0],\"of\":[0,0,0]}".into(),
        ),
    ]
}

/// Cheap non-cryptographic random alphanumeric string in `[min, max]` length.
/// Seeded from the wall clock; no `rand` dependency is available.
fn random_alnum(min: usize, max: usize) -> String {
    const CHARS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    let min = min.max(1);
    let max = max.max(min);
    let seed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);

    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let span = max - min + 1;
    let len = min + (splitmix64(&mut state) as usize % span);
    let mut out = String::with_capacity(len);
    for _ in 0..len {
        let index = splitmix64(&mut state) as usize % CHARS.len();
        out.push(CHARS[index] as char);
    }
    out
}

pub(crate) fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Collapse the DASH audio list to one entry per `id`, keeping the highest
/// bitrate for each, and sort high→low so the menu reads 192K…64K.
fn collect_audio_tracks(tracks: &[DashTrack]) -> Vec<AudioTrack> {
    let mut best: Vec<AudioTrack> = Vec::new();
    for track in tracks {
        let urls = track_urls(track);
        if urls.is_empty() {
            continue;
        }
        let url = urls[0].clone();
        match best.iter_mut().find(|entry| entry.id == track.id) {
            Some(entry) => {
                if track.bandwidth > entry.bandwidth {
                    entry.bandwidth = track.bandwidth;
                    entry.url = url;
                    entry.urls = urls;
                }
            }
            None => best.push(AudioTrack {
                id: track.id,
                bandwidth: track.bandwidth,
                url,
                urls,
                vip: false,
                dolby: false,
                hi_res: false,
            }),
        }
    }
    best.sort_by(|left, right| right.bandwidth.cmp(&left.bandwidth));
    best
}

/// Append the premium (大会员) audio streams that live outside `dash.audio[]`:
/// `dash.flac` (Hi-Res, id 30251) and `dash.dolby` (Dolby Atmos, id 30250).
fn append_vip_audio(tracks: &mut Vec<AudioTrack>, dash: &Dash) {
    let flac = dash
        .flac
        .as_ref()
        .and_then(|flac| flac.audio.as_ref())
        .and_then(|audio| audio.first());
    if let Some(track) = flac {
        let urls = track_urls(track);
        if !urls.is_empty() {
            tracks.push(AudioTrack {
                id: if track.id != 0 { track.id } else { 30251 },
                bandwidth: track.bandwidth,
                url: urls[0].clone(),
                urls,
                vip: true,
                dolby: false,
                hi_res: true,
            });
        }
    }

    let dolby = dash
        .dolby
        .as_ref()
        .and_then(|dolby| dolby.audio.as_ref())
        .and_then(|audio| audio.first());
    if let Some(track) = dolby {
        let urls = track_urls(track);
        if !urls.is_empty() {
            tracks.push(AudioTrack {
                id: if track.id != 0 { track.id } else { 30250 },
                bandwidth: track.bandwidth,
                url: urls[0].clone(),
                urls,
                vip: true,
                dolby: true,
                hi_res: false,
            });
        }
    }
}

/// Ordered fetch candidates for a DASH track: the primary base URL first, then
/// every backup mirror, de-duplicated.
fn track_urls(track: &DashTrack) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for candidate in [&track.base_url, &track.base_url_snake] {
        push_unique(&mut out, candidate);
    }
    for candidate in track.backup_url.iter().chain(track.backup_url_snake.iter()) {
        push_unique(&mut out, candidate);
    }
    out
}

fn push_unique(out: &mut Vec<String>, value: &str) {
    if !value.is_empty() && !out.iter().any(|existing| existing == value) {
        out.push(value.to_string());
    }
}

/// Native frame rate of one representation, clamped to a plausible range
/// (`30.0` when the manifest omits it or the value is unusable).
fn track_frame_rate(track: &DashTrack) -> f64 {
    track
        .frame_rate_camel
        .as_ref()
        .or(track.frame_rate_snake.as_ref())
        .map(|value| value.as_f64())
        .filter(|value| *value > 0.0 && *value <= 240.0)
        .unwrap_or(30.0)
}

/// Collapse the DASH video list to one entry per `(qn, codecid)` pair, keeping
/// the highest bitrate for each, and sort `qn` high→low then bitrate high→low
/// so the first entry per quality is the best variant of that quality.
///
/// This is the compact list the player's quality menu consumes; the full,
/// un-collapsed matrix is [`collect_quality_options`].
fn collect_video_tracks(tracks: &[DashTrack]) -> Vec<VideoTrack> {
    let mut best: Vec<VideoTrack> = Vec::new();
    for track in tracks {
        let urls = track_urls(track);
        if urls.is_empty() {
            continue;
        }
        let url = urls[0].clone();
        let frame_rate = track_frame_rate(track);
        match best
            .iter_mut()
            .find(|entry| entry.id == track.id && entry.codecid == track.codecid)
        {
            Some(entry) => {
                if track.bandwidth > entry.bandwidth {
                    entry.bandwidth = track.bandwidth;
                    entry.url = url;
                    entry.urls = urls;
                    entry.frame_rate = frame_rate;
                }
            }
            None => best.push(VideoTrack {
                id: track.id,
                codecid: track.codecid,
                codecs: track.codecs.clone(),
                width: track.width,
                height: track.height,
                bandwidth: track.bandwidth,
                frame_rate,
                url,
                urls,
            }),
        }
    }
    best.sort_by(|left, right| {
        right
            .id
            .cmp(&left.id)
            .then_with(|| right.bandwidth.cmp(&left.bandwidth))
    });
    best
}

/// One entry per raw `dash.video[]` representation, **without** collapsing by
/// `qn`: the same quality legitimately comes back several times (AVC + HEVC +
/// AV1, and more than one bitrate per codec), and every one of those streams is
/// a distinct thing the app can play. Sorted `qn` high→low, then bitrate
/// high→low, so the best variant of each quality sits first.
fn collect_quality_options(tracks: &[DashTrack]) -> Vec<QualityOption> {
    let mut out: Vec<QualityOption> = Vec::new();
    for track in tracks {
        let urls = track_urls(track);
        if urls.is_empty() {
            continue;
        }
        let (hdr, dolby_vision, eight_k) = quality_flags(track.id);
        let url = urls[0].clone();
        let backup_urls = urls.into_iter().skip(1).collect();
        out.push(QualityOption {
            qn: track.id,
            label: qn_label(track.id).to_string(),
            width: track.width,
            height: track.height,
            fps: track_frame_rate(track) as f32,
            codecid: track.codecid,
            codec: codec_label(track.codecid),
            bandwidth_bps: track.bandwidth,
            hdr,
            dolby_vision,
            eight_k,
            url,
            backup_urls,
        });
    }
    out.sort_by(|left, right| {
        right
            .qn
            .cmp(&left.qn)
            .then_with(|| right.bandwidth_bps.cmp(&left.bandwidth_bps))
    });
    out
}

/// The special tiers the API encodes only in the `qn` (there is no per-track
/// boolean in `dash.video[]`): HDR is 125 (真彩) / 129 (Vivid), Dolby Vision is
/// 126, and 8K is 127.
fn quality_flags(qn: i64) -> (bool, bool, bool) {
    (matches!(qn, 125 | 129), qn == 126, qn == 127)
}

/// Quality to start with when nothing better is known: 480P when present,
/// otherwise the lowest available.
///
/// This is only the decoder's last-resort fallback for a `qn` with no stream.
/// The quality a video actually opens on is [`crate::player::initial_quality`]:
/// the stored 默认画质 when it is playable, otherwise `min(highest playable,
/// 1080P)`.
fn default_quality(tracks: &[VideoTrack]) -> i64 {
    tracks
        .iter()
        .find(|track| track.id == 32)
        .or_else(|| tracks.iter().min_by_key(|track| track.id))
        .map(|track| track.id)
        .unwrap_or(0)
}

/// Select every video quality plus one audio URL from a DASH/DURL response.
/// Every quality tier the response advertises or returned, marking the ones
/// this account may not play.
///
/// `accept_quality` / `support_formats` name the video's tiers; `dash.video[]`
/// is the subset the signed-in account may play. A tier with no stream is a
/// locked 大会员 row. Tiers are ordered high→low, the same as the stream rows.
///
/// `native_height` is the upload's own `dimension.height` (`0` when unknown).
/// It is used only when the advertised list stops at what the account may play
/// — see [`possible_tiers`] — so a 1080p upload never gets a 4K/8K row.
fn build_quality_tiers(data: &PlayUrlData, native_height: u32) -> Vec<QualityTier> {
    let video = data
        .dash
        .as_ref()
        .map(|dash| dash.video.as_slice())
        .unwrap_or(&[]);
    let mut played: Vec<i64> = Vec::new();
    let mut fps = 0.0f64;
    for track in video {
        if !played.contains(&track.id) {
            played.push(track.id);
        }
        let rate = track_frame_rate(track);
        if rate > fps && rate < 200.0 {
            fps = rate;
        }
    }
    // The video's own frame rate for tiers whose id does not name one (4K,
    // HDR): the permitted streams are the same source and carry it.
    let observed_fps = if fps > 1.0 { fps } else { 30.0 };
    let fps = observed_fps.round() as u32;

    // Union of what the video advertises and what actually came back: a stream
    // the API did not list (e.g. `100` 智能修复) is still a playable tier.
    let mut qns: Vec<i64> = Vec::new();
    for qn in data
        .accept_quality
        .iter()
        .copied()
        .chain(data.support_formats.iter().map(|format| format.quality))
        .chain(played.iter().copied())
    {
        if qn > 0 && !qns.contains(&qn) {
            qns.push(qn);
        }
    }

    // Nothing advertised is missing from `dash.video[]`, so this response says
    // nothing about a tier the account cannot play. The upload's own resolution
    // is the remaining evidence: derive the tiers such a source can have and
    // mark them locked. Always additive — a derived `qn` that came back stays
    // playable.
    if native_height > 0 && qns.iter().all(|qn| played.contains(qn)) {
        for qn in possible_tiers(native_height, observed_fps) {
            if !qns.contains(&qn) {
                qns.push(qn);
            }
        }
    }

    let mut tiers: Vec<QualityTier> = qns
        .into_iter()
        .map(|qn| QualityTier {
            qn,
            label: tier_label(data, qn),
            detail: tier_detail(qn, fps),
            locked: !played.contains(&qn),
        })
        .collect();
    tiers.sort_by(|left, right| right.qn.cmp(&left.qn));
    tiers
}

/// Tiers a source `native_height` pixels tall can have **beyond** the ones this
/// account was allowed to play, derived only from evidence the API gives:
///
/// * `≥4320` → 8K (`127`); `≥2160` → 4K (`120`).
/// * 1080P+ (`112`) is a ≥4K derivative and only exists for a source that is not
///   already 60 fps; 1080P60 (`116`) needs a ≥50 fps source.
/// * HDR (`125` / `129`) and 杜比视界 (`126`) need a response flag the view API
///   does not carry, so they are never derived.
///
/// Everything returned here is a tier the video could actually have, which is
/// what keeps the 画质 menu from offering 8K on a 1080p upload.
fn possible_tiers(native_height: u32, fps: f64) -> Vec<i64> {
    let mut qns = Vec::new();
    if native_height >= 4320 {
        qns.push(127);
    }
    if native_height >= 2160 {
        qns.push(120);
    }
    let sixty = fps >= 50.0;
    if native_height >= 2160 && !sixty {
        qns.push(112);
    }
    if native_height >= 1080 && sixty {
        qns.push(116);
    }
    qns
}

/// The app-wide label for a tier; an id [`qn_label`] does not know falls back
/// to the API's own description instead of showing `默认`.
fn tier_label(data: &PlayUrlData, qn: i64) -> String {
    let known = qn_label(qn);
    if known != "默认" {
        return known.to_string();
    }
    if let Some(index) = data.accept_quality.iter().position(|id| *id == qn) {
        if let Some(text) = data
            .accept_description
            .get(index)
            .filter(|text| !text.is_empty())
        {
            return text.clone();
        }
    }
    data.support_formats
        .iter()
        .find(|format| format.quality == qn)
        .map(|format| {
            if format.new_description.is_empty() {
                format.display_desc.clone()
            } else {
                format.new_description.clone()
            }
        })
        .filter(|text| !text.is_empty())
        .unwrap_or_else(|| format!("qn {qn}"))
}

/// The expected picture of a tier: `3840×2160 · 30fps`.
///
/// 74/116 are the 60 fps tiers by definition; every other tier runs at the
/// video's own frame rate. A tier with no documented size still gets copy that
/// says why it cannot be picked.
fn tier_detail(qn: i64, video_fps: u32) -> String {
    let size = match qn {
        6 => (320, 240),
        16 => (640, 360),
        32 => (852, 480),
        64 | 74 => (1280, 720),
        80 | 100 | 112 | 116 => (1920, 1080),
        120 | 125 | 126 | 129 => (3840, 2160),
        127 => (7680, 4320),
        _ => return "大会员专享".to_string(),
    };
    let fps = match qn {
        74 | 116 => 60,
        _ => video_fps,
    };
    format!("{}×{} · {}fps", size.0, size.1, fps)
}

fn build_play_info(data: PlayUrlData) -> Option<PlayInfo> {
    let mut video_tracks = Vec::new();
    let mut qualities = Vec::new();
    let mut audio_tracks = Vec::new();
    let mut duration = 0u64;

    if let Some(dash) = data.dash.as_ref() {
        duration = dash.duration;
        video_tracks = collect_video_tracks(&dash.video);
        qualities = collect_quality_options(&dash.video);
        audio_tracks = collect_audio_tracks(&dash.audio);
        append_vip_audio(&mut audio_tracks, dash);
    }

    if duration == 0 {
        duration = data.timelength / 1000;
    }
    if video_tracks.is_empty() {
        if let Some(first) = data.durl.as_deref().and_then(|parts| parts.first()) {
            if !first.url.is_empty() {
                video_tracks.push(VideoTrack {
                    id: 0,
                    codecid: 0,
                    codecs: String::new(),
                    width: 0,
                    height: 0,
                    bandwidth: 0,
                    frame_rate: 30.0,
                    url: first.url.clone(),
                    urls: vec![first.url.clone()],
                });
            }
        }
    }
    if video_tracks.is_empty() {
        return None;
    }
    let default_qn = default_quality(&video_tracks);
    Some(PlayInfo {
        video_tracks,
        qualities,
        default_qn,
        audio_tracks,
        duration,
    })
}

mod cdn_select {
    use super::*;

    // ---------------------------------------------------------------------------
    // CDN classification / probe / selection
    // ---------------------------------------------------------------------------
    //
    // Bilibili answers one play URL plus backups, and the *host* of that URL says
    // far more about throughput than the signature does: the `upsig` parameter
    // covers only the `uparams` query keys, never the hostname, so a URL can be
    // moved to another `*.bilivideo.com` edge without invalidating it.
    //
    // Sources, best → worst:
    //   * **Mirror**  `upos-{sz,hz,bstar}-mirror{provider}.bilivideo.com`
    //                 (ali / cos / hw / bd / cf / 08c …), server-side rewrite edges.
    //   * **UPOS**    `upos-sz-estg…`, object storage: mediocre but usually alive.
    //   * **BCache**  `cn-…bilivideo.{com,cn}`, self-built IDC, varies by region.
    //   * **MCDN**    host contains `mcdn` (P2P), and **IP:Port** / `/v1/resource`
    //                 forms, both worst and not rewritable at all.
    //
    // The `os=` query parameter (`ali`, `cos`, `upos`, `bcache`, `mcdn`) is used as
    // a cross-check for unknown hosts only. Known hosts win on purpose: a rewritten
    // mirror keeps the original `os=` byte-for-byte (that is what keeps the
    // signature valid), so trusting `os=` over the host would make every rewritten
    // mirror look like whatever the original source was.
    //
    // Probing is strictly opt-in (the caller has to call [`Session::pick_fastest`]);
    // there is no background timer here, so nothing competes with the player's first
    // buffer. Probes run sequentially because concurrent probes share one uplink and
    // each would measure a fraction of it.

    /// Which kind of Bilibili CDN serves one media URL.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
    pub enum CdnKind {
        /// `upos-*-mirror*` server-side rewrite edge (best).
        Mirror,
        /// `upos-*` object storage.
        Upos,
        /// `cn-*` self-built IDC cache.
        BCache,
        /// P2P / `mcdn` host (worst).
        Mcdn,
        /// Bare `IP:Port` or `/v1/resource` form (worst, never rewritable).
        IpPort,
        /// Anything else (unknown brand, empty host, …).
        Other,
    }

    impl CdnKind {
        /// Short lowercase label used in `BILI_DEBUG_LOG` lines.
        pub fn label(self) -> &'static str {
            match self {
                CdnKind::Mirror => "mirror",
                CdnKind::Upos => "upos",
                CdnKind::BCache => "bcache",
                CdnKind::Mcdn => "mcdn",
                CdnKind::IpPort => "ip",
                CdnKind::Other => "other",
            }
        }
    }

    /// Lower is better. Mirrors first, the two P2P/IP forms last.
    pub fn cdn_rank(kind: CdnKind) -> u8 {
        match kind {
            CdnKind::Mirror => 0,
            CdnKind::Upos => 1,
            CdnKind::BCache => 2,
            CdnKind::Other => 3,
            CdnKind::Mcdn => 4,
            CdnKind::IpPort => 5,
        }
    }

    /// Split `scheme://authority<rest>` into its three byte-exact parts.
    fn url_scheme_authority_rest(url: &str) -> Option<(&str, &str, &str)> {
        let (scheme, after) = url.split_once("://")?;
        if scheme.is_empty() {
            return None;
        }
        let end = after
            .find(|ch| ch == '/' || ch == '?' || ch == '#')
            .unwrap_or(after.len());
        let (authority, rest) = after.split_at(end);
        if authority.is_empty() {
            return None;
        }
        Some((scheme, authority, rest))
    }

    /// `authority` without `user:pass@`.
    fn url_authority(url: &str) -> Option<&str> {
        url_scheme_authority_rest(url).map(|(_, authority, _)| authority)
    }

    /// Host part of an authority: userinfo and a numeric port removed.
    fn authority_host(authority: &str) -> &str {
        let host_port = match authority.rsplit_once('@') {
            Some((_, rest)) => rest,
            None => authority,
        };
        if let Some(rest) = host_port.strip_prefix('[') {
            // IPv6 literal: `[::1]:443`.
            return match rest.split_once(']') {
                Some((host, _)) => host,
                None => host_port,
            };
        }
        match host_port.rsplit_once(':') {
            Some((host, port))
                if !port.is_empty() && port.bytes().all(|byte| byte.is_ascii_digit()) =>
            {
                host
            }
            _ => host_port,
        }
    }

    /// Lowercased host of `url` (userinfo and port removed), for callers
    /// outside this module that must match a URL to the host a probe measured.
    pub fn url_host(url: &str) -> Option<String> {
        url_authority(url)
            .map(authority_host)
            .filter(|host| !host.is_empty())
            .map(|host| host.to_ascii_lowercase())
    }

    /// Path part of a URL (no query, no fragment); empty when unparseable.
    fn url_path(url: &str) -> &str {
        match url_scheme_authority_rest(url) {
            Some((_, _, rest)) => {
                let end = rest.find(|ch| ch == '?' || ch == '#').unwrap_or(rest.len());
                &rest[..end]
            }
            None => "",
        }
    }

    /// Raw query string without the leading `?` (and without any fragment).
    fn url_query(url: &str) -> Option<&str> {
        let (_, query) = url.split_once('?')?;
        Some(match query.split_once('#') {
            Some((query, _)) => query,
            None => query,
        })
    }

    /// One query parameter by exact key name, undecoded (the keys Bilibili emits
    /// are plain ASCII, so decoding would only add failure modes).
    fn url_query_param<'a>(url: &'a str, name: &str) -> Option<&'a str> {
        for pair in url_query(url)?.split('&') {
            let (key, value) = match pair.split_once('=') {
                Some(parts) => parts,
                None => (pair, ""),
            };
            if key == name {
                return Some(value);
            }
        }
        None
    }

    fn is_ip_literal(host: &str) -> bool {
        !host.is_empty() && host.parse::<std::net::IpAddr>().is_ok()
    }

    /// `upos-(sz|hz|bstar)-mirror([0-9a-z]+)\.(bilivideo\.com|akamaized\.net)`
    fn is_mirror_host(host: &str) -> bool {
        let Some(rest) = host.strip_prefix("upos-") else {
            return false;
        };
        let Some((scope, tail)) = rest.split_once('-') else {
            return false;
        };
        if !matches!(scope, "sz" | "hz" | "bstar") {
            return false;
        }
        let Some(provider) = tail.strip_prefix("mirror") else {
            return false;
        };
        let label = match provider.strip_suffix(".bilivideo.com") {
            Some(label) => label,
            None => match provider.strip_suffix(".akamaized.net") {
                Some(label) => label,
                None => return false,
            },
        };
        !label.is_empty()
            && label
                .bytes()
                .all(|byte| byte.is_ascii_digit() || byte.is_ascii_lowercase())
    }

    /// Classify one media URL by host, with `os=` as a fallback for unknown hosts.
    pub fn classify_cdn(url: &str) -> CdnKind {
        let Some(authority) = url_authority(url) else {
            return CdnKind::Other;
        };
        let host = authority_host(authority).to_ascii_lowercase();
        if host.is_empty() {
            return CdnKind::Other;
        }
        // `IP:Port/v1/resource` is the PCDN form; it cannot be rewritten either.
        if url_path(url).starts_with("/v1/resource") || is_ip_literal(&host) {
            return CdnKind::IpPort;
        }
        if host.contains("mcdn") {
            return CdnKind::Mcdn;
        }
        if is_mirror_host(&host) {
            return CdnKind::Mirror;
        }
        let bilivideo = host.ends_with(".bilivideo.com") || host.ends_with(".bilivideo.cn");
        if bilivideo && host.starts_with("upos-") {
            return CdnKind::Upos;
        }
        if bilivideo && host.starts_with("cn-") {
            return CdnKind::BCache;
        }
        match url_query_param(url, "os").map(str::to_ascii_lowercase) {
            Some(os) if os == "mcdn" => CdnKind::Mcdn,
            Some(os) if os == "bcache" => CdnKind::BCache,
            Some(os)
                if matches!(
                    os.as_str(),
                    "upos" | "ali" | "alib" | "cos" | "cosb" | "hw" | "hwb" | "bd" | "cf"
                ) =>
            {
                CdnKind::Upos
            }
            _ => CdnKind::Other,
        }
    }

    /// Whether the host of `url` may be swapped while keeping the signature valid.
    ///
    /// Only the two PCDN shapes are refused: `IP:Port` hosts and `/v1/resource`
    /// paths, whose query carries a different token scheme.
    pub fn is_rewritable(url: &str) -> bool {
        if url.is_empty() || url_path(url).starts_with("/v1/resource") {
            return false;
        }
        let Some(authority) = url_authority(url) else {
            return false;
        };
        let host = authority_host(authority);
        !host.is_empty() && !is_ip_literal(host)
    }

    /// Replace the host of `url`, leaving path, query and fragment byte-identical.
    ///
    /// `akamaized.net` is refused as a *target*: it needs its own `hdnts` token and
    /// answers 403 for a URL signed for `bilivideo.com`.
    pub fn rewrite_host(url: &str, host: &str) -> Option<String> {
        let host = host.trim();
        if host.is_empty() || host.contains('/') || host.contains("://") || !is_rewritable(url) {
            return None;
        }
        let lower = host.to_ascii_lowercase();
        if lower.ends_with("akamaized.net") {
            return None;
        }
        let (scheme, _, rest) = url_scheme_authority_rest(url)?;
        Some(format!("{scheme}://{host}{rest}"))
    }

    /// Mirror providers seen in Bilibili's own backup lists, most reliable
    /// first. `cf` is last: it answered NXDOMAIN from this region.
    const CDN_MIRROR_PROVIDERS: &[&str] =
        &["ali", "alib", "cos", "cosb", "hw", "hwb", "bd", "08c", "cf"];

    /// Mirror hosts to try when a video's own backups do not fill the probe
    /// slots.
    ///
    /// `sz` edges come before `hz`: on 2026-10-20 every `upos-hz-*` name except
    /// `upos-hz-mirrorakam.akamaized.net` answered NXDOMAIN, so probing those
    /// first would only waste slots on dead names.
    /// `BILI_CDN_HOSTS=host1,host2` replaces the list (QA runs).
    pub fn curated_mirror_hosts() -> Vec<String> {
        if let Ok(value) = std::env::var("BILI_CDN_HOSTS") {
            let hosts: Vec<String> = value
                .split(',')
                .map(|host| host.trim().to_ascii_lowercase())
                .filter(|host| !host.is_empty() && !host.ends_with("akamaized.net"))
                .collect();
            if !hosts.is_empty() {
                return hosts;
            }
        }
        let mut hosts = Vec::with_capacity(CDN_MIRROR_PROVIDERS.len() * 2);
        for scope in ["sz", "hz"] {
            for provider in CDN_MIRROR_PROVIDERS {
                hosts.push(format!("upos-{scope}-mirror{provider}.bilivideo.com"));
            }
        }
        hosts
    }

    /// Discard this much before the measurement window starts (handshake + TCP
    /// slow start).
    const PROBE_WARMUP_BYTES: u64 = 256 * 1024;
    /// …or this much wall time, whichever comes first.
    const PROBE_WARMUP_MS: u64 = 500;
    /// Measurement window length.
    const PROBE_WINDOW: Duration = Duration::from_millis(1200);
    /// Measurement window byte cap.
    const PROBE_MAX_BYTES: u64 = 4 * 1024 * 1024;
    /// Hard per-host timeout (connect + headers + body).
    const PROBE_TIMEOUT: Duration = Duration::from_secs(8);
    /// Hosts probed per selection round.
    const PROBE_MAX_HOSTS: usize = 4;
    /// A measured host is reused for this long, so the next video starts warm.
    const CDN_CACHE_TTL: Duration = Duration::from_secs(10 * 60);
    /// Hosts that failed hard are skipped for this long.
    const CDN_BLACKLIST_TTL: Duration = Duration::from_secs(5 * 60);
    /// Only switch when the winner is at least this much faster (noise guard).
    const CDN_SWITCH_GAIN: f64 = 1.25;

    type CdnCache = std::collections::HashMap<String, (u64, Instant)>;

    static CDN_CACHE: OnceLock<Mutex<CdnCache>> = OnceLock::new();
    static CDN_BLACKLIST: OnceLock<Mutex<std::collections::HashMap<String, Instant>>> =
        OnceLock::new();

    fn cdn_cache_cell() -> &'static Mutex<CdnCache> {
        CDN_CACHE.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
    }

    fn cdn_blacklist_cell() -> &'static Mutex<std::collections::HashMap<String, Instant>> {
        CDN_BLACKLIST.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
    }

    fn cdn_cache_get(host: &str) -> Option<u64> {
        let guard = cdn_cache_cell().lock().ok()?;
        let (bps, at) = guard.get(host)?;
        if at.elapsed() < CDN_CACHE_TTL {
            Some(*bps)
        } else {
            None
        }
    }

    fn cdn_cache_put(host: &str, bps: u64) {
        if let Ok(mut guard) = cdn_cache_cell().lock() {
            guard.retain(|_, (_, at)| at.elapsed() < CDN_CACHE_TTL);
            guard.insert(host.to_string(), (bps, Instant::now()));
        }
    }

    fn cdn_blacklisted(host: &str) -> bool {
        match cdn_blacklist_cell().lock() {
            Ok(guard) => match guard.get(host) {
                Some(at) => at.elapsed() < CDN_BLACKLIST_TTL,
                None => false,
            },
            Err(_) => false,
        }
    }

    fn cdn_blacklist(host: &str) {
        if let Ok(mut guard) = cdn_blacklist_cell().lock() {
            guard.retain(|_, at| at.elapsed() < CDN_BLACKLIST_TTL);
            guard.insert(host.to_string(), Instant::now());
        }
    }

    /// One host's probe outcome.
    #[derive(Clone, Debug, Serialize)]
    pub struct CdnMeasurement {
        pub host: String,
        pub kind: CdnKind,
        /// Sustained bytes/s over the measurement window; `None` on failure.
        pub bps: Option<u64>,
        pub error: Option<String>,
    }

    /// The stream URL the player should use, plus what the probe saw.
    #[derive(Clone, Debug, Serialize)]
    pub struct CdnChoice {
        pub url: String,
        pub host: String,
        pub kind: CdnKind,
        pub measured: Vec<CdnMeasurement>,
        /// The winning bitrate came from the process-wide cache, not this round.
        pub from_cache: bool,
    }

    /// Compact reason for a probe failure. `reqwest::Error`'s own `Display`
    /// embeds the full signed URL, so only the category and the innermost
    /// source (e.g. `dns error: …`) are kept.
    fn describe_req_error(err: &reqwest::Error) -> String {
        let kind = if err.is_timeout() {
            "timeout"
        } else if err.is_connect() {
            "connect"
        } else if err.is_body() {
            "body"
        } else if err.is_decode() {
            "decode"
        } else if err.is_status() {
            "status"
        } else {
            "request"
        };
        let mut detail: Option<String> = None;
        let mut source: Option<&(dyn std::error::Error + 'static)> = std::error::Error::source(err);
        while let Some(current) = source {
            detail = Some(current.to_string());
            source = current.source();
        }
        match detail {
            Some(detail) => format!("{kind}: {detail}"),
            None => kind.to_string(),
        }
    }

    /// Selection policy shared by the full probe and the cache-only fast path.
    ///
    /// Returns `(url, host, kind, gain)` for the source that should replace
    /// `current`, or `None` when the current source stays. Only measurements in
    /// `measured` compete; a host with `bps == None` counts as failed.
    fn decide(
        sources: &[String],
        current: &str,
        measured: &[CdnMeasurement],
    ) -> Option<(String, String, CdnKind, f64)> {
        let current_host = url_host(current).unwrap_or_default();
        let current_kind = classify_cdn(current);

        // A P2P / IP:Port source is only worth taking when the current
        // source is already one of those (or is known dead): otherwise the
        // best measured *non-P2P* host wins even when a mcdn edge probes
        // faster, because PCDN throughput collapses under real playback.
        let allow_p2p =
            cdn_rank(current_kind) >= cdn_rank(CdnKind::Mcdn) || cdn_blacklisted(&current_host);
        let best = measured
            .iter()
            .filter(|item| allow_p2p || cdn_rank(item.kind) < cdn_rank(CdnKind::Mcdn))
            .filter_map(|item| item.bps.map(|bps| (item, bps)))
            .max_by_key(|(_, bps)| *bps);

        let (winner, winner_bps) = best?;
        let winner_host = winner.host.clone();
        if winner_host == current_host {
            return None;
        }
        let mut gain = 1.0f64;
        let current_bps = measured
            .iter()
            .find(|item| item.host == current_host)
            .and_then(|item| item.bps);
        let switch = match current_bps {
            Some(bps) if bps > 0 => {
                gain = winner_bps as f64 / bps as f64;
                gain >= CDN_SWITCH_GAIN
            }
            Some(_) => false,
            // The current source could not be measured: take the proven
            // winner unless it is a worse kind than the current one, or the
            // current host was blacklisted (then any working host beats a
            // known-dead one).
            None => {
                cdn_blacklisted(&current_host) || cdn_rank(winner.kind) <= cdn_rank(current_kind)
            }
        };
        if !switch {
            return None;
        }
        let rewrite_base = sources
            .iter()
            .find(|url| {
                url_authority(url)
                    .map(authority_host)
                    .map(|host| host.eq_ignore_ascii_case(&winner_host))
                    .unwrap_or(false)
            })
            .cloned()
            .unwrap_or_else(|| current.to_string());
        let same_host = url_authority(&rewrite_base)
            .map(authority_host)
            .map(|host| host.eq_ignore_ascii_case(&winner_host))
            .unwrap_or(false);
        let url = if same_host {
            Some(rewrite_base)
        } else {
            rewrite_host(&rewrite_base, &winner_host)
        }?;
        Some((url, winner_host, winner.kind, gain))
    }

    impl Session {
        /// Probe one host with a `Range` request and return sustained bytes/s.
        ///
        /// Warmup (first 256 KiB or 500 ms) is thrown away, then the following
        /// window is timed until 1.2 s or 4 MiB, whichever comes first. `url` must
        /// already point at `host`. Hard failures (HTTP error, timeout, connect
        /// error) blacklist the host for [`CDN_BLACKLIST_TTL`].
        async fn probe_cdn_host(&self, host: &str, url: &str) -> (CdnMeasurement, bool) {
            let kind = classify_cdn(url);
            let failure = |error: String| CdnMeasurement {
                host: host.to_string(),
                kind,
                bps: None,
                error: Some(error),
            };

            if cdn_blacklisted(host) {
                return (failure("blacklisted (5m)".to_string()), false);
            }
            if let Some(bps) = cdn_cache_get(host) {
                return (
                    CdnMeasurement {
                        host: host.to_string(),
                        kind,
                        bps: Some(bps),
                        error: None,
                    },
                    true,
                );
            }

            let range_end = PROBE_MAX_BYTES + PROBE_WARMUP_BYTES - 1;
            let response = self
                .client
                .get(url)
                .header(RANGE, format!("bytes=0-{range_end}"))
                .timeout(PROBE_TIMEOUT)
                .send()
                .await;
            let mut response = match response {
                Ok(response) => response,
                Err(err) => {
                    cdn_blacklist(host);
                    return (failure(describe_req_error(&err)), false);
                }
            };
            let status = response.status();
            if !status.is_success() {
                cdn_blacklist(host);
                return (failure(format!("http {}", status.as_u16())), false);
            }

            let started = Instant::now();
            let warmup_timeout = Duration::from_millis(PROBE_WARMUP_MS);
            let mut warmup_bytes = 0u64;
            let mut warming = true;
            let mut measured_bytes = 0u64;
            let mut measure_start = started;
            let mut read_error: Option<String> = None;

            loop {
                if !warming
                    && (measured_bytes >= PROBE_MAX_BYTES
                        || measure_start.elapsed() >= PROBE_WINDOW)
                {
                    break;
                }
                if started.elapsed() >= PROBE_TIMEOUT {
                    read_error = Some("timeout".to_string());
                    break;
                }
                match response.chunk().await {
                    Ok(Some(chunk)) => {
                        let len = chunk.len() as u64;
                        if warming {
                            warmup_bytes += len;
                            if warmup_bytes >= PROBE_WARMUP_BYTES
                                || started.elapsed() >= warmup_timeout
                            {
                                warming = false;
                                measure_start = Instant::now();
                                measured_bytes = 0;
                            }
                            continue;
                        }
                        measured_bytes += len;
                    }
                    Ok(None) => break,
                    Err(err) => {
                        read_error = Some(describe_req_error(&err));
                        break;
                    }
                }
            }

            if measured_bytes == 0 {
                // Nothing survived the warmup: a 1-byte 200 answer, an empty body,
                // or a stream that ended during warmup. Not a hard failure.
                let reason = read_error.unwrap_or_else(|| {
                    if warming {
                        "short stream (ended in warmup)".to_string()
                    } else {
                        "no bytes in window".to_string()
                    }
                });
                return (failure(reason), false);
            }

            let seconds = measure_start.elapsed().as_secs_f64().max(0.001);
            let bps = (measured_bytes as f64 / seconds) as u64;
            if bps == 0 {
                return (failure("zero rate".to_string()), false);
            }
            cdn_cache_put(host, bps);
            (
                CdnMeasurement {
                    host: host.to_string(),
                    kind,
                    bps: Some(bps),
                    error: None,
                },
                false,
            )
        }

        /// Pick the fastest usable source for `primary` / `backups`.
        ///
        /// Candidates are ranked by [`cdn_rank`] first (so a non-MCDN source is
        /// preferred even when nothing could be measured), then up to
        /// [`PROBE_MAX_HOSTS`] hosts are probed **sequentially**. The winner is only
        /// used when it is at least [`CDN_SWITCH_GAIN`]× faster than the current
        /// source, and its URL is produced by rewriting the host only, so the
        /// signature stays valid. Measurements are cached per host for
        /// [`CDN_CACHE_TTL`]. Returns the original URL unchanged when every probe
        /// failed.
        pub async fn pick_fastest(&self, primary: &str, backups: &[String]) -> CdnChoice {
            let sources = ranked_sources(primary, backups);
            let Some(current) = sources.first().cloned() else {
                let host = url_authority(primary)
                    .map(authority_host)
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let kind = classify_cdn(primary);
                crate::debug_log(&format!(
                    "cdn pick from={host} kind={} to={host} kind={} gain=1.00 measured=[] cached=false",
                    kind.label(),
                    kind.label()
                ));
                return CdnChoice {
                    url: primary.to_string(),
                    host,
                    kind,
                    measured: Vec::new(),
                    from_cache: false,
                };
            };
            let current_host = url_authority(&current)
                .map(authority_host)
                .unwrap_or("")
                .to_ascii_lowercase();
            let current_kind = classify_cdn(&current);

            let plan = probe_plan(&sources, &current);
            let mut measured: Vec<CdnMeasurement> = Vec::with_capacity(plan.len());
            let mut cached_hosts: Vec<String> = Vec::new();
            for (host, url) in plan {
                let (measurement, from_cache) = self.probe_cdn_host(&host, &url).await;
                if from_cache {
                    cached_hosts.push(host.clone());
                }
                measured.push(measurement);
            }

            let (url, host, kind, gain) = match decide(&sources, &current, &measured) {
                Some(parts) => parts,
                None => (current.clone(), current_host.clone(), current_kind, 1.0),
            };
            let from_cache = cached_hosts.iter().any(|cached| cached == &host);

            let measured_log = measured
                .iter()
                .filter_map(|item| {
                    item.bps
                        .map(|bps| format!("{}:{:.1}", item.host, bps as f64 / 1e6))
                })
                .collect::<Vec<_>>()
                .join(",");
            crate::debug_log(&format!(
                "cdn pick from={} kind={} to={} kind={} gain={gain:.2} measured=[{measured_log}] cached={from_cache}",
                current_host,
                current_kind.label(),
                host,
                kind.label()
            ));

            CdnChoice {
                url,
                host,
                kind,
                measured,
                from_cache,
            }
        }

        /// The choice the process-wide host cache already supports, with **no
        /// network I/O at all**. `None` when no candidate host has a cached
        /// measurement (or the cache only holds failures), which tells the
        /// caller to start on the ranked unmeasured source and probe in the
        /// background instead of blocking the click.
        ///
        /// The decision itself is [`decide`], the same policy [`Session::pick_fastest`]
        /// applies, so a warm process opens the next video on exactly the host
        /// the full probe would have chosen.
        pub fn cached_choice(&self, primary: &str, backups: &[String]) -> Option<CdnChoice> {
            let sources = ranked_sources(primary, backups);
            let current = sources.first()?;
            let current_host = url_host(current).unwrap_or_default();
            let current_kind = classify_cdn(current);
            let mut measured: Vec<CdnMeasurement> = Vec::new();
            for (host, url) in probe_plan(&sources, current) {
                let kind = classify_cdn(&url);
                if cdn_blacklisted(&host) {
                    measured.push(CdnMeasurement {
                        host,
                        kind,
                        bps: None,
                        error: Some("blacklisted (5m)".to_string()),
                    });
                } else if let Some(bps) = cdn_cache_get(&host) {
                    measured.push(CdnMeasurement {
                        host,
                        kind,
                        bps: Some(bps),
                        error: None,
                    });
                }
            }
            if !measured.iter().any(|item| item.bps.is_some()) {
                return None;
            }
            let (url, host, kind, _) = match decide(&sources, current, &measured) {
                Some(parts) => parts,
                None => (current.clone(), current_host, current_kind, 1.0),
            };
            let from_cache = measured
                .iter()
                .any(|item| item.host == host && item.bps.is_some());
            Some(CdnChoice {
                url,
                host,
                kind,
                measured,
                from_cache,
            })
        }

        /// QA hook for `BILI_CDN_TEST=<bvid>`: fetch playurl for `bvid`, classify
        /// the primary URL and every backup, probe the selection candidates, then
        /// cheaply status-probe the curated mirror list so dead hosts show up.
        ///
        /// Everything is written through `crate::debug_log` (`BILI_DEBUG_LOG`) and
        /// also returned as one text block. Intended to be called once from startup
        /// when [`cdn_qa_bvid`] is `Some`.
        pub async fn cdn_selftest(&self, bvid: &str) -> Result<String> {
            let detail = self.video_view(bvid).await?;
            let cid = if detail.cid > 0 {
                detail.cid as u64
            } else {
                detail
                    .pages
                    .first()
                    .map(|page| page.cid as u64)
                    .unwrap_or(0)
            };
            if cid == 0 {
                bail!("CDN QA: {bvid} 没有可用 cid");
            }
            let info = self.playurl(bvid, cid).await?;
            // Probe the richest stream: a 480P segment can end before the window,
            // which would report a burst rate instead of sustained throughput.
            let track = info
                .video_tracks
                .iter()
                .max_by_key(|track| track.bandwidth)
                .ok_or_else(|| anyhow!("CDN QA: 没有视频轨道"))?;

            let mut report = Vec::new();
            report.push(format!(
                "cdn qa bvid={bvid} cid={cid} qn={} track_urls={}",
                track.id,
                track.urls.len()
            ));
            for (index, url) in track.urls.iter().enumerate() {
                let kind = classify_cdn(url);
                let host = url_authority(url)
                    .map(authority_host)
                    .unwrap_or("")
                    .to_ascii_lowercase();
                report.push(format!(
                    "cdn qa cand #{index} host={host} kind={} rank={} rewritable={}",
                    kind.label(),
                    cdn_rank(kind),
                    is_rewritable(url)
                ));
            }

            let primary = track.urls.first().cloned().unwrap_or_default();
            let backups: Vec<String> = track.urls.iter().skip(1).cloned().collect();
            let choice = self.pick_fastest(&primary, &backups).await;
            for item in &choice.measured {
                let rate = match item.bps {
                    Some(bps) => format!("{:.2} mbps", bps as f64 / 1e6),
                    None => item
                        .error
                        .clone()
                        .unwrap_or_else(|| "no measurement".to_string()),
                };
                report.push(format!(
                    "cdn qa probe host={} kind={} result={rate}",
                    item.host,
                    item.kind.label()
                ));
            }
            let from_source = track.urls.iter().any(|url| url == &choice.url);
            report.push(format!(
                "cdn qa pick host={} kind={} from_cache={} url_from_sources={from_source}",
                choice.host,
                choice.kind.label(),
                choice.from_cache,
            ));

            // Second call in the same process must reuse the host cache, which
            // is what makes the *next* video start with the winner instead of
            // paying for the probe again.
            let started = Instant::now();
            let recap = self.pick_fastest(&primary, &backups).await;
            report.push(format!(
                "cdn qa recap host={} cached={} same={} ms={}",
                recap.host,
                recap.from_cache,
                recap.host == choice.host,
                started.elapsed().as_millis()
            ));

            // Cheap curated sweep: `bytes=0-0` only proves 200 vs 403/dead.
            let only_hosts: std::collections::HashSet<&str> = choice
                .measured
                .iter()
                .map(|item| item.host.as_str())
                .collect();
            for host in curated_mirror_hosts() {
                if only_hosts.contains(host.as_str()) {
                    continue;
                }
                let Some(url) = rewrite_host(&primary, &host) else {
                    report.push(format!("cdn qa curated host={host} skipped=not-rewritable"));
                    continue;
                };
                let result = self
                    .client
                    .get(&url)
                    .header(RANGE, "bytes=0-0")
                    .timeout(Duration::from_secs(4))
                    .send()
                    .await;
                match result {
                    Ok(response) => {
                        let status = response.status().as_u16();
                        if response.status().is_success() {
                            report
                                .push(format!("cdn qa curated host={host} status={status} alive"));
                        } else {
                            report.push(format!("cdn qa curated host={host} status={status} dead"));
                        }
                    }
                    Err(err) => report.push(format!(
                        "cdn qa curated host={host} error={}",
                        describe_req_error(&err)
                    )),
                }
            }

            for line in &report {
                crate::debug_log(line);
            }
            Ok(report.join("\n"))
        }
    }

    /// `BILI_CDN_TEST=<bvid>` for the QA hook.
    pub fn cdn_qa_bvid() -> Option<String> {
        std::env::var("BILI_CDN_TEST")
            .ok()
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty())
    }

    /// Rewritable sources, best kind first (stable within one kind).
    fn ranked_sources(primary: &str, backups: &[String]) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for url in std::iter::once(primary).chain(backups.iter().map(String::as_str)) {
            if url.is_empty() || !is_rewritable(url) {
                continue;
            }
            push_unique(&mut out, url);
        }
        out.sort_by_key(|url| cdn_rank(classify_cdn(url)));
        out
    }

    /// Up to [`PROBE_MAX_HOSTS`] `(host, url)` pairs: the video's own sources first,
    /// then curated mirrors rewritten from the best source.
    fn probe_plan(sources: &[String], base: &str) -> Vec<(String, String)> {
        let mut plan: Vec<(String, String)> = Vec::with_capacity(PROBE_MAX_HOSTS);
        let mut seen: Vec<String> = Vec::new();
        for url in sources {
            if plan.len() >= PROBE_MAX_HOSTS {
                break;
            }
            let Some(host) = url_authority(url).map(authority_host) else {
                continue;
            };
            let host = host.to_ascii_lowercase();
            if seen.contains(&host) {
                continue;
            }
            seen.push(host.clone());
            plan.push((host, url.clone()));
        }
        if plan.len() < PROBE_MAX_HOSTS {
            for host in curated_mirror_hosts() {
                if plan.len() >= PROBE_MAX_HOSTS {
                    break;
                }
                if seen.contains(&host) {
                    continue;
                }
                let Some(url) = rewrite_host(base, &host) else {
                    continue;
                };
                seen.push(host.clone());
                plan.push((host, url));
            }
        }
        plan
    }
}

pub use self::cdn_select::*;

// ---------------------------------------------------------------------------
// Quality QA hook
// ---------------------------------------------------------------------------

/// `BILI_QUALITY_TEST=<bvid>` for the quality QA hook. `BILI_QUALITY_FNVAL`
/// (see [`quality_fnval`]) optionally overrides the requested `fnval` so two
/// runs can be diffed.
///
/// `BILI_TIERS_TEST=<bvid>` is the narrower hook of the two and names a bvid on
/// its own (see [`tiers_qa_bvid`]): the same selftest runs, and `playurl` logs
/// the resolved tier table.
pub fn quality_qa_bvid() -> Option<String> {
    let from_env = |name: &str| {
        std::env::var(name)
            .ok()
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty())
    };
    from_env("BILI_QUALITY_TEST").or_else(|| from_env("BILI_TIERS_TEST"))
}

/// `BILI_TIERS_TEST=<bvid>`: log the resolved tier table of that video, one row
/// per line, through [`crate::debug_log`].
///
/// Read on the normal `playurl` path, so it needs no hook of its own: the video
/// is fetched by [`Session::quality_selftest`] (which
/// [`quality_qa_bvid`] also drives) or by opening it in the player.
pub fn tiers_qa_bvid() -> Option<String> {
    std::env::var("BILI_TIERS_TEST")
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

/// One `tiers …` line per tier plus a `tiers summary …` line, for
/// `BILI_TIERS_TEST`. The table is exactly the one the 画质 menu reads, so a
/// locked 大会员 row can be told from a tier the video does not have.
fn log_tier_table(bvid: &str, cid: u64, tiers: &[QualityTier]) {
    for tier in tiers {
        crate::debug_log(&format!(
            "tiers bvid={bvid} cid={cid} qn={} label={} locked={} note={} detail={}",
            tier.qn,
            tier.label,
            tier.locked,
            tier.note(),
            tier.detail
        ));
    }
    let locked = tiers.iter().filter(|tier| tier.locked).count();
    crate::debug_log(&format!(
        "tiers summary bvid={bvid} cid={cid} total={} locked={locked}",
        tiers.len()
    ));
}

impl Session {
    /// QA hook for `BILI_QUALITY_TEST=<bvid>`: fetch `playurl` with the current
    /// `fnval` and report every raw DASH stream plus the audio matrix — one
    /// `quality …` line per stream, then a summary line with the distinct `qn`s.
    ///
    /// Run it twice (`BILI_QUALITY_FNVAL=16` vs. the default `4048`) to prove
    /// what the account can actually get. Everything goes through
    /// [`crate::debug_log`] (`BILI_DEBUG_LOG`) and is also returned as one block,
    /// like [`Session::cdn_selftest`].
    pub async fn quality_selftest(&self, bvid: &str) -> Result<String> {
        let detail = self.video_view(bvid).await?;
        let cid = if detail.cid > 0 {
            detail.cid as u64
        } else {
            detail
                .pages
                .first()
                .map(|page| page.cid as u64)
                .unwrap_or(0)
        };
        if cid == 0 {
            bail!("画质 QA: {bvid} 没有可用 cid");
        }
        let info = self.playurl(bvid, cid).await?;
        let mut report = vec![
            format!(
                "quality bvid={bvid} cid={cid} fnval={} streams={} audio={}",
                quality_fnval(),
                info.qualities.len(),
                info.audio_tracks.len()
            ),
            format!(
                "quality view bvid={bvid} width={} height={} pubdate={} cid={}",
                detail.width, detail.height, detail.pubdate, detail.cid
            ),
        ];
        for quality in &info.qualities {
            report.push(format!(
                "quality qn={} label={} {}x{} {:.2}fps codec={}({}) {:.2}Mbps hdr={} dolby={} 8k={}",
                quality.qn,
                quality.label,
                quality.width,
                quality.height,
                quality.fps,
                quality.codec,
                quality.codecid,
                quality.bandwidth_bps as f64 / 1e6,
                quality.hdr,
                quality.dolby_vision,
                quality.eight_k
            ));
        }
        let mut qns: Vec<i64> = Vec::new();
        for quality in &info.qualities {
            if !qns.contains(&quality.qn) {
                qns.push(quality.qn);
            }
        }
        report.push(format!(
            "quality total={} qns={qns:?}",
            info.qualities.len()
        ));

        for audio in &info.audio_tracks {
            report.push(format!(
                "quality audio id={} label={} {:.2}Mbps vip={} dolby={} hi_res={}",
                audio.id,
                audio_label(audio.id, audio.bandwidth),
                audio.bandwidth as f64 / 1e6,
                audio.vip,
                audio.dolby,
                audio.hi_res
            ));
        }
        let mut audio_ids: Vec<i64> = Vec::new();
        for audio in &info.audio_tracks {
            if !audio_ids.contains(&audio.id) {
                audio_ids.push(audio.id);
            }
        }
        report.push(format!(
            "quality audio total={} ids={audio_ids:?}",
            info.audio_tracks.len()
        ));

        // Listing a stream is not the same as being allowed to play it, so probe
        // one byte of the richest stream: a 403 here means the tier is visible
        // but locked for this account.
        if let Some(richest) = info
            .qualities
            .iter()
            .max_by_key(|quality| quality.bandwidth_bps)
        {
            let probe = self
                .client
                .get(&richest.url)
                .header(RANGE, "bytes=0-0")
                .timeout(Duration::from_secs(10))
                .send()
                .await;
            report.push(match probe {
                Ok(response) => format!(
                    "quality probe qn={} codec={} status={} playable={}",
                    richest.qn,
                    richest.codec,
                    response.status().as_u16(),
                    response.status().is_success()
                ),
                Err(err) => format!(
                    "quality probe qn={} codec={} err={err}",
                    richest.qn, richest.codec
                ),
            });
        }

        for line in &report {
            crate::debug_log(line);
        }
        Ok(report.join("\n"))
    }
}

// ---------------------------------------------------------------------------
// 收藏推荐 QA hook
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct FeedVideo {
    pub bvid: String,
    pub cid: u64,
    pub aid: u64,
    pub title: String,
    pub pic: String,
    pub owner: String,
    pub owner_mid: i64,
    /// Exact play count (`stat.view` / arc `play`), unformatted.
    pub view: u64,
    pub duration: u64,
    /// Publish time as a Unix timestamp in seconds; `0` when the payload has
    /// none. The feed, favourites, related and UP主 arc paths all fill it.
    pub pub_ts: i64,
    /// Homepage recommendation attribution token, passed back on feedback.
    pub track_id: String,
}

/// One exact recommendation page: the desktop sliding window appends this
/// block, then releases the oldest block after the viewport has moved past it.
#[derive(Clone, Debug, Default, Serialize)]
pub struct HomeFeedPage {
    pub items: Vec<FeedVideo>,
    /// `fresh_idx` for the next page; monotonic even when a page is empty.
    pub next: u64,
    pub has_more: bool,
}

/// One discovery card (分区 / 排行 item).
#[derive(Clone, Debug, Default, Serialize)]
pub struct VideoCard {
    pub bvid: String,
    pub title: String,
    pub pic: String,
    pub owner: String,
    /// UP主 mid, `0` when the payload omitted the owner block.
    pub owner_mid: i64,
    pub view: u64,
    pub duration: u64,
    /// First part cid and aid, so a discovery card can open the player with the
    /// exact same launch payload as a home-feed card.
    pub cid: u64,
    pub aid: u64,
    /// Publish time in Unix seconds, for the same freshness chip the home
    /// feed cards use.
    pub pub_ts: i64,
}

/// One paged card list plus its pagination state.
#[derive(Clone, Debug, Default, Serialize)]
pub struct CardPage {
    pub page: i64,
    pub has_more: bool,
    pub items: Vec<VideoCard>,
}

/// One trending-search entry.
#[derive(Clone, Debug, Default, Serialize)]
pub struct HotSearch {
    pub keyword: String,
    pub show_name: String,
}

// ---- 番剧 / PGC ------------------------------------------------------------
//
// Everything here is already normalised: URLs are absolute, the 追番/评分
// strings are the site's own text, and `duration_ms` is milliseconds exactly as
// the API reports it. The UI never parses an API payload.

/// One `archive/related` entry. Ads are entries without a `bvid` and/or with
/// `goto != "av"`; the live payload omits `goto` for normal videos.
#[derive(Deserialize)]
pub(crate) struct RelatedItem {
    #[serde(default)]
    bvid: String,
    #[serde(default)]
    cid: u64,
    #[serde(default)]
    aid: i64,
    #[serde(default)]
    title: String,
    #[serde(default, deserialize_with = "de_string_lenient")]
    pic: String,
    #[serde(default)]
    duration: u64,
    /// Publish stamp (Unix seconds); related entries carry it explicitly.
    #[serde(default)]
    pubdate: i64,
    #[serde(default)]
    goto: Option<String>,
    #[serde(default)]
    owner: Option<FeedOwner>,
    #[serde(default)]
    stat: Option<FeedStat>,
}

#[derive(Deserialize)]
struct FeedResp {
    #[serde(default)]
    code: i64,
    #[serde(default)]
    message: String,
    #[serde(default)]
    data: Option<FeedData>,
}

#[derive(Deserialize)]
struct FeedData {
    #[serde(default)]
    item: Vec<FeedItem>,
}

#[derive(Deserialize)]
struct FeedItem {
    #[serde(default)]
    id: u64,
    #[serde(default)]
    bvid: String,
    #[serde(default)]
    cid: u64,
    #[serde(default)]
    goto: String,
    #[serde(default)]
    title: String,
    #[serde(default)]
    pic: String,
    #[serde(default)]
    duration: u64,
    /// Publish stamp (Unix seconds) the feed item carries; `0` when absent.
    #[serde(default)]
    pubdate: i64,
    /// Recommendation attribution token used by the Web feedback endpoint.
    #[serde(default)]
    track_id: String,
    #[serde(default)]
    owner: Option<FeedOwner>,
    #[serde(default)]
    stat: Option<FeedStat>,
}

#[derive(Deserialize)]
struct FeedOwner {
    #[serde(default)]
    mid: i64,
    #[serde(default)]
    name: String,
}

#[derive(Deserialize)]
struct FeedStat {
    #[serde(default)]
    view: u64,
}

/// A progressive MP4 used by the home feed's hover preview.
#[derive(Clone, Debug, Default, Serialize)]
pub struct PreviewStream {
    pub url: String,
    pub duration_ms: u64,
}

/// Resolved media streams for one video.
#[derive(Clone, Debug, Default, Serialize)]
pub struct PlayInfo {
    /// One entry per `(qn, codecid)` pair so 编码偏好 can pick between codecs.
    /// This is the compact list the player's quality menu is built from.
    pub video_tracks: Vec<VideoTrack>,
    /// Every `dash.video[]` representation exactly as returned, one entry per
    /// stream and never collapsed by `qn` (see [`QualityOption`]).
    pub qualities: Vec<QualityOption>,
    /// Quality selected when playback starts.
    pub default_qn: i64,
    /// Every DASH audio track present, sorted high→low by bitrate. Includes the
    /// 大会员 streams when the account may play them (30250 杜比全景声, 30251 无损).
    pub audio_tracks: Vec<AudioTrack>,
    pub duration: u64,
}

/// One raw DASH video representation: a single `dash.video[]` element.
///
/// A `qn` is not unique — 1080P may arrive as AVC, HEVC and AV1, and a codec
/// may arrive at several bitrates — so this list keeps one entry per stream and
/// lets the caller see the whole matrix. [`PlayInfo::video_tracks`] is the
/// collapsed view used for playback selection.
#[derive(Clone, Debug, Serialize)]
pub struct QualityOption {
    /// Quality id, identical to the `qn` request tier (80 = 1080P, 120 = 4K, …).
    pub qn: i64,
    /// Human label for `qn`, e.g. `1080P60`, `4K 超清`, `HDR 真彩`.
    pub label: String,
    pub width: u32,
    pub height: u32,
    pub fps: f32,
    /// 7 = AVC/H.264, 12 = HEVC/H.265, 13 = AV1 (`0` = unknown).
    pub codecid: i64,
    /// [`codec_label`] for `codecid`.
    pub codec: &'static str,
    /// Declared bitrate in bit/s (`bandwidth` from the manifest).
    pub bandwidth_bps: u64,
    /// `qn` 125 / 129: HDR (真彩 / Vivid), HEVC only.
    pub hdr: bool,
    /// `qn` 126: 杜比视界, HEVC only.
    pub dolby_vision: bool,
    /// `qn` 127: 8K, no AVC variant exists.
    pub eight_k: bool,
    /// Primary media URL.
    pub url: String,
    /// Backup mirrors, in manifest order.
    pub backup_urls: Vec<String>,
}

/// One selectable DASH video representation: `qn`, codec, resolution and URL.
#[derive(Clone, Debug, Serialize)]
pub struct VideoTrack {
    pub id: i64,
    /// 7 = AVC/H.264, 12 = HEVC/H.265, 13 = AV1 (`0` = unknown).
    pub codecid: i64,
    pub codecs: String,
    pub width: u32,
    pub height: u32,
    pub bandwidth: u64,
    /// Native frame rate from the DASH manifest (`30.0` when omitted).
    pub frame_rate: f64,
    /// Primary media URL (the first entry of [`VideoTrack::urls`]).
    pub url: String,
    /// Every fetch candidate for this representation: the primary base URL
    /// first, then each backup mirror. Used by the offline downloader to fall
    /// back to another CDN edge.
    pub urls: Vec<String>,
}

/// One selectable DASH audio track: its `id`, bitrate and resolved URL.
#[derive(Clone, Debug, Serialize)]
pub struct AudioTrack {
    pub id: i64,
    pub bandwidth: u64,
    /// Primary media URL (the first entry of [`AudioTrack::urls`]).
    pub url: String,
    /// Every fetch candidate: the primary base URL first, then each backup.
    pub urls: Vec<String>,
    /// 大会员-only stream (Hi-Res 无损 / 杜比全景声).
    pub vip: bool,
    /// `30250`: 杜比全景声 (`dash.dolby.audio[]`).
    pub dolby: bool,
    /// `30251`: Hi-Res 无损 (`dash.flac.audio`).
    pub hi_res: bool,
}

/// Human label for an audio track, e.g. `192K (30280)`.
pub fn audio_label(id: i64, bandwidth: u64) -> String {
    let base = match id {
        30216 => "64K".to_string(),
        30232 => "132K".to_string(),
        30280 => "192K".to_string(),
        30250 => "杜比全景声".to_string(),
        30251 => "无损".to_string(),
        _ => format!("{}K", bandwidth / 1000),
    };
    format!("{base} ({id})")
}

/// Whether a `qn` is a 大会员-only quality tier.
pub fn is_vip_quality(qn: i64) -> bool {
    matches!(qn, 112 | 116 | 120 | 125 | 126 | 127 | 129)
}

/// Human label for a `qn` quality id, covering every tier the API documents:
/// 6 240P, 16 360P, 32 480P, 64 720P, 74 720P60, 80 1080P, 100 智能修复,
/// 112 1080P+ 高码率, 116 1080P60, 120 4K, 125 HDR, 126 杜比视界, 127 8K,
/// 129 HDR Vivid.
///
/// Pure and allocation-free, so the QA hook and the unit tests can call it for
/// every tier; an unknown id falls back to `默认`, the API's "let the server
/// pick" tier.
pub fn qn_label(qn: i64) -> &'static str {
    match qn {
        6 => "240P",
        16 => "360P",
        32 => "480P",
        64 => "720P",
        74 => "720P60",
        80 => "1080P",
        100 => "智能修复",
        112 => "1080P+",
        116 => "1080P60",
        120 => "4K 超清",
        125 => "HDR 真彩",
        126 => "杜比视界",
        127 => "8K 超清",
        129 => "HDR Vivid",
        _ => "默认",
    }
}

/// Owned label for a `qn`, kept for the existing call sites.
pub fn quality_label(qn: i64) -> String {
    qn_label(qn).to_string()
}

/// One quality tier the video advertises in `accept_quality` /
/// `support_formats`, whether or not the signed-in account may play it.
///
/// For a non-VIP account the lists still name every tier the upload has (4K,
/// 1080P60, HDR, 8K …); `dash.video[]` is the strict subset the account may
/// actually play. `locked` is that difference: no stream came back at this
/// `qn`, so the row is a 大会员 upsell, not a playable stream.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct QualityTier {
    /// Tier id (`116` 1080P60, `120` 4K, `125` HDR, `127` 8K, …).
    pub qn: i64,
    /// The app-wide label for the tier (`1080P60`, `4K 超清`, …).
    pub label: String,
    /// Expected picture, formatted for the menu: `3840×2160 · 30fps`.
    pub detail: String,
    /// No `dash.video[]` stream was returned at this `qn` for this account.
    pub locked: bool,
}

impl QualityTier {
    /// The menu copy a locked row carries: `需要大会员` for a VIP tier this
    /// account may not play, empty for a playable row and for a locked tier
    /// that is not a 大会员 one.
    ///
    /// Derived from `qn`/`locked` instead of stored, so the two can never
    /// disagree.
    pub fn note(&self) -> &'static str {
        if self.locked && is_vip_quality(self.qn) {
            "需要大会员"
        } else {
            ""
        }
    }
}

/// The upload's native picture height (`dimension.height` of
/// `x/web-interface/view`) for the last few videos, keyed by `bvid`.
///
/// `playurl` reports what this account may play, never the source resolution,
/// so the tier fallback ([`possible_tiers`]) needs the value `video_view`
/// already fetched when the video was opened. Bounded and only a hint: a miss
/// (`None`) means "unknown", never "0 pixels".
static NATIVE_SIZE_CACHE: Mutex<Vec<(String, u32)>> = Mutex::new(Vec::new());

const NATIVE_SIZE_CACHE_MAX: usize = 64;

fn remember_native_height(bvid: &str, height: u32) {
    if bvid.is_empty() || height == 0 {
        return;
    }
    let Ok(mut cache) = NATIVE_SIZE_CACHE.lock() else {
        return;
    };
    cache.retain(|(cached_bvid, _)| cached_bvid != bvid);
    cache.insert(0, (bvid.to_string(), height));
    cache.truncate(NATIVE_SIZE_CACHE_MAX);
}

fn native_height_for(bvid: &str) -> Option<u32> {
    let cache = NATIVE_SIZE_CACHE.lock().ok()?;
    cache
        .iter()
        .find(|(cached_bvid, _)| cached_bvid == bvid)
        .map(|(_, height)| *height)
}

/// Last few `playurl` tier lists, keyed by the video they belong to.
///
/// The player's catalogue (`PlayInfo::qualities`) only ever holds playable
/// streams, and its structs are the player's contract, so the tier list a
/// non-VIP account cannot play is kept here from the same response that
/// produced the streams. Bounded and keyed by `(bvid, cid)` so several open
/// player windows never read another video's list.
static QUALITY_TIER_CACHE: Mutex<Vec<(String, u64, Vec<QualityTier>)>> = Mutex::new(Vec::new());

const QUALITY_TIER_CACHE_MAX: usize = 16;

fn remember_quality_tiers(bvid: &str, cid: u64, tiers: Vec<QualityTier>) {
    let Ok(mut cache) = QUALITY_TIER_CACHE.lock() else {
        return;
    };
    cache.retain(|(cached_bvid, cached_cid, _)| cached_bvid != bvid || *cached_cid != cid);
    cache.insert(0, (bvid.to_string(), cid, tiers));
    cache.truncate(QUALITY_TIER_CACHE_MAX);
}

/// Drop every cached tier table. Login/logout changes which streams the
/// account may play; without this the 画质 menu could keep an anonymous
/// 480P-only table after the user signs in and still call 720P/1080P locked.
pub fn clear_quality_tiers() {
    if let Ok(mut cache) = QUALITY_TIER_CACHE.lock() {
        cache.clear();
    }
}

/// The tier list `playurl` saw for `bvid`/`cid`, if this process fetched it.
/// `None` (never an invented list) when the video was not opened yet.
pub fn quality_tiers_for(bvid: &str, cid: u64) -> Option<Vec<QualityTier>> {
    let cache = QUALITY_TIER_CACHE.lock().ok()?;
    cache
        .iter()
        .find(|(cached_bvid, cached_cid, _)| cached_bvid == bvid && *cached_cid == cid)
        .map(|(_, _, tiers)| tiers.clone())
}

/// Human label for a DASH `codecid`.
pub fn codec_label(codecid: i64) -> &'static str {
    match codecid {
        7 => "AVC",
        12 => "HEVC",
        13 => "AV1",
        _ => "未知",
    }
}

impl PlayInfo {
    /// The video representation for `qn` honouring `codec_pref` (`0` = any).
    ///
    /// An explicit `codec_pref` picks the highest-bitrate variant of that codec
    /// when one exists. With `codec_pref == 0` (自动) the **lowest-bitrate**
    /// variant is chosen: at the same resolution a smaller stream is less likely
    /// to stall on a slow or bursty link. Falls back to the default quality then
    /// the first track.
    pub fn video_track_for(&self, qn: i64, codec_pref: i64) -> Option<&VideoTrack> {
        self.video_tracks_for_qn(qn, codec_pref)
            .or_else(|| self.video_tracks_for_qn(self.default_qn, codec_pref))
            .or_else(|| self.video_tracks.first())
    }

    fn video_tracks_for_qn(&self, qn: i64, codec_pref: i64) -> Option<&VideoTrack> {
        if codec_pref != 0 {
            if let Some(track) = self
                .video_tracks
                .iter()
                .filter(|track| track.id == qn && track.codecid == codec_pref)
                .max_by_key(|track| track.bandwidth)
            {
                return Some(track);
            }
        }
        // 自动: smallest stream at this quality (fewer stalls at the same
        // resolution). An explicit codec choice above always wins.
        self.video_tracks
            .iter()
            .filter(|track| track.id == qn)
            .min_by_key(|track| track.bandwidth)
    }

    /// URL for the audio track at `index`, falling back to the highest bitrate.
    pub fn audio_url_for(&self, index: usize) -> Option<String> {
        self.audio_tracks
            .get(index)
            .or_else(|| self.audio_tracks.first())
            .map(|track| track.url.clone())
    }

    /// Every fetch candidate (primary then backups) for the audio track at
    /// `index`, falling back to the highest bitrate. Empty when no audio.
    pub fn audio_urls_for(&self, index: usize) -> Vec<String> {
        self.audio_tracks
            .get(index)
            .or_else(|| self.audio_tracks.first())
            .map(|track| {
                if track.urls.is_empty() {
                    vec![track.url.clone()]
                } else {
                    track.urls.clone()
                }
            })
            .unwrap_or_default()
    }
}

/// Bilibili sometimes serialises a list field as explicit `null` for unusual
/// uploads (interactive / vertical / archived sources). `#[serde(default)]`
/// only covers a missing key, so accept null as the same empty list instead of
/// rejecting the whole playurl body.
fn null_as_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de> + Default,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

#[derive(Deserialize)]
struct PlayUrlResp {
    #[serde(default)]
    code: i64,
    #[serde(default)]
    data: Option<PlayUrlData>,
}

#[derive(Deserialize)]
struct PlayUrlData {
    #[serde(default)]
    dash: Option<Dash>,
    /// `null` for DASH-only responses; older `fnval=1` answers carry the MP4
    /// parts here. The feed preview is the only caller that needs them.
    #[serde(default)]
    durl: Option<Vec<Durl>>,
    #[serde(default)]
    timelength: u64,
    /// Every tier the video advertises (`120` 4K, `116` 1080P60, …), in the
    /// API's own order. The signed-in account may not be able to play all of
    /// them; `dash.video[]` is the authoritative list of what it may play.
    #[serde(default, deserialize_with = "null_as_default")]
    accept_quality: Vec<i64>,
    /// Labels parallel to `accept_quality` (`4K 超清`, `1080P 高码率`, …).
    #[serde(default, deserialize_with = "null_as_default")]
    accept_description: Vec<String>,
    /// The same tiers with their marketing copy and codec list.
    #[serde(default, deserialize_with = "null_as_default")]
    support_formats: Vec<SupportFormat>,
}

/// One `support_formats[]` entry: a tier the video offers, not necessarily one
/// this account may play.
#[derive(Clone, Deserialize)]
struct SupportFormat {
    #[serde(default)]
    quality: i64,
    #[serde(default)]
    new_description: String,
    #[serde(default)]
    display_desc: String,
    /// `null` in the progressive-MP4 response (`fnval=1`).
    #[serde(default)]
    codecs: Option<Vec<String>>,
}

#[derive(Deserialize)]
struct Dash {
    #[serde(default)]
    duration: u64,
    #[serde(default, deserialize_with = "null_as_default")]
    video: Vec<DashTrack>,
    #[serde(default, deserialize_with = "null_as_default")]
    audio: Vec<DashTrack>,
    #[serde(default)]
    flac: Option<FlacObject>,
    #[serde(default)]
    dolby: Option<DolbyObject>,
}

/// `dash.flac`: a single Hi-Res (无损) audio object, present only for accounts
/// that may play it.
#[derive(Deserialize)]
struct FlacObject {
    #[serde(default)]
    audio: Option<TrackList>,
}

/// `dash.dolby`: the Dolby Atmos audio object, present only for accounts that
/// may play it.
#[derive(Deserialize)]
struct DolbyObject {
    #[serde(default)]
    audio: Option<TrackList>,
}

/// Bilibili emits some nested track fields as either one object or an array
/// depending on the endpoint; accept both.
#[derive(Deserialize)]
#[serde(untagged)]
enum TrackList {
    One(DashTrack),
    Many(Vec<DashTrack>),
}

impl TrackList {
    fn first(&self) -> Option<&DashTrack> {
        match self {
            TrackList::One(track) => Some(track),
            TrackList::Many(tracks) => tracks.first(),
        }
    }
}

/// One DASH representation. Bilibili emits every media URL under both the
/// camelCase and snake_case key, so each casing is a separate field — a serde
/// `alias` would treat the two present keys as a duplicate.
#[derive(Deserialize)]
struct DashTrack {
    #[serde(default)]
    id: i64,
    #[serde(default)]
    codecid: i64,
    #[serde(default)]
    codecs: String,
    #[serde(default)]
    width: u32,
    #[serde(default)]
    height: u32,
    #[serde(default)]
    bandwidth: u64,
    #[serde(default, rename = "frameRate")]
    frame_rate_camel: Option<NumOrStr>,
    #[serde(default, rename = "frame_rate")]
    frame_rate_snake: Option<NumOrStr>,
    #[serde(default, rename = "baseUrl")]
    base_url: String,
    #[serde(default, rename = "base_url")]
    base_url_snake: String,
    #[serde(default, rename = "backupUrl", deserialize_with = "null_as_default")]
    backup_url: Vec<String>,
    #[serde(default, rename = "backup_url", deserialize_with = "null_as_default")]
    backup_url_snake: Vec<String>,
}

/// Bilibili emits `frameRate` as either a JSON string (`"30.000"`) or a bare
/// number depending on the endpoint; accept both and expose a plain `f64`.
#[derive(Deserialize)]
#[serde(untagged)]
enum NumOrStr {
    Number(f64),
    Text(String),
}

impl NumOrStr {
    fn as_f64(&self) -> f64 {
        match self {
            NumOrStr::Number(value) => *value,
            NumOrStr::Text(text) => text.trim().parse::<f64>().unwrap_or(0.0),
        }
    }
}

#[derive(Deserialize)]
struct Durl {
    #[serde(default)]
    url: String,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct VideoDetail {
    pub bvid: String,
    pub aid: i64,
    pub cid: i64,
    pub title: String,
    /// The upload's own 简介 (`desc`), verbatim. May be empty.
    pub description: String,
    /// Human category (`tname`, e.g. 知识·科学科普); empty when omitted.
    pub typename: String,
    pub pic: String,
    pub duration: u64,
    pub pubdate: i64,
    pub owner_name: String,
    pub owner_mid: i64,
    /// UP主 avatar from the `owner.face` block; empty when omitted.
    pub owner_face: String,
    /// Co-authors of a joint submission (`staff`), primary owner included when
    /// the payload repeats them. Empty for ordinary single-uploader videos.
    pub staff: Vec<VideoStaff>,
    pub stat_view: u64,
    pub stat_danmaku: u64,
    pub stat_like: u64,
    pub stat_coin: u64,
    pub stat_favorite: u64,
    pub stat_reply: u64,
    pub stat_share: u64,
    pub pages: Vec<VideoPart>,
    /// 合集 / 视频列表 (`ugc_season`), `None` when this video has no list.
    pub season: Option<Season>,
    /// Native picture size from `dimension` (`0` when the API omitted it). Used
    /// to derive which tiers a video can possibly offer.
    pub width: u32,
    pub height: u32,
}

/// One co-author listed in a joint submission's `staff` array.
#[derive(Clone, Debug, Default, Serialize)]
pub struct VideoStaff {
    pub mid: i64,
    pub name: String,
    pub face: String,
    /// Role label, e.g. `UP主`, `参演`, `策划`; may be empty.
    pub title: String,
}

/// One 分P of a video.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct VideoPart {
    /// The part's own `cid` (the danmaku/playurl id).
    pub cid: i64,
    /// 1-based page number the payload reports (`P1`, `P2`, ...).
    pub page: i64,
    /// The upload's own part name (`part`); never empty (`P{n}` fallback).
    pub title: String,
    /// Part duration in seconds (`0` when the payload omitted it).
    pub duration: u64,
}

/// 合集 / 视频列表 (`data.ugc_season`). Episodes are grouped in sections;
/// `ep_count` is the site's own total (which may count episodes this parser
/// truncated away).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Season {
    pub title: String,
    /// The site's own total (`ep_count`); the parser may have truncated the
    /// section list, so this can be larger than the episodes kept.
    pub ep_count: u32,
    pub sections: Vec<SeasonSection>,
}

/// One section of a 合集 (`ugc_season.sections[]`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SeasonSection {
    /// The section title is what the header row shows.
    pub title: String,
    pub episodes: Vec<SeasonEpisode>,
}

/// One episode of a 合集. `cid` is what the player switches to; `bvid` is the
/// episode's own video id (older episodes of a 合集 are separate videos).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SeasonEpisode {
    pub bvid: String,
    pub aid: i64,
    pub cid: i64,
    pub title: String,
    pub duration: u64,
}

/// Hard caps for a 合集 payload: the site allows far more, but a season list is
/// a *picker*, not a library, and the player's flat model must stay cheap.
pub(super) const SEASON_MAX_SECTIONS: usize = 20;

pub(super) const SEASON_MAX_EPISODES: usize = 500;

#[derive(Deserialize)]
pub(super) struct OfficialVerify {
    #[serde(default)]
    pub(super) desc: String,
}

/// Turn the parsed `view` payload into the [`VideoDetail`] the rest of the app
/// consumes. Split out so the season/分P rules can be unit-tested against
/// synthetic payloads without any network.
fn detail_from_view(data: ViewData) -> VideoDetail {
    let (owner_name, owner_mid, owner_face) = match data.owner {
        Some(owner) => (owner.name, owner.mid, normalize_url(&owner.face)),
        None => (String::new(), 0, String::new()),
    };
    let staff: Vec<VideoStaff> = data
        .staff
        .into_iter()
        .filter_map(|member| {
            let mid = member.mid;
            let name = member.name.trim().to_string();
            if mid <= 0 || name.is_empty() {
                return None;
            }
            Some(VideoStaff {
                mid,
                name,
                face: normalize_url(&member.face),
                title: member.title.trim().to_string(),
            })
        })
        .collect();
    let stat = data.stat.unwrap_or_default();
    // 分P: every page keeps the payload's own numbering; the title falls back to
    // `P{n}` only when the upload left `part` empty.
    let pages: Vec<VideoPart> = data
        .pages
        .iter()
        .enumerate()
        .map(|(index, page)| {
            let number = if page.page > 0 {
                page.page
            } else {
                index as i64 + 1
            };
            VideoPart {
                cid: page.cid.max(0),
                page: number,
                title: if page.part.is_empty() {
                    format!("P{number}")
                } else {
                    page.part.clone()
                },
                duration: page.duration,
            }
        })
        .collect();
    // 合集 / 视频列表 (ugc_season): `None` when the video has none (or the
    // payload is malformed), so "no list" is a single, explicit state.
    let season = data.ugc_season.as_ref().and_then(parse_season);
    let width = data.dimension.as_ref().map(|size| size.width).unwrap_or(0);
    let height = data.dimension.as_ref().map(|size| size.height).unwrap_or(0);
    VideoDetail {
        bvid: data.bvid,
        aid: data.aid,
        cid: data.cid,
        title: data.title,
        description: data.desc.trim().to_string(),
        typename: data.tname.trim().to_string(),
        pic: normalize_url(&data.pic),
        duration: data.duration,
        pubdate: data.pubdate,
        owner_name,
        owner_mid,
        owner_face,
        staff,
        stat_view: stat.view,
        stat_danmaku: stat.danmaku,
        stat_like: stat.like,
        stat_coin: stat.coin,
        stat_favorite: stat.favorite,
        stat_reply: stat.reply,
        stat_share: stat.share,
        pages,
        season,
        width,
        height,
    }
}

#[derive(Deserialize)]
pub(super) struct ViewResp {
    #[serde(default)]
    pub(super) code: i64,
    #[serde(default)]
    pub(super) message: String,
    #[serde(default)]
    pub(super) data: Option<ViewData>,
}

#[derive(Deserialize)]
pub(super) struct ViewData {
    #[serde(default)]
    bvid: String,
    #[serde(default)]
    pub(super) aid: i64,
    #[serde(default)]
    pub(super) cid: i64,
    #[serde(default)]
    pub(super) title: String,
    #[serde(default, deserialize_with = "de_string_lenient")]
    pub(super) desc: String,
    #[serde(default, deserialize_with = "de_string_lenient")]
    pub(super) pic: String,
    #[serde(default)]
    pub(super) duration: u64,
    #[serde(default)]
    pub(super) pubdate: i64,
    #[serde(default)]
    pub(super) tname: String,
    #[serde(default)]
    pub(super) owner: Option<ViewOwner>,
    /// Joint-submission co-authors. Same shape as the mobile detail payload.
    #[serde(default)]
    pub(super) staff: Vec<ViewStaff>,
    #[serde(default)]
    pub(super) stat: Option<ViewStat>,
    #[serde(default)]
    pages: Vec<ViewPage>,
    /// 合集 / 视频列表. Kept as raw JSON: every list of the payload is parsed
    /// leniently by [`parse_season`], so one wrong field can never fail the
    /// whole video (a missing list is the normal case).
    #[serde(default)]
    ugc_season: Option<serde_json::Value>,
    #[serde(default)]
    dimension: Option<ViewDimension>,
}

#[derive(Deserialize)]
struct ViewDimension {
    #[serde(default)]
    width: u32,
    #[serde(default)]
    height: u32,
}

#[derive(Deserialize)]
pub(super) struct ViewOwner {
    #[serde(default)]
    pub(super) mid: i64,
    #[serde(default)]
    pub(super) name: String,
    #[serde(default, deserialize_with = "de_string_lenient")]
    pub(super) face: String,
}

#[derive(Deserialize, Default)]
pub(super) struct ViewStaff {
    #[serde(default)]
    mid: i64,
    #[serde(default)]
    name: String,
    #[serde(default, deserialize_with = "de_string_lenient")]
    face: String,
    #[serde(default)]
    title: String,
}

#[derive(Deserialize, Default)]
pub(super) struct ViewStat {
    #[serde(default)]
    pub(super) view: u64,
    #[serde(default)]
    pub(super) danmaku: u64,
    #[serde(default)]
    pub(super) like: u64,
    #[serde(default)]
    pub(super) coin: u64,
    #[serde(default)]
    pub(super) favorite: u64,
    #[serde(default)]
    pub(super) reply: u64,
    #[serde(default)]
    pub(super) share: u64,
}

#[derive(Deserialize)]
struct ViewPage {
    #[serde(default)]
    cid: i64,
    /// 1-based part number (`0` when the payload omitted it).
    #[serde(default)]
    page: i64,
    /// The upload's part name.
    #[serde(default, deserialize_with = "de_string_lenient")]
    part: String,
    /// Part duration in seconds.
    #[serde(default)]
    duration: u64,
}

#[derive(Deserialize)]
struct RankingResp {
    #[serde(default)]
    code: i64,
    #[serde(default)]
    data: Option<RankingData>,
}

#[derive(Deserialize, Default)]
struct RankingData {
    #[serde(default)]
    list: Vec<CardItem>,
}

/// Fold one `archive/related` payload into playable feed items. Ads are entries
/// without a `bvid` or with a `goto` other than `av`; the live payload omits
/// `goto` on normal videos, so a missing/empty `goto` is a video, not an ad.
pub(crate) fn related_from(data: Vec<Option<RelatedItem>>) -> Vec<FeedVideo> {
    data.into_iter()
        .flatten()
        .filter(|item| !item.bvid.trim().is_empty())
        .filter(|item| match item.goto.as_deref() {
            None | Some("") | Some("av") => true,
            Some(_) => false,
        })
        .map(|item| {
            let (owner, owner_mid) = match item.owner {
                Some(owner) => (owner.name, owner.mid),
                None => (String::new(), 0),
            };
            FeedVideo {
                bvid: item.bvid,
                cid: item.cid,
                aid: item.aid.max(0) as u64,
                title: item.title,
                pic: normalize_url(&item.pic),
                owner,
                owner_mid,
                view: item.stat.map(|stat| stat.view).unwrap_or(0),
                duration: item.duration,
                pub_ts: item.pubdate,
                track_id: String::new(),
            }
        })
        .collect()
}

pub(crate) fn short_num(value: u64) -> String {
    if value >= 100_000_000 {
        format!("{:.1}亿", value as f64 / 100_000_000.0)
    } else if value >= 10_000 {
        format!("{:.1}万", value as f64 / 10_000.0)
    } else {
        value.to_string()
    }
}

/// Seconds from an arc-list `length` string: `"mm:ss"`, `"h:mm:ss"` or the
/// plain seconds some entries carry. Unparseable input is `0`, never a panic.
pub(crate) fn length_seconds(length: &str) -> u64 {
    let text = length.trim();
    if text.is_empty() {
        return 0;
    }
    let mut total: u64 = 0;
    let mut parts = 0usize;
    for part in text.split(':') {
        let Ok(value) = part.trim().parse::<u64>() else {
            return 0;
        };
        total = total.saturating_mul(60).saturating_add(value);
        parts += 1;
    }
    if parts == 0 {
        0
    } else {
        total
    }
}


