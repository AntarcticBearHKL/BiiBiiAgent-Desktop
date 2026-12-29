//! Keyless web search for the conversational agent.
//!
//! Bing exposes its result page as RSS (`format=rss`) without an API key or
//! account. The request uses a separate client and never carries Bilibili
//! cookies. If Bing returns no rows, DuckDuckGo's HTML endpoints are tried as a
//! fallback; their parser reads both the `html` and `lite` layouts.

use std::sync::OnceLock;
use std::time::Duration;

use anyhow::{anyhow, bail, Result};
use reqwest::Url;
use serde::Serialize;

const BING_ENDPOINT: &str = "https://www.bing.com/search";
const HTML_ENDPOINT: &str = "https://html.duckduckgo.com/html/";
const LITE_ENDPOINT: &str = "https://lite.duckduckgo.com/lite/";
const USER_AGENT: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 \
                          (KHTML, like Gecko) Chrome/124.0 Safari/537.36";

/// One search hit. Kept small enough for a tool message.
#[derive(Clone, Debug, Serialize)]
pub struct WebResult {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

#[derive(Clone, Copy)]
enum Layout {
    BingRss,
    DuckHtml,
    DuckLite,
}

fn client() -> Result<&'static reqwest::Client> {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    if let Some(client) = CLIENT.get() {
        return Ok(client);
    }
    let built = reqwest::Client::builder()
        .timeout(Duration::from_secs(20))
        .connect_timeout(Duration::from_secs(8))
        .user_agent(USER_AGENT)
        .build()?;
    let _ = CLIENT.set(built);
    CLIENT
        .get()
        .ok_or_else(|| anyhow!("web search client unavailable"))
}

/// Search the open web. Bing RSS is tried first; the two DuckDuckGo HTML
/// endpoints are fallbacks when the first returns no parsable rows.
pub async fn search(query: &str, limit: usize) -> Result<Vec<WebResult>> {
    let query = query.trim();
    if query.is_empty() {
        bail!("web_search 需要 query");
    }
    let limit = limit.clamp(1, 10);
    let client = client()?;
    let mut last_error = None;
    for (endpoint, layout) in [
        (BING_ENDPOINT, Layout::BingRss),
        (HTML_ENDPOINT, Layout::DuckHtml),
        (LITE_ENDPOINT, Layout::DuckLite),
    ] {
        let mut url = Url::parse(endpoint)?;
        {
            let mut pairs = url.query_pairs_mut();
            pairs.append_pair("q", query);
            match layout {
                Layout::BingRss => {
                    pairs.append_pair("format", "rss");
                    pairs.append_pair("setlang", "zh-hans");
                }
                Layout::DuckHtml | Layout::DuckLite => {
                    pairs.append_pair("kl", "cn-zh");
                }
            }
        }
        let response = match client
            .get(url)
            .header(
                reqwest::header::ACCEPT_LANGUAGE,
                "zh-CN,zh;q=0.9,en;q=0.8",
            )
            .header(
                reqwest::header::ACCEPT,
                match layout {
                    Layout::BingRss => "application/rss+xml,application/xml,text/xml",
                    Layout::DuckHtml | Layout::DuckLite => "text/html,application/xhtml+xml",
                },
            )
            .send()
            .await
        {
            Ok(response) => response,
            Err(error) => {
                last_error = Some(error.into());
                continue;
            }
        };
        if !response.status().is_success() {
            last_error = Some(anyhow!("搜索接口返回 HTTP {}", response.status()));
            continue;
        }
        let body = response.text().await?;
        let mut results = match layout {
            Layout::BingRss => parse_bing_rss(&body, limit),
            Layout::DuckHtml | Layout::DuckLite => parse_results(&body, limit),
        };
        if !results.is_empty() {
            for row in &mut results {
                row.title = clip_chars(&row.title, 160);
                row.snippet = clip_chars(&row.snippet, 500);
            }
            return Ok(results);
        }
    }
    if let Some(error) = last_error {
        return Err(error);
    }
    Ok(Vec::new())
}

fn clip_chars(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_string();
    }
    let mut out: String = text.chars().take(max).collect();
    out.push('…');
    out
}

/// Parse Bing's RSS output. A missing or malformed item is skipped rather than
/// failing the whole search; the next endpoint still gets a chance.
fn parse_bing_rss(xml: &str, limit: usize) -> Vec<WebResult> {
    let mut results = Vec::new();
    let mut rest = xml;
    while results.len() < limit {
        let Some(start) = rest.find("<item>") else {
            break;
        };
        let after = &rest[start + "<item>".len()..];
        let Some(end) = after.find("</item>") else {
            break;
        };
        let item = &after[..end];
        let title = xml_field(item, "title");
        let url = xml_field(item, "link");
        let snippet = xml_field(item, "description");
        if !title.is_empty() && (url.starts_with("http://") || url.starts_with("https://")) {
            results.push(WebResult {
                title,
                url,
                snippet,
            });
        }
        rest = &after[end + "</item>".len()..];
    }
    results
}

fn xml_field(item: &str, name: &str) -> String {
    let open = format!("<{name}>");
    let close = format!("</{name}>");
    let Some(start) = item.find(&open) else {
        return String::new();
    };
    let after = &item[start + open.len()..];
    let Some(end) = after.find(&close) else {
        return String::new();
    };
    let raw = after[..end].trim();
    let raw = raw
        .strip_prefix("<![CDATA[")
        .and_then(|value| value.strip_suffix("]]>"))
        .unwrap_or(raw);
    clean_text(raw)
}

/// Parse both DuckDuckGo HTML result layouts. The html endpoint uses
/// `class="result__a"` / `result__snippet`; the lite endpoint uses
/// `class='result-link'` / `result-snippet`.
fn parse_results(html: &str, limit: usize) -> Vec<WebResult> {
    let mut results = Vec::new();
    let mut cursor = 0usize;
    while results.len() < limit {
        let Some((marker, marker_len)) = next_marker(html, cursor) else {
            break;
        };
        let tag_start = match html[..marker].rfind("<a ") {
            Some(start) => start,
            None => {
                cursor = marker + marker_len;
                continue;
            }
        };
        let Some(tag_end_rel) = html[marker..].find('>') else {
            break;
        };
        let tag_end = marker + tag_end_rel;
        let tag = &html[tag_start..=tag_end];
        let Some(href) = attribute(tag, "href") else {
            cursor = tag_end + 1;
            continue;
        };
        let Some(url) = clean_url(&href) else {
            cursor = tag_end + 1;
            continue;
        };
        let Some(title_end_rel) = html[tag_end + 1..].find("</a>") else {
            break;
        };
        let title_end = tag_end + 1 + title_end_rel;
        let title = clean_text(&html[tag_end + 1..title_end]);
        let next_cursor = title_end + 4;
        let next_marker = next_marker(html, next_cursor)
            .map(|(position, _)| position)
            .unwrap_or(html.len());
        let snippet = snippet_between(html, next_cursor, next_marker);
        if !title.is_empty() {
            results.push(WebResult {
                title,
                url,
                snippet,
            });
        }
        cursor = next_cursor;
    }
    results
}

fn next_marker(html: &str, from: usize) -> Option<(usize, usize)> {
    let rest = &html[from..];
    let deep = rest.find("result__a").map(|at| (at, "result__a".len()));
    let lite = rest.find("result-link").map(|at| (at, "result-link".len()));
    match (deep, lite) {
        (Some(a), Some(b)) => Some(if a.0 <= b.0 { a } else { b }),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
    .map(|(at, len)| (from + at, len))
}

fn snippet_between(html: &str, from: usize, to: usize) -> String {
    let block = &html[from..to];
    for marker in ["result__snippet", "result-snippet"] {
        let Some(at) = block.find(marker) else {
            continue;
        };
        let Some(tag_start) = block[..at].rfind('<') else {
            continue;
        };
        let Some(tag_end_rel) = block[tag_start..].find('>') else {
            continue;
        };
        let content_start = tag_start + tag_end_rel + 1;
        let content_end = block[content_start..]
            .find("</a>")
            .or_else(|| block[content_start..].find("</td>"))
            .map(|end| content_start + end)
            .unwrap_or(block.len());
        let text = clean_text(&block[content_start..content_end]);
        if !text.is_empty() {
            return text;
        }
    }
    String::new()
}

fn attribute(tag: &str, name: &str) -> Option<String> {
    let needle = format!("{name}=");
    let at = tag.find(&needle)?;
    let rest = &tag[at + needle.len()..];
    let quote = rest.chars().next()?;
    if quote == '"' || quote == '\'' {
        let body = &rest[1..];
        let end = body.find(quote)?;
        Some(body[..end].to_string())
    } else {
        let end = rest.find(|ch: char| ch.is_whitespace() || ch == '>')?;
        Some(rest[..end].to_string())
    }
}

fn clean_url(href: &str) -> Option<String> {
    let href = decode_entities(href);
    let absolute = if href.starts_with("//") {
        format!("https:{href}")
    } else if href.starts_with('/') {
        format!("https://duckduckgo.com{href}")
    } else {
        href
    };
    let parsed = Url::parse(&absolute).ok()?;
    if parsed.scheme() != "http" && parsed.scheme() != "https" {
        return None;
    }
    if parsed.host_str() == Some("duckduckgo.com") && parsed.path().starts_with("/l/") {
        for (key, value) in parsed.query_pairs() {
            if key == "uddg" {
                return Some(value.into_owned());
            }
        }
        return None;
    }
    Some(parsed.to_string())
}

fn clean_text(html: &str) -> String {
    let decoded = decode_entities(html);
    let stripped = strip_tags(&decoded);
    collapse_whitespace(&stripped)
}

fn strip_tags(html: &str) -> String {
    let mut out = String::with_capacity(html.len());
    let mut in_tag = false;
    for ch in html.chars() {
        match ch {
            '<' => in_tag = true,
            '>' if in_tag => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out
}

fn collapse_whitespace(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for word in text.split_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(word);
    }
    out
}

fn decode_entities(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find('&') {
        out.push_str(&rest[..at]);
        let after = &rest[at..];
        let Some(end) = after.find(';').filter(|end| *end <= 12) else {
            out.push('&');
            rest = &after[1..];
            continue;
        };
        let entity = &after[1..end];
        if let Some(ch) = decode_entity(entity) {
            out.push(ch);
            rest = &after[end + 1..];
        } else {
            out.push('&');
            rest = &after[1..];
        }
    }
    out.push_str(rest);
    out
}

fn decode_entity(entity: &str) -> Option<char> {
    let named = match entity {
        "amp" => Some('&'),
        "lt" => Some('<'),
        "gt" => Some('>'),
        "quot" => Some('"'),
        "apos" => Some('\''),
        "nbsp" => Some(' '),
        "ensp" => Some(' '),
        "emsp" => Some(' '),
        "thinsp" => Some(' '),
        "hellip" => Some('…'),
        "mdash" => Some('—'),
        "ndash" => Some('–'),
        "middot" => Some('·'),
        "copy" => Some('©'),
        "reg" => Some('®'),
        "trade" => Some('™'),
        "laquo" => Some('«'),
        "raquo" => Some('»'),
        "ldquo" => Some('“'),
        "rdquo" => Some('”'),
        "lsquo" => Some('‘'),
        "rsquo" => Some('’'),
        _ => None,
    };
    if named.is_some() {
        return named;
    }
    let number = entity.strip_prefix('#')?;
    let value = if let Some(hex) = number
        .strip_prefix('x')
        .or_else(|| number.strip_prefix('X'))
    {
        u32::from_str_radix(hex, 16).ok()?
    } else {
        number.parse::<u32>().ok()?
    };
    char::from_u32(value)
}


