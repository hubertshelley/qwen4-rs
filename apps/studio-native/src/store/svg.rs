//! SVG: an image traced to vector markup as the model writes it, the markup
//! shown and saved, or copied.

use nsh_core::{
    element::ClipboardImage,
    file_dialog::{FileFilter, OpenDialog, SaveDialog},
    prelude::*,
};

use crate::{
    api::{
        self,
        media::{
            SvgMetrics, SvgResult, SvgStats, SvgTraceEvent, SvgTraceRequest, svg_trace_event,
            svg_trace_request,
        },
        speech::HistoryEntry,
    },
    store::media as runner,
};

/// The phase of a trace the server kept, once it is shown.
const LOADED_FROM_HISTORY: &str = "Loaded from history";
/// How long "Copied" stays shown, as the web's timer has it.
const COPIED_FOR: std::time::Duration = std::time::Duration::from_millis(1800);
/// The temperature's bounds, as the web Studio's slider has them.
const TEMPERATURE_RANGE: (f32, f32) = (0.0, 1.0);
/// The most tokens a trace may write, at least and at most.
const MAX_TOKENS_RANGE: (usize, usize) = (1, 16_384);
/// The nucleus cut's bounds, as the web Studio's slider has them.
const TOP_P_RANGE: (f32, f32) = (0.1, 1.0);
/// The most tokens a trace writes unless told otherwise.
const DEFAULT_MAX_TOKENS: usize = 16_384;
/// The nucleus cut unless told otherwise.
const DEFAULT_TOP_P: f32 = 0.95;
/// How many tags the stats chips name.
const TAG_CHIPS: usize = 6;
/// What a kept trace is called when its entry has no title.
const UNNAMED_TRACE: &str = "traced.svg";
/// How much each zoom step changes the drawing.
const ZOOM_STEP: f32 = 0.25;
/// The least the drawing is shown at.
const ZOOM_MIN: f32 = 0.25;
/// The most the drawing is shown at.
const ZOOM_MAX: f32 = 3.0;

/// The image to trace, as this device read it.
#[derive(Debug, Clone, PartialEq)]
pub struct SourceImage {
    /// Its file name.
    pub name: String,
    /// `data:<type>;base64,…`, as the request takes it.
    pub data_url: String,
    /// Where it is shown from: the server's URL, or a file on this device
    /// (a pasted image is written to the temporary directory) — a view
    /// shows a URL or a path, not the data URL.
    pub preview: String,
    /// How wide it is, when known.
    pub width: Option<u32>,
    /// How high it is, when known.
    pub height: Option<u32>,
    /// The temperature its sample traces best at, when it is one.
    pub temperature: Option<f32>,
}

/// What the page shows of a trace's markup: how many elements, how large,
/// and the most common tags.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShownStats {
    /// How many elements the markup holds, the root aside.
    pub element_count: u64,
    /// How many bytes the markup is.
    pub svg_bytes: u64,
    /// The most common tags, the commonest first.
    pub tags: Vec<(String, u64)>,
}

/// The knobs a trace sends, as the typed values resolve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TraceKnobs {
    /// How freely the model writes.
    pub temperature: f32,
    /// The most tokens it may write.
    pub max_tokens: usize,
    /// The nucleus sampling cut.
    pub top_p: f32,
    /// A seed, when one is typed.
    pub seed: Option<u64>,
}

/// A trace the server kept, read to be shown: its markup, the image it
/// came from when the entry remembers it, and its name.
#[derive(Debug, Clone, PartialEq)]
pub struct HistoryTrace {
    /// What the trace gave.
    pub result: SvgResult,
    /// The image it traced, when the entry says.
    pub source: Option<SourceImage>,
    /// What it is called (the export's name).
    pub name: String,
}

/// What the vision pass took, once it is done.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct VisionTimings {
    /// How long the image was prepared, in milliseconds.
    pub preprocess_ms: f64,
    /// How long the vision pass took, in milliseconds.
    pub vision_ms: f64,
    /// How long the prompt was read, in milliseconds.
    pub prefill_ms: f64,
}

/// The SVG page.
#[allow(
    clippy::struct_excessive_bools,
    reason = "a page's state: each bool is a knob the web page keeps in its own useState"
)]
#[derive(Debug, Clone, PartialEq)]
pub struct SvgState {
    /// The image to trace.
    pub source: Option<SourceImage>,
    /// What the shown trace is called when the server named it (a history
    /// entry's title): the export's name, and the name a trace of its
    /// image sends.
    pub filename: Option<String>,
    /// How freely the model writes, as typed.
    pub temperature: String,
    /// The most tokens it may write, as typed.
    pub max_tokens: String,
    /// The nucleus sampling cut, as typed.
    pub top_p: String,
    /// A seed, as typed.
    pub seed: String,
    /// Whether to stop at the closing tag.
    pub stop_on_svg_close: bool,
    /// Whether a trace streams in.
    pub streaming: bool,
    /// What the trace is doing.
    pub phase: String,
    /// What the vision pass took.
    pub vision: Option<VisionTimings>,
    /// How many tokens are written.
    pub tokens: u64,
    /// How fast they came.
    pub tokens_per_sec: f64,
    /// The markup written so far.
    pub text: String,
    /// What the finished trace gave.
    pub result: Option<SvgResult>,
    /// Why the last trace failed.
    pub error: Option<String>,
    /// Counts the traces started: an older one that still hears events stops.
    pub generation: u64,
    /// Whether the markup was copied just now.
    pub copied: bool,
    /// Counts the copies, so an old one's timer does not hide a newer "Copied".
    pub copy_mark: u64,
    /// The history entry shown, for its row.
    pub active_history: Option<String>,
    /// Whether a file is being dragged over the page.
    pub drag_over: bool,
    /// How much the drawing is shown enlarged (1: fit).
    pub zoom: f32,
    /// How the stage shows the result.
    pub view: SvgView,
    /// What the stage is drawn on.
    pub canvas: Canvas,
    /// The quick samples' thumbnails, as they arrive from the server.
    pub thumbs: Vec<SampleThumb>,
    /// The traces the server kept.
    pub history: Vec<HistoryEntry>,
}

/// How the stage shows a result, as the web Studio's toolbar offers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SvgView {
    /// The image beside the drawing.
    #[default]
    SplitCompare,
    /// The drawing alone.
    VectorOnly,
    /// The markup as text.
    Source,
}

/// What the stage is drawn on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Canvas {
    /// A checkerboard (the muted tone here).
    #[default]
    Checker,
    /// White.
    Light,
    /// Near black.
    Dark,
}

/// A quick sample: what it is called, its file, its kind, and its
/// thumbnail once fetched.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SampleThumb {
    /// What it is called.
    pub label: &'static str,
    /// Its file under the server's `/samples`.
    pub file: &'static str,
    /// What kind of picture it is.
    pub kind: &'static str,
    /// The thumbnail, once fetched.
    pub data_url: Option<String>,
}

impl Default for SvgState {
    fn default() -> Self {
        Self {
            source: None,
            filename: None,
            temperature: "0.0".to_owned(),
            max_tokens: "16384".to_owned(),
            top_p: "0.95".to_owned(),
            seed: String::new(),
            stop_on_svg_close: true,
            streaming: false,
            phase: "Ready".to_owned(),
            vision: None,
            tokens: 0,
            tokens_per_sec: 0.0,
            text: String::new(),
            result: None,
            error: None,
            generation: 0,
            copied: false,
            copy_mark: 0,
            active_history: None,
            drag_over: false,
            zoom: 1.0,
            view: SvgView::default(),
            canvas: Canvas::default(),
            thumbs: SAMPLES
                .iter()
                .map(|(label, file, kind, _)| SampleThumb {
                    label,
                    file,
                    kind,
                    data_url: None,
                })
                .collect(),
            history: Vec::new(),
        }
    }
}

/// The SVG page's state.
#[must_use]
pub fn svg() -> Signal<SvgState> {
    global()
}

/// Changes the state with `change`.
pub fn update(change: impl FnOnce(&mut SvgState) + 'static) {
    svg().update(|state| change(state));
}

/// Picks the image to trace.
pub fn pick_image() {
    runner::root_spawn(async move {
        let filter = FileFilter::new("Images", ["png", "jpg", "jpeg", "webp", "gif", "bmp"]);
        let picked = pick_paths(OpenDialog::files().filter(filter)).await;
        let Some(path) = picked
            .unwrap_or_else(|error| {
                log::warn!("svg image: {error}");
                None
            })
            .and_then(|paths| paths.into_iter().next())
        else {
            return;
        };
        take_image(path).await;
    });
}

/// Takes the image at `path` as the one to trace: picked in the file dialog,
/// or dropped on the page.
pub fn drop_image(path: std::path::PathBuf) {
    runner::root_spawn(async move { take_image(path).await });
}

/// Writes a pasted image's bytes (of its data URL) where a view can show
/// them; the data URL itself when that fails.
async fn write_temp_image(name: &str, data_url: &str) -> String {
    use base64::Engine as _;
    let Some((_, data)) = data_url.split_once(',') else {
        return data_url.to_owned();
    };
    let Ok(bytes) = base64::engine::general_purpose::STANDARD.decode(data) else {
        return data_url.to_owned();
    };
    let path = std::env::temp_dir().join(format!(
        "tensa-studio-{}-{}",
        api::dto::make_id("paste"),
        name
    ));
    if tokio::fs::write(&path, bytes).await.is_err() {
        return data_url.to_owned();
    }
    path.to_string_lossy().into_owned()
}

/// Takes the image on the clipboard, as the web Studio's ⌘V does.
pub fn paste_image() {
    runner::root_spawn(async move {
        let Some(image) = clipboard_image().await else {
            update(|state| state.error = Some("The clipboard holds no image.".to_owned()));
            return;
        };
        let name = "pasted-image.png".to_owned();
        let (width, height) = pasted_size(&image);
        // Shown from a file: the data URL goes to the server, the view takes
        // a path.
        let preview = write_temp_image(&name, &image.url).await;
        set_source(SourceImage {
            name,
            data_url: image.url.clone(),
            preview,
            width,
            height,
            temperature: None,
        });
    });
}

/// The pasted image's size: from its PNG when the data URL holds one, else
/// what the clipboard reported.
fn pasted_size(image: &ClipboardImage) -> (Option<u32>, Option<u32>) {
    let from_header = data_url_size(&image.url);
    if from_header.0.is_some() {
        return from_header;
    }
    (
        u32::try_from(image.size.width.0).ok(),
        u32::try_from(image.size.height.0).ok(),
    )
}

/// An image data URL's size, read from its decoded header; `(None, None)`
/// when it holds no known header.
fn data_url_size(data_url: &str) -> (Option<u32>, Option<u32>) {
    use base64::Engine as _;
    let bytes = data_url
        .split_once(";base64,")
        .and_then(|(_, body)| base64::engine::general_purpose::STANDARD.decode(body).ok());
    bytes.as_deref().map_or((None, None), image_size)
}

/// Shows `source` as the image to trace, clearing what the last one left.
fn set_source(source: SourceImage) {
    update(move |state| {
        clear_trace(state);
        state.source = Some(source);
    });
}

async fn take_image(path: std::path::PathBuf) {
    let bytes = tokio::fs::read(&path).await.unwrap_or_default();
    let name = path.file_name().map_or_else(
        || "image".to_owned(),
        |name| name.to_string_lossy().into_owned(),
    );
    let data_url = format!(
        "data:{};base64,{}",
        image_mime(&name),
        api::speech::base64(&bytes)
    );
    let (width, height) = image_size(&bytes);
    let preview = path.to_string_lossy().into_owned();
    update(move |state| {
        clear_trace(state);
        state.source = Some(SourceImage {
            name,
            data_url,
            preview,
            width,
            height,
            temperature: None,
        });
    });
}

/// Clears what a trace left, as the web Studio's loading an image does, and
/// says the page is ready for the next one.
fn clear_trace(state: &mut SvgState) {
    state.result = None;
    state.filename = None;
    state.active_history = None;
    state.text.clear();
    state.vision = None;
    state.tokens = 0;
    state.tokens_per_sec = 0.0;
    state.error = None;
    "Ready".clone_into(&mut state.phase);
}

/// The markup a result shows: its SVG, or what the model wrote when it
/// wrote none.
#[must_use]
pub fn markup_of(result: &SvgResult) -> &str {
    if result.svg.is_empty() {
        &result.raw_text
    } else {
        &result.svg
    }
}

/// The markup the stage shows: the result's, or else the partial one closed
/// up as the web Studio's `makeProgressiveSvg` does; `None` before the
/// model wrote an `<svg>`.
#[must_use]
pub fn display_markup(state: &SvgState) -> Option<String> {
    state
        .result
        .as_ref()
        .map(|result| markup_of(result).to_owned())
        .or_else(|| progressive_svg(&state.text))
}

/// Closes the markup written so far into a document the stage can draw:
/// from the first `<svg` to its closing tag when written, else to the last
/// complete tag, with the open `<defs>` and `<g>` closed, then `</svg>`.
/// `None` before an `<svg` with a finished opening tag is written.
#[must_use]
pub fn progressive_svg(raw: &str) -> Option<String> {
    let start = raw.find("<svg")?;
    let mut snippet = raw.get(start..)?;
    if let Some(end) = snippet.find("</svg>") {
        return Some(snippet.get(..end + "</svg>".len())?.to_owned());
    }
    let last_gt = snippet.rfind('>')?;
    snippet = snippet.get(..=last_gt)?;
    let mut out = String::from(snippet);
    for tag in ["defs", "g"] {
        let open = count_opens(snippet, tag).saturating_sub(count_closes(snippet, tag));
        for _ in 0..open {
            out.push_str("</");
            out.push_str(tag);
            out.push('>');
        }
    }
    out.push_str("</svg>");
    Some(out)
}

/// How many `<tag …>` opening tags the markup holds, as the web's
/// `<tag\b[^>]*>` counts them: case-insensitive, the name ending at a word
/// boundary, and the tag closed.
fn count_opens(markup: &str, tag: &str) -> usize {
    markup
        .match_indices('<')
        .filter(|(at, _)| {
            let after = markup.get(at + 1..).unwrap_or_default();
            let name_end = after.len().min(tag.len());
            after
                .get(..name_end)
                .is_some_and(|name| name.eq_ignore_ascii_case(tag))
                && after
                    .get(name_end..name_end + 1)
                    .is_some_and(|next| !next.chars().all(|c| c.is_alphanumeric() || c == '_'))
                && after.contains('>')
        })
        .count()
}

/// How many `</tag>` closing tags the markup holds, case-insensitive.
fn count_closes(markup: &str, tag: &str) -> usize {
    let closing = format!("</{tag}>");
    markup
        .match_indices('<')
        .filter(|(at, _)| {
            markup
                .get(*at..*at + closing.len())
                .is_some_and(|found| found.eq_ignore_ascii_case(&closing))
        })
        .count()
}

/// Counts the elements of `markup` as the web Studio counts them on its
/// own: every tag but the root, with the markup's size in bytes.
#[must_use]
pub fn client_svg_stats(markup: &str) -> ShownStats {
    let mut counts: std::collections::BTreeMap<String, u64> = std::collections::BTreeMap::new();
    let mut total = 0u64;
    for (at, _) in markup.match_indices('<') {
        let Some(after) = markup.get(at + 1..) else {
            continue;
        };
        let name: String = after
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == ':')
            .collect();
        let Some(first) = name.chars().next() else {
            continue;
        };
        if !first.is_ascii_alphabetic() {
            continue;
        }
        let name = name.to_ascii_lowercase();
        if name == "svg" {
            continue;
        }
        let ends_well = after.get(name.len()..name.len() + 1).is_some_and(|next| {
            next.chars()
                .all(|c| c.is_whitespace() || c == '/' || c == '>')
        });
        if !ends_well {
            continue;
        }
        *counts.entry(name).or_insert(0) += 1;
        total += 1;
    }
    let tags = top_tags(&counts);
    ShownStats {
        element_count: total,
        svg_bytes: markup.len() as u64,
        tags,
    }
}

/// The `TAG_CHIPS` commonest tags, the commonest first.
fn top_tags(counts: &std::collections::BTreeMap<String, u64>) -> Vec<(String, u64)> {
    let mut tags: Vec<(String, u64)> = counts
        .iter()
        .map(|(tag, count)| (tag.clone(), *count))
        .collect();
    tags.sort_by_key(|(_, count)| std::cmp::Reverse(*count));
    tags.truncate(TAG_CHIPS);
    tags
}

/// What the stage shows of the markup on it: what the server counted when
/// the result says so, else what the markup says on its own — as the web
/// Studio counts a stream, or a result without counts, itself.
#[must_use]
pub fn resolve_stats(state: &SvgState, markup: &str) -> Option<ShownStats> {
    let server = state.result.as_ref()?.stats.as_ref()?;
    let tag_counts = server.tag_counts.clone().unwrap_or_default();
    let counted = client_svg_stats(markup);
    Some(ShownStats {
        element_count: server.element_count.unwrap_or(0),
        svg_bytes: server.svg_bytes.unwrap_or(counted.svg_bytes),
        tags: top_tags(&tag_counts),
    })
}

/// Resolves the typed knobs as the web Studio sends them: the temperature
/// and the nucleus cut clamped to their sliders, the most tokens clamped
/// to its slider's top, the defaults when typed otherwise; a seed that is
/// floored and kept at zero or more, `None` when blank or not a number.
#[must_use]
pub fn trace_knobs(state: &SvgState) -> TraceKnobs {
    fn within(typed: &str, range: (f32, f32), default: f32) -> f32 {
        typed
            .trim()
            .parse::<f32>()
            .ok()
            .filter(|value| value.is_finite())
            .map_or(default, |value| value.clamp(range.0, range.1))
    }
    TraceKnobs {
        temperature: within(&state.temperature, TEMPERATURE_RANGE, 0.0),
        max_tokens: state
            .max_tokens
            .trim()
            .parse::<usize>()
            .ok()
            .map_or(DEFAULT_MAX_TOKENS, |value| {
                value.clamp(MAX_TOKENS_RANGE.0, MAX_TOKENS_RANGE.1)
            }),
        top_p: within(&state.top_p, TOP_P_RANGE, DEFAULT_TOP_P),
        seed: clamp_seed(&state.seed),
    }
}

/// The seed the typed text names, as the web Studio sends it: a finite
/// number floored and kept at zero or more; `None` when blank or not a
/// number.
#[must_use]
pub fn clamp_seed(typed: &str) -> Option<u64> {
    let trimmed = typed.trim();
    if trimmed.is_empty() {
        return None;
    }
    let floored = trimmed
        .parse::<f64>()
        .ok()
        .filter(|value| value.is_finite())?
        .floor();
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    // floored and non-negative: whole and never negative; a huge one saturates
    Some(floored.max(0.0) as u64)
}

fn image_mime(name: &str) -> &'static str {
    let extension = std::path::Path::new(name)
        .extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or_default();
    if extension.eq_ignore_ascii_case("png") {
        "image/png"
    } else if extension.eq_ignore_ascii_case("webp") {
        "image/webp"
    } else if extension.eq_ignore_ascii_case("gif") {
        "image/gif"
    } else if extension.eq_ignore_ascii_case("bmp") {
        "image/bmp"
    } else {
        "image/jpeg"
    }
}

/// An image's width and height, read from its header (PNG, JPEG, GIF, or a
/// WebP with a known chunk); `None` when the bytes are not one of those.
fn image_size(bytes: &[u8]) -> (Option<u32>, Option<u32>) {
    // PNG: the IHDR chunk holds both, big-endian, after the signature and its length and type.
    if let Some(png) = bytes.strip_prefix(b"\x89PNG\r\n\x1a\n")
        && let Some(header) = png.get(8..16)
    {
        return (
            header
                .get(..4)
                .and_then(|b| <[u8; 4]>::try_from(b).ok())
                .map(u32::from_be_bytes),
            header
                .get(4..)
                .and_then(|b| <[u8; 4]>::try_from(b).ok())
                .map(u32::from_be_bytes),
        );
    }
    // GIF: "GIF87a"/"GIF89a", then width and height, little-endian, each two bytes.
    if (bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a"))
        && let Some(header) = bytes.get(6..10)
    {
        let width = u16::from_le_bytes([header[0], header[1]]);
        let height = u16::from_le_bytes([header[2], header[3]]);
        return (Some(u32::from(width)), Some(u32::from(height)));
    }
    // JPEG: the SOFn marker carries the height and width, big-endian, after its length.
    if let Some(size) = jpeg_size(bytes) {
        return size;
    }
    (None, None)
}

fn jpeg_size(bytes: &[u8]) -> Option<(Option<u32>, Option<u32>)> {
    if !bytes.starts_with(&[0xFF, 0xD8]) {
        return None;
    }
    let mut at = 2;
    while at + 9 < bytes.len() {
        if bytes[at] != 0xFF {
            at += 1;
            continue;
        }
        let marker = bytes[at + 1];
        if marker == 0xFF {
            at += 1;
            continue;
        }
        let length = usize::from(u16::from_be_bytes([bytes[at + 2], bytes[at + 3]]));
        let frame = matches!(marker, 0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF);
        if frame {
            let height = u16::from_be_bytes([bytes[at + 5], bytes[at + 6]]);
            let width = u16::from_be_bytes([bytes[at + 7], bytes[at + 8]]);
            return Some((Some(u32::from(width)), Some(u32::from(height))));
        }
        at += 2 + length;
    }
    None
}

/// Starts tracing the image to SVG; `false` when no image is picked or a
/// trace streams in already.
#[must_use]
pub fn vectorize() -> bool {
    let prepared = svg().with(|state| {
        if state.streaming {
            return None;
        }
        let source = state.source.clone()?;
        let knobs = trace_knobs(state);
        let generation = state.generation + 1;
        let request = SvgTraceRequest {
            image_base64: source.data_url,
            filename: Some(state.filename.clone().unwrap_or(source.name)),
            temperature: knobs.temperature,
            max_tokens: knobs.max_tokens,
            top_p: knobs.top_p,
            stop_on_svg_close: state.stop_on_svg_close,
            seed: knobs.seed,
        };
        Some((generation, request))
    });
    let Some((generation, request)) = prepared else {
        return false;
    };
    let stream_request = match svg_trace_request(&request) {
        Ok(stream_request) => stream_request,
        Err(error) => {
            update(move |state| state.error = Some(error.to_string()));
            return false;
        }
    };
    update(move |state| {
        state.streaming = true;
        "Starting…".clone_into(&mut state.phase);
        state.vision = None;
        state.tokens = 0;
        state.tokens_per_sec = 0.0;
        state.text.clear();
        state.result = None;
        state.error = None;
        state.copied = false;
        state.generation = generation;
    });

    runner::root_spawn(async move {
        let mut events = api::event_source().open(stream_request);
        while let Some(item) = events.recv().await {
            if svg().with(|state| state.generation != generation) {
                return;
            }
            match item {
                Ok(event) => {
                    let event = svg_trace_event(&event);
                    if apply(generation, event) {
                        return;
                    }
                }
                Err(error) => {
                    update(move |state| {
                        state.streaming = false;
                        state.error = Some(error.to_string());
                        "Failed".clone_into(&mut state.phase);
                    });
                    return;
                }
            }
        }
        // The stream ended: if it did not say how, the trace failed.
        update(move |state| {
            if state.generation == generation && state.streaming {
                state.streaming = false;
                "Ended without an answer".clone_into(&mut state.phase);
                state.error.get_or_insert_with(|| {
                    "the trace ended before the SVG was complete".to_owned()
                });
            }
        });
    });
    true
}

/// Applies one trace event to the page; `true` when the trace is over.
fn apply(generation: u64, event: SvgTraceEvent) -> bool {
    if svg().with(|state| state.generation != generation) {
        return true;
    }
    match event {
        SvgTraceEvent::Status { message } => {
            update(move |state| {
                state.phase = message;
                state.streaming = true;
            });
            false
        }
        SvgTraceEvent::Vision {
            preprocess_ms,
            vision_ms,
            prefill_ms,
        } => {
            update(move |state| {
                state.vision = Some(VisionTimings {
                    preprocess_ms,
                    vision_ms,
                    prefill_ms,
                });
                "Tracing the image…".clone_into(&mut state.phase);
            });
            false
        }
        SvgTraceEvent::Token {
            text,
            tokens_generated,
            tokens_per_sec,
        } => {
            update(move |state| {
                state.text.push_str(&text);
                state.tokens = tokens_generated;
                state.tokens_per_sec = tokens_per_sec;
            });
            false
        }
        SvgTraceEvent::Done(result) => {
            let svg_text = markup_of(&result).to_owned();
            let active_history = result.artifact_id.clone();
            update(move |state| {
                state.text = svg_text;
                state.result = Some(*result);
                state.streaming = false;
                state.active_history = active_history;
                "Done".clone_into(&mut state.phase);
            });
            // The server kept the trace: the history lists it, as the web's
            // refresh after a trace does.
            refresh_history();
            true
        }
        SvgTraceEvent::Failed(message) => {
            update(move |state| {
                state.error = Some(message);
                state.streaming = false;
                "Failed".clone_into(&mut state.phase);
            });
            true
        }
        SvgTraceEvent::Other => false,
    }
}

/// Stops the trace streaming in.
pub fn cancel() {
    update(|state| {
        if !state.streaming {
            return;
        }
        state.generation += 1;
        state.streaming = false;
        "Stopped".clone_into(&mut state.phase);
    });
}

/// Saves the markup on the stage where the user chooses, under the name
/// the trace goes by.
pub fn save() {
    let Some((markup, stem)) =
        svg().with(|state| Some((display_markup(state)?, export_stem(state))))
    else {
        return;
    };
    runner::root_spawn(async move {
        let dialog = SaveDialog::new()
            .file_name(format!("{stem}.svg"))
            .filter(FileFilter::new("SVG", ["svg"]))
            .title("Save the SVG");
        let Some(path) = pick_save_path(dialog).await.unwrap_or_else(|error| {
            log::warn!("save svg: {error}");
            None
        }) else {
            return;
        };
        if let Err(error) = tokio::fs::write(path, markup).await {
            update(move |state| state.error = Some(error.to_string()));
        }
    });
}

/// The export's name: the trace's when the server named it, else the
/// image's, without its extension.
#[must_use]
pub fn export_stem(state: &SvgState) -> String {
    let name = state
        .filename
        .as_deref()
        .or_else(|| state.source.as_ref().map(|source| source.name.as_str()))
        .unwrap_or("trace");
    std::path::Path::new(name).file_stem().map_or_else(
        || "trace".to_owned(),
        |stem| stem.to_string_lossy().into_owned(),
    )
}

/// Copies the markup on the stage to the clipboard — the result's, or the
/// partial one while the trace streams — and shows "Copied" for a moment.
pub fn copy() {
    let Some(markup) = svg().with(display_markup) else {
        return;
    };
    runner::root_spawn(async move {
        if matches!(set_clipboard_text(markup).await, ClipboardWrite::Failed) {
            return;
        }
        let mark = std::rc::Rc::new(std::cell::Cell::new(0u64));
        let marked = std::rc::Rc::clone(&mark);
        update(move |state| {
            state.copy_mark = state.copy_mark.wrapping_add(1);
            marked.set(state.copy_mark);
            state.copied = true;
        });
        let mark = mark.get();
        drop(set_timeout(COPIED_FOR, move || {
            update(move |state| {
                if state.copy_mark == mark {
                    state.copied = false;
                }
            });
        }));
    });
}

/// The sample images the web Studio ships, as `(title, file, kind, the
/// temperature it traces best at)`: fetched from the server's static
/// folder.
pub const SAMPLES: [(&str, &str, &str, f32); 4] = [
    ("Prism Icon", "prism-icon.jpg", "App icon", 0.0),
    ("Alpine Sunset", "alpine-sunset.jpg", "Illustration", 0.6),
    ("Neural Chip", "neural-chip.jpg", "Isometric", 0.2),
    ("Bauhaus Arch", "bauhaus-poster.png", "Geometric", 0.0),
];

/// Reads the page's extras when it opens: the samples' thumbnails and the
/// traces the server kept.
pub fn load() {
    runner::root_spawn(async move {
        load_history().await;
    });
}

/// Fetches a sample from the server as a data URL with its size, when the
/// bytes say it.
async fn fetch_sample(file: &str) -> api::client::ApiResult<(String, (Option<u32>, Option<u32>))> {
    let path = format!("/samples/{}", api::encode_path(file));
    let request = api::client::request("GET", &path);
    let response = api::client::send(request).await?;
    let mime = image_mime(file);
    let data_url = format!("data:{mime};base64,{}", api::speech::base64(&response.body));
    let size = image_size(&response.body);
    Ok((data_url, size))
}

/// Reads the traces the server kept.
pub async fn load_history() {
    match api::speech::history("svg", 20).await {
        Ok(entries) => update(move |state| state.history = entries),
        Err(error) => log::debug!("svg history: {error}"),
    }
}

/// Reads the traces the server kept again (the history's Refresh).
pub fn refresh_history() {
    runner::root_spawn(load_history());
}

/// Deletes a trace the server kept, as the web's Delete trace does, and
/// clears the stage when it was the one shown.
pub fn delete_entry(id: &str) {
    let id = id.to_owned();
    runner::root_spawn(async move {
        match api::speech::delete_artifact(&id).await {
            Ok(()) => {
                update(move |state| {
                    state.history.retain(|entry| entry.id != id);
                    if state.active_history.as_deref() == Some(id.as_str()) {
                        state.active_history = None;
                    }
                    if state
                        .result
                        .as_ref()
                        .and_then(|result| result.artifact_id.as_deref())
                        == Some(id.as_str())
                    {
                        state.result = None;
                    }
                });
                load_history().await;
            }
            Err(error) => update(move |state| state.error = Some(error.to_string())),
        }
    });
}

/// Shows a trace the server kept: its markup, the image it came from when
/// the entry remembers it, what it counted and timed, and its title as the
/// name — as the web Studio's selecting a history row does.
pub fn show_history(id: &str) {
    let id = id.to_owned();
    runner::root_spawn(async move {
        let entry = svg().with(|state| state.history.iter().find(|entry| entry.id == id).cloned());
        let Some(entry) = entry else {
            log::debug!("svg history: {id} is not listed");
            return;
        };
        update(|state| state.error = None);
        match api::speech::artifact(&id).await {
            Ok(bytes) => {
                let trace = history_trace(&entry, String::from_utf8_lossy(&bytes).into_owned());
                update(move |state| show_trace(state, trace));
            }
            Err(error) => update(move |state| state.error = Some(error.to_string())),
        }
    });
}

/// Reads a kept trace's artifact `text` as the page shows it: the entry's
/// title is its name, and its metadata names the image it traced, what the
/// server counted in it and what it timed.
#[must_use]
pub fn history_trace(entry: &HistoryEntry, text: String) -> HistoryTrace {
    let meta = &entry.metadata;
    let source = meta
        .get("sourceDataUrl")
        .and_then(serde_json::Value::as_str)
        .filter(|data_url| !data_url.is_empty())
        .map(|data_url| {
            let (width, height) = data_url_size(data_url);
            SourceImage {
                name: entry.title.clone(),
                data_url: data_url.to_owned(),
                preview: data_url.to_owned(),
                width,
                height,
                temperature: None,
            }
        });
    let stats = meta
        .get("stats")
        .filter(|value| value.is_object())
        .and_then(|value| serde_json::from_value::<SvgStats>(value.clone()).ok());
    let metrics = meta
        .get("metrics")
        .filter(|value| value.is_object())
        .and_then(|value| serde_json::from_value::<SvgMetrics>(value.clone()).ok());
    let svg = if text.contains("<svg") {
        text.clone()
    } else {
        String::new()
    };
    HistoryTrace {
        result: SvgResult {
            artifact_id: Some(entry.id.clone()),
            svg,
            raw_text: text,
            width: None,
            height: None,
            stats,
            metrics,
        },
        source,
        name: if entry.title.is_empty() {
            UNNAMED_TRACE.to_owned()
        } else {
            entry.title.clone()
        },
    }
}

/// Puts a kept trace on the stage: loaded, named, beside its image when it
/// has one — else shown alone, as the web Studio switches the split view to
/// the vector one when there is no image to split with.
fn show_trace(state: &mut SvgState, trace: HistoryTrace) {
    clear_trace(state);
    if trace.source.is_none() && state.view == SvgView::SplitCompare {
        state.view = SvgView::VectorOnly;
    }
    state.text = markup_of(&trace.result).to_owned();
    state.filename = Some(trace.name);
    state.result = Some(trace.result);
    state.source = trace.source;
    LOADED_FROM_HISTORY.clone_into(&mut state.phase);
}

/// Loads a sample image from the server (`/samples/<file>`) as the source,
/// at the temperature its kind traces best with.
pub fn load_sample(file: &str) {
    let Some(sample) = SAMPLES.iter().find(|(_, sample, _, _)| *sample == file) else {
        return;
    };
    let temperature = sample.3;
    let file = file.to_owned();
    runner::root_spawn(async move {
        match fetch_sample(&file).await {
            Ok((data_url, (width, height))) => {
                let name = file.clone();
                let preview = crate::store::url(&format!("/samples/{}", api::encode_path(&file)));
                update(move |state| {
                    clear_trace(state);
                    state.source = Some(SourceImage {
                        name,
                        data_url,
                        preview,
                        width,
                        height,
                        temperature: Some(temperature),
                    });
                    state.temperature = format!("{temperature:.1}");
                });
            }
            Err(error) => update(move |state| state.error = Some(error.to_string())),
        }
    });
}

/// Enlarges the drawing a step, within 25% to 300%, as the web's zoom does.
pub fn zoom_in() {
    update(|state| state.zoom = (state.zoom + ZOOM_STEP).min(ZOOM_MAX));
}

/// Shrinks the drawing a step, within 25% to 300%, as the web's zoom does.
pub fn zoom_out() {
    update(|state| state.zoom = (state.zoom - ZOOM_STEP).max(ZOOM_MIN));
}

/// Sets whether a file is being dragged over the page, for the drop zone.
pub fn set_drag_over(drag_over: bool) {
    update(move |state| state.drag_over = drag_over);
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn test_should_read_the_size_of_a_png() {
        let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
        png.extend_from_slice(&13u32.to_be_bytes());
        png.extend_from_slice(b"IHDR");
        png.extend_from_slice(&640u32.to_be_bytes());
        png.extend_from_slice(&480u32.to_be_bytes());
        assert_eq!(image_size(&png), (Some(640), Some(480)));
    }

    #[test]
    fn test_should_read_the_size_of_a_gif() {
        let mut gif = b"GIF89a".to_vec();
        gif.extend_from_slice(&320u16.to_le_bytes());
        gif.extend_from_slice(&200u16.to_le_bytes());
        assert_eq!(image_size(&gif), (Some(320), Some(200)));
    }

    #[test]
    fn test_should_read_the_size_of_a_jpeg() {
        let jpeg = [
            0xFF, 0xD8, // SOI
            0xFF, 0xE0, 0x00, 0x04, 0x00, 0x00, // APP0, skipped
            0xFF, 0xC0, 0x00, 0x0B, 0x08, // SOF0: length, precision
            0x01, 0xE0, // height 480
            0x02, 0x80, // width 640
            0x03, 0x01, 0x11, 0x00,
        ];
        assert_eq!(image_size(&jpeg), (Some(640), Some(480)));
    }

    #[test]
    fn test_should_not_read_a_size_from_something_else() {
        assert_eq!(image_size(b"not an image"), (None, None));
    }

    #[test]
    fn test_should_close_a_partial_svg_as_the_web_does() {
        let raw = "Sure!<svg xmlns=\"a\"><defs><g><path d=\"M0 0\"/><g><rect";
        assert_eq!(
            progressive_svg(raw).as_deref(),
            Some("<svg xmlns=\"a\"><defs><g><path d=\"M0 0\"/><g></defs></g></g></svg>")
        );
    }

    #[test]
    fn test_should_keep_a_closed_svg_as_written() {
        let raw = "<svg><g/></svg>trailing words";
        assert_eq!(progressive_svg(raw).as_deref(), Some("<svg><g/></svg>"));
    }

    #[test]
    fn test_should_draw_nothing_before_the_opening_tag_is_complete() {
        assert_eq!(progressive_svg("thinking <svg"), None);
        assert_eq!(progressive_svg("no markup at all"), None);
        assert_eq!(
            progressive_svg("<svg><defs").as_deref(),
            Some("<svg></svg>")
        );
    }

    #[test]
    fn test_should_count_the_elements_but_the_root() {
        let stats = client_svg_stats("<svg><PATH d=\"x\"/><path/><g><rect/></g><glyph/></svg>");
        assert_eq!(stats.element_count, 5);
        assert_eq!(stats.svg_bytes, 53);
        assert_eq!(
            stats.tags,
            vec![
                ("path".to_owned(), 2),
                ("g".to_owned(), 1),
                ("glyph".to_owned(), 1),
                ("rect".to_owned(), 1)
            ]
        );
    }

    #[test]
    fn test_should_name_the_six_commonest_tags() {
        use std::fmt::Write as _;
        let mut markup = String::from("<svg>");
        for n in 0..8 {
            let _ = write!(markup, "<tag{n}/><path/>");
        }
        markup.push_str("</svg>");
        let stats = client_svg_stats(&markup);
        assert_eq!(stats.element_count, 16);
        assert_eq!(stats.tags.len(), TAG_CHIPS);
        assert_eq!(stats.tags[0], ("path".to_owned(), 8));
    }

    #[test]
    fn test_should_prefer_what_the_server_counted() {
        let server = SvgStats {
            element_count: Some(9),
            svg_bytes: None,
            tag_counts: Some(
                [("b".to_owned(), 1), ("a".to_owned(), 3)]
                    .into_iter()
                    .collect(),
            ),
        };
        let state = SvgState {
            result: Some(SvgResult {
                stats: Some(server),
                ..SvgResult::default()
            }),
            ..SvgState::default()
        };
        let shown = resolve_stats(&state, "<svg><path/></svg>").unwrap();
        assert_eq!(shown.element_count, 9);
        assert_eq!(shown.svg_bytes, 18);
        assert_eq!(shown.tags, vec![("a".to_owned(), 3), ("b".to_owned(), 1)]);
        // A result the server did not count, or a stream: counted here.
        let uncounted = SvgState {
            result: Some(SvgResult::default()),
            ..SvgState::default()
        };
        assert_eq!(resolve_stats(&uncounted, "<svg><path/></svg>"), None);
        assert_eq!(resolve_stats(&SvgState::default(), "<svg/>"), None);
    }

    #[test]
    fn test_should_floor_and_clamp_the_seed() {
        assert_eq!(clamp_seed(" 7.9 "), Some(7));
        assert_eq!(clamp_seed("-12"), Some(0));
        assert_eq!(clamp_seed("1e30"), Some(u64::MAX));
        assert_eq!(clamp_seed("NaN"), None);
        assert_eq!(clamp_seed("soon"), None);
        assert_eq!(clamp_seed("   "), None);
    }

    #[test]
    fn test_should_send_the_knobs_clamped_with_defaults() {
        let state = SvgState {
            temperature: "9".to_owned(),
            max_tokens: "abc".to_owned(),
            top_p: "0.001".to_owned(),
            seed: "3.7".to_owned(),
            ..SvgState::default()
        };
        assert_eq!(
            trace_knobs(&state),
            TraceKnobs {
                temperature: 1.0,
                max_tokens: DEFAULT_MAX_TOKENS,
                top_p: TOP_P_RANGE.0,
                seed: Some(3),
            }
        );
        let overflow = SvgState {
            max_tokens: "99999999999999999999".to_owned(),
            temperature: "0.35".to_owned(),
            ..SvgState::default()
        };
        assert_eq!(trace_knobs(&overflow).max_tokens, MAX_TOKENS_RANGE.1);
    }

    fn entry(metadata: &serde_json::Value) -> HistoryEntry {
        serde_json::from_value(serde_json::json!({
            "id": "art-1",
            "title": "a cat.svg",
            "metadata": metadata,
        }))
        .unwrap()
    }

    #[test]
    fn test_should_restore_a_kept_trace_with_its_image_and_counts() {
        use base64::Engine as _;
        let png = {
            let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
            png.extend_from_slice(&13u32.to_be_bytes());
            png.extend_from_slice(b"IHDR");
            png.extend_from_slice(&32u32.to_be_bytes());
            png.extend_from_slice(&16u32.to_be_bytes());
            png
        };
        let data_url = format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(png)
        );
        let trace = history_trace(
            &entry(&serde_json::json!({
                "sourceDataUrl": data_url,
                "stats": {"elementCount": 4, "tag_counts": {"path": 3, "rect": 1}},
                "metrics": {"totalMs": 1200.5, "decode_tps": 30.0},
            })),
            "<svg><path/></svg>".to_owned(),
        );
        let source = trace.source.as_ref().unwrap();
        assert_eq!((source.width, source.height), (Some(32), Some(16)));
        assert_eq!(trace.name, "a cat.svg");
        let result = &trace.result;
        assert_eq!(result.stats.as_ref().unwrap().element_count, Some(4));
        assert_eq!(result.metrics.as_ref().unwrap().total_ms, Some(1200.5));

        let mut state = SvgState::default();
        show_trace(&mut state, trace);
        assert_eq!(state.view, SvgView::SplitCompare);
        assert_eq!(state.filename.as_deref(), Some("a cat.svg"));
        assert_eq!(state.active_history, None);
        assert_eq!(state.phase, LOADED_FROM_HISTORY);
        assert_eq!(export_stem(&state), "a cat");
        assert_eq!(
            display_markup(&state).as_deref(),
            Some("<svg><path/></svg>")
        );
    }

    #[test]
    fn test_should_show_a_kept_trace_without_its_image_alone() {
        let trace = history_trace(
            &entry(&serde_json::json!({})),
            "<svg><rect/></svg>".to_owned(),
        );
        assert!(trace.source.is_none());
        assert!(trace.result.stats.is_none());
        let mut state = SvgState {
            temperature: "0.6".to_owned(),
            ..SvgState::default()
        };
        show_trace(&mut state, trace);
        assert_eq!(state.view, SvgView::VectorOnly);
        assert!(state.source.is_none());
        assert_eq!(state.temperature, "0.6");
    }

    #[test]
    fn test_should_copy_the_partial_markup_while_streaming() {
        let mut state = SvgState {
            streaming: true,
            text: "<svg><g><path".to_owned(),
            ..SvgState::default()
        };
        assert_eq!(display_markup(&SvgState::default()), None);
        assert_eq!(
            display_markup(&state).as_deref(),
            Some("<svg><g></g></svg>")
        );
        state.text = "still thinking".to_owned();
        assert_eq!(display_markup(&state), None);
    }
}
