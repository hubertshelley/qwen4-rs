//! What a reply's artifact is shown as: the page the web Studio builds for
//! an HTML, SVG, CSS or React block (`apps/studio/src/sandbox.ts`'s
//! `buildPreviewSrcDoc`), with the bridge that carries the page's console
//! back to the client.
//!
//! A React block is compiled here — its imports and exports rewritten, then
//! its JSX turned into `React.createElement` by oxc (as the web's sucrase
//! does) — and runs on the web Studio's offline mini React
//! ([`OFFLINE_REACT_RUNTIME`], its `assets/offline-react-runtime.js`).

use std::path::Path;

use oxc_allocator::Allocator;
use oxc_codegen::Codegen;
use oxc_parser::Parser;
use oxc_semantic::SemanticBuilder;
use oxc_span::SourceType;
use oxc_transformer::{JsxRuntime, TransformOptions, Transformer};

/// The web Studio's offline React: `createElement`, `useState`, `useEffect`,
/// `useMemo`, `useCallback`, `useRef`, a renderer, and `__mountArtifact`.
pub const OFFLINE_REACT_RUNTIME: &str = include_str!("../../assets/offline-react-runtime.js");

/// The script every preview page starts with: the page's console, errors
/// and rejections go to the client as `window.nsh.postMessage` messages
/// (`{"level":"log"|"info"|"warn"|"error","text":"…"}`), as the web's bridge
/// posts them to its parent; its phases too (`{"phase":"dom"|"load"}`),
/// which end the page's "Loading preview…" badge.
pub const CONSOLE_BRIDGE: &str = r#"<script>
(function(){
  const phase = (name) => {
    try {
      window.nsh.postMessage(JSON.stringify({ phase: name }));
    } catch {}
  };
  const send = (level, args) => {
    try {
      const text = args.map((v) => {
        if (typeof v === "string") return v;
        if (v instanceof Error) return v.stack || v.message;
        try { return JSON.stringify(v); } catch { return String(v); }
      }).join(" ");
      window.nsh.postMessage(JSON.stringify({ level, text }));
    } catch {}
  };
  ["log","info","warn","error"].forEach((lvl) => {
    const orig = console[lvl];
    console[lvl] = function(...a){ send(lvl, a); if (orig) orig.apply(console, a); };
  });
  window.addEventListener("error", (e) => {
    if (e.target && e.target !== window) {
      const tag = e.target.tagName;
      const url = e.target.src || e.target.href;
      if (tag === "SCRIPT" && url) {
        send("warn", ["Failed to load external script: " + url]);
      }
      return;
    }
    send("error", [e.message + (e.lineno ? " (line " + e.lineno + ")" : "")]);
  }, true);
  window.addEventListener("unhandledrejection", (e) => {
    send("error", ["Unhandled rejection:", e.reason]);
  });
  document.addEventListener("DOMContentLoaded", () => phase("dom"));
  window.addEventListener("load", () => phase("load"));
})();
</script>"#;

/// Whether the message `data` is a preview page's bridge saying it reached
/// a phase (`dom` or `load`), as a console line is not.
#[must_use]
pub fn is_load_phase(data: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(data)
        .ok()
        .and_then(|value| {
            value
                .get("phase")
                .and_then(serde_json::Value::as_str)
                .map(|phase| phase == "dom" || phase == "load")
        })
        .unwrap_or(false)
}

/// A reply's artifact, as its block's language names it.
#[derive(Debug, Clone, PartialEq)]
pub enum Artifact {
    /// An HTML page or fragment.
    Html(String),
    /// An SVG drawing.
    Svg(String),
    /// A stylesheet, shown over the web's sample card.
    Css(String),
    /// A React component (JSX or TSX), run on the offline React.
    React(String),
}

impl Artifact {
    /// What the preview calls it.
    #[must_use]
    pub fn label(&self) -> &'static str {
        match self {
            Artifact::Html(_) => "HTML",
            Artifact::Svg(_) => "SVG",
            Artifact::Css(_) => "CSS",
            Artifact::React(_) => "React",
        }
    }

    /// Whether the web opens it in Preview by itself (CSS waits to be asked).
    #[must_use]
    pub fn opens_by_itself(&self) -> bool {
        !matches!(self, Artifact::Css(_))
    }

    /// The block of `language` as an artifact.
    #[must_use]
    pub fn of(language: &str, code: &str) -> Option<Artifact> {
        let code = code.to_owned();
        match language.trim().to_ascii_lowercase().as_str() {
            "html" | "htm" => Some(Artifact::Html(code)),
            "svg" => Some(Artifact::Svg(code)),
            "css" => Some(Artifact::Css(code)),
            "jsx" | "tsx" | "react" => Some(Artifact::React(code)),
            _ => None,
        }
    }

    /// The artifact's markup itself.
    #[must_use]
    pub fn code(&self) -> &str {
        match self {
            Artifact::Html(code)
            | Artifact::Svg(code)
            | Artifact::Css(code)
            | Artifact::React(code) => code,
        }
    }

    /// The page the preview shows; `Err` carries a React block's compile
    /// error, as the page shows it.
    pub fn document(&self) -> Result<String, String> {
        match self {
            Artifact::Html(code) => Ok(html_document(code)),
            Artifact::Svg(code) => Ok(svg_document(code)),
            Artifact::Css(code) => Ok(css_document(code)),
            Artifact::React(code) => compile_react(code).map(|script| react_document(&script)),
        }
    }
}

/// An HTML block: a whole document gets the bridge in its head; a fragment
/// is wrapped in the web's page.
fn html_document(code: &str) -> String {
    let trimmed = code.trim();
    let lower = trimmed.to_ascii_lowercase();
    let full = lower.starts_with("<!doctype html") || has_html_tag(&lower);
    let has_head = lower.contains("<head");
    if full {
        let bridge = format!("{CONSOLE_BRIDGE}\n");
        if has_head && let Some(at) = trimmed.to_ascii_lowercase().find("<head") {
            let after = trimmed[at..].find('>').map_or(at, |end| at + end + 1);
            let mut page = String::with_capacity(trimmed.len() + bridge.len());
            page.push_str(&trimmed[..after]);
            page.push_str(&bridge);
            page.push_str(&trimmed[after..]);
            return page;
        }
        return format!("{bridge}{trimmed}");
    }
    format!(
        "<!doctype html>\n<html>\n<head>\n  <meta charset=\"utf-8\" />\n  <meta name=\"viewport\" \
         content=\"width=device-width, initial-scale=1\" />\n  {CONSOLE_BRIDGE}\n  <style>\n    \
         body {{ margin: 0; padding: 20px; font-family: -apple-system, BlinkMacSystemFont, \
         \"Segoe UI\", sans-serif; color: #141413; background: #FAF9F5; line-height: 1.5; }}\n  \
         </style>\n</head>\n<body>{trimmed}</body>\n</html>"
    )
}

/// An SVG block, centered on the web's page.
fn svg_document(code: &str) -> String {
    format!(
        "<!doctype html>\n<html>\n<head>\n  <meta charset=\"utf-8\" />\n  {CONSOLE_BRIDGE}\n  \
         <style>\n    html, body {{ margin: 0; height: 100%; background: #FAF9F5; display: flex; \
         align-items: center; justify-content: center; padding: 16px; box-sizing: border-box; \
         }}\n    svg {{ max-width: 100%; max-height: 100%; height: auto; }}\n  \
         </style>\n</head>\n<body>{}</body>\n</html>",
        code.trim()
    )
}

/// A CSS block over the web's sample card.
fn css_document(code: &str) -> String {
    format!(
        "<!doctype html>\n<html>\n<head>\n  <meta charset=\"utf-8\" />\n  {CONSOLE_BRIDGE}\n  <style>\n    body {{ margin: 0; padding: 24px; font-family: -apple-system, BlinkMacSystemFont, \"Segoe UI\", sans-serif; background: #FAF9F5; color: #141413; }}\n    .demo-wrap {{ max-width: 560px; margin: 0 auto; display: grid; gap: 14px; }}\n{}\n  </style>\n</head>\n<body>\n  <div class=\"demo-wrap\">\n    <div class=\"card\">\n      <h2>CSS Preview Card</h2>\n      <p>Live preview canvas applying your stylesheet to sample elements.</p>\n      <div style=\"display:flex;gap:10px;margin-top:12px;\">\n        <button class=\"btn primary\">Primary Action</button>\n        <button class=\"btn secondary\">Secondary</button>\n      </div>\n    </div>\n  </div>\n</body>\n</html>",
        code.trim()
    )
}

/// A compiled React component on the offline React, mounted on `#root`.
fn react_document(script: &str) -> String {
    format!(
        "<!doctype html>\n<html>\n<head>\n  <meta charset=\"utf-8\" />\n  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />\n  {CONSOLE_BRIDGE}\n  <style>\n    * {{ box-sizing: border-box; }}\n    body {{ margin: 0; padding: 20px; font-family: -apple-system, BlinkMacSystemFont, \"Segoe UI\", Inter, sans-serif; background: #FAF9F5; color: #141413; line-height: 1.5; }}\n    button {{ font: inherit; cursor: pointer; }}\n    input, textarea, select {{ font: inherit; }}\n  </style>\n</head>\n<body>\n  <div id=\"root\"></div>\n  <script>{}</script>\n  <script>{}</script>\n</body>\n</html>",
        escape_close_script(OFFLINE_REACT_RUNTIME),
        escape_close_script(script)
    )
}

/// The page a React block that does not compile shows.
#[must_use]
pub fn react_error_document(error: &str) -> String {
    format!(
        "<!doctype html>\n<html><body \
         style=\"margin:0;padding:18px;font-family:monospace;font-size:13px;color:#b91c1c;\
         background:#fef2f2;\">\n  <strong>JSX Compile Error</strong><pre \
         style=\"white-space:pre-wrap;margin-top:8px;\">{}</pre>\n</body></html>",
        escape_html(error)
    )
}

/// Whether the lowercased text has an `<html` tag (followed by space or `>`).
fn has_html_tag(lower: &str) -> bool {
    lower.match_indices("<html").any(|(at, _)| {
        lower[at + 5..]
            .chars()
            .next()
            .is_some_and(|next| next.is_whitespace() || next == '>')
    })
}

fn escape_html(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// `code` with every `</script` (whatever its case, as the web's `gi`)
/// followed by nothing the page's parser reads as the end of its script
/// element: a backslash goes after the `<`, which a JavaScript string
/// reads as the `/` it escapes.
#[must_use]
pub fn escape_close_script(code: &str) -> String {
    const CLOSE: &str = "</script";
    let mut out = String::with_capacity(code.len() + 8);
    let mut rest = code;
    while let Some(at) = find_ignore_ascii_case(rest, CLOSE) {
        let after = at + 1;
        out.push_str(&rest[..after]);
        out.push('\\');
        rest = &rest[after..];
    }
    out.push_str(rest);
    out
}

/// Where `needle` (ASCII) is in `text`, whatever the case of either.
fn find_ignore_ascii_case(text: &str, needle: &str) -> Option<usize> {
    let (text, needle) = (text.as_bytes(), needle.as_bytes());
    text.len().checked_sub(needle.len()).and_then(|last| {
        (0..=last).find(|&at| text[at..at + needle.len()].eq_ignore_ascii_case(needle))
    })
}

/// Compiles a React block for the offline React, as the web's sucrase does:
/// its `import`s dropped, `export default` rewritten to
/// `window.__DefaultExport`, the other `export`s dropped, then its
/// TypeScript and JSX turned into `React.createElement` calls; the mount
/// of what it exported (or `App`, `Component`, `Demo`) follows.
///
/// # Errors
///
/// The parser's or transformer's words when the block does not compile.
pub fn compile_react(source: &str) -> Result<String, String> {
    let rewritten = rewrite_module(source);
    let allocator = Allocator::default();
    let parsed = Parser::new(&allocator, &rewritten, SourceType::ts().with_jsx(true)).parse();
    if !parsed.diagnostics.is_empty() {
        return Err(parsed
            .diagnostics
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("\n"));
    }
    let mut program = parsed.program;
    let semantic = SemanticBuilder::new().build(&program).semantic;
    let scoping = semantic.into_scoping();
    // The classic runtime, `React.createElement`, as the web's sucrase is told.
    let mut options = TransformOptions::default();
    options.jsx.runtime = JsxRuntime::Classic;
    Transformer::new(&allocator, Path::new("artifact.tsx"), &options)
        .build_with_scoping(scoping, &mut program);
    let code = Codegen::new().build(&program).code;
    Ok(format!("{code}\n{MOUNT}"))
}

/// The script that mounts what the block exported (or `App`, `Component`,
/// `Demo`), as the web's fallback.
const MOUNT: &str = "if (typeof window.__DefaultExport !== \"undefined\") {\n  \
                     window.__mountArtifact(window.__DefaultExport);\n} else if (typeof App !== \
                     \"undefined\") {\n  window.__mountArtifact(App);\n} else if (typeof \
                     Component !== \"undefined\") {\n  window.__mountArtifact(Component);\n} else \
                     if (typeof Demo !== \"undefined\") {\n  window.__mountArtifact(Demo);\n} \
                     else {\n  document.getElementById(\"root\").innerHTML =\n    '<p \
                     style=\"color:#6B685E;font-size:13px\">Define <code>export default function \
                     App()</code> to preview this React component.</p>';\n}";

/// Drops the block's `import`s and rewrites its `export`s, so it runs in the
/// page without a bundler (as the web does): `export default function App`
/// stays a function named `App` that is also `window.__DefaultExport`, any
/// other `export default X` becomes `window.__DefaultExport = X`, and an
/// `export` before a declaration goes.
#[must_use]
pub fn rewrite_module(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut default_name: Option<String> = None;
    let mut lines = source.lines().peekable();
    while let Some(line) = lines.next() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("import ")
            && (trimmed.starts_with("import \"")
                || trimmed.starts_with("import '")
                || trimmed.contains(" from "))
        {
            continue;
        }
        if trimmed.starts_with("import ") {
            // A statement across lines: drop until the line that ends it.
            for more in lines.by_ref() {
                if more.contains(" from ") || more.trim_end().ends_with(';') {
                    break;
                }
            }
            continue;
        }
        let line = if let Some(rest) = trimmed.strip_prefix("export default function ") {
            let name: String = rest
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '$')
                .collect();
            if !name.is_empty() {
                default_name = Some(name.clone());
            }
            line.replacen("export default function ", "function ", 1)
        } else if trimmed.starts_with("export default ") {
            line.replacen("export default ", "window.__DefaultExport = ", 1)
        } else {
            line.replacen("export ", "", 1)
        };
        out.push_str(&line);
        out.push('\n');
    }
    if let Some(name) = default_name {
        out.push_str("\nwindow.__DefaultExport = ");
        out.push_str(&name);
        out.push(';');
    }
    out
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn test_should_rewrite_a_module_for_the_page() {
        let rewritten = rewrite_module(
            "import React, { useState } from \"react\";\nimport \"./styles.css\";\nexport default \
             function App() {\n  return <h1>Hi</h1>;\n}\nexport const x = 1;\n",
        );
        assert!(!rewritten.contains("import "), "{rewritten}");
        assert!(rewritten.contains("function App()"), "{rewritten}");
        assert!(
            rewritten.contains("window.__DefaultExport = App;"),
            "{rewritten}"
        );
        assert!(rewritten.contains("const x = 1;"), "{rewritten}");
        let other = rewrite_module("export default () => <b>x</b>;\n");
        assert!(other.contains("window.__DefaultExport = () =>"), "{other}");
    }

    #[test]
    fn test_should_compile_react_as_sucrase_does() {
        let js = compile_react(
            "import React from \"react\";\nexport default function App() {\n  const [n, setN] = \
             React.useState(0);\n  return <button onClick={() => setN(n + 1)}>{n}</button>;\n}\n",
        )
        .unwrap();
        assert!(js.contains("React.createElement"), "{js}");
        assert!(!js.contains("<button"), "{js}");
        assert!(
            js.contains("window.__mountArtifact(window.__DefaultExport)"),
            "{js}"
        );
        assert!(compile_react("export default <").is_err());
    }

    #[test]
    fn test_should_escape_every_case_of_a_closing_script_tag() {
        assert_eq!(
            escape_close_script("'</SCRIPT>' + \"</ScRiPt\" + '</script>'"),
            "'<\\/SCRIPT>' + \"<\\/ScRiPt\" + '<\\/script>'"
        );
        assert_eq!(
            escape_close_script("<script>1 < 2</script>"),
            "<script>1 < 2<\\/script>"
        );
        assert_eq!(escape_close_script("no tags, é\n"), "no tags, é\n");
        assert_eq!(escape_close_script("</"), "</");
    }

    #[test]
    fn test_should_tell_a_pages_phase_from_its_console_lines() {
        assert!(is_load_phase(r#"{"phase":"dom"}"#));
        assert!(is_load_phase(r#"{"phase":"load"}"#));
        assert!(!is_load_phase(r#"{"level":"log","text":"hi"}"#));
        assert!(!is_load_phase(r#"{"phase":"other"}"#));
        assert!(!is_load_phase("not json"));
        assert!(CONSOLE_BRIDGE.contains("phase(\"dom\")"));
        assert!(CONSOLE_BRIDGE.contains("phase(\"load\")"));
    }

    #[test]
    fn test_should_build_the_pages_the_web_does() {
        let html = Artifact::of(
            "html",
            "<!doctype html><html><head><title>t</title></head><body></body></html>",
        )
        .unwrap()
        .document()
        .unwrap();
        assert!(
            html.contains("<title>t</title><script>") || html.contains("<script>\n(function"),
            "{html}"
        );
        assert!(html.contains("window.nsh.postMessage"), "{html}");
        let fragment = Artifact::of("html", "<p>hi</p>")
            .unwrap()
            .document()
            .unwrap();
        assert!(fragment.contains("<body><p>hi</p></body>"), "{fragment}");
        let react = Artifact::of("tsx", "export default function App() { return <i>x</i>; }")
            .unwrap()
            .document()
            .unwrap();
        assert!(react.contains(OFFLINE_REACT_RUNTIME.trim()));
        assert!(react.contains("React.createElement"));
        assert!(!Artifact::of("css", ".a{}").unwrap().opens_by_itself());
        // An SVG block is a document too (the web's: centered, with the
        // console bridge), not a drawing of its own.
        let svg = Artifact::of("svg", "<svg><circle r='1'/></svg>")
            .unwrap()
            .document()
            .unwrap();
        assert!(svg.contains("window.nsh.postMessage"), "{svg}");
        assert!(svg.contains("justify-content: center;"), "{svg}");
        assert!(
            svg.contains("<body><svg><circle r='1'/></svg></body>"),
            "{svg}"
        );
        assert!(Artifact::of("python", "print(1)").is_none());
    }
}
