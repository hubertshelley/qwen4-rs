//! Where a reply's code blocks run, as the web Studio's do: the server's
//! sandbox for Python, Bash, Rust and Node (`POST /v1/sandbox/run`), and a
//! page of our own for JavaScript and TypeScript — the web runs those in a
//! browser Worker; the client runs them in a hidden web view's Worker, with
//! the types stripped in-process by oxc (the web's sucrase).

use std::path::Path;

use oxc_allocator::Allocator;
use oxc_codegen::Codegen;
use oxc_parser::Parser;
use oxc_semantic::SemanticBuilder;
use oxc_span::SourceType;
use oxc_transformer::{TransformOptions, Transformer};
use serde::{Deserialize, Serialize};

use crate::api::client::{self, ApiResult};

/// The languages the server runs in its sandbox, as the web Studio's
/// `SERVER_SCRIPT_LANGS`, each as the code block names it.
pub const SERVER_LANGUAGES: [&str; 10] = [
    "python", "py", "python3", "bash", "sh", "shell", "zsh", "rust", "rs", "node",
];

/// The languages the page runs in its worker, as the web Studio's
/// `BROWSER_SCRIPT_LANGS`.
pub const BROWSER_LANGUAGES: [&str; 5] = ["javascript", "js", "mjs", "typescript", "ts"];

/// The languages whose types are stripped before they run.
pub const TYPESCRIPT_LANGUAGES: [&str; 2] = ["typescript", "ts"];

/// How long a run may take before the sandbox stops it.
pub const TIMEOUT_MS: u64 = 15_000;

/// How long the page's worker may take before it is terminated, as the web's.
pub const BROWSER_TIMEOUT_MS: u64 = 5_000;

/// The body of `POST /v1/sandbox/run`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SandboxRunRequest<'a> {
    /// The language, as the code block names it.
    pub language: &'a str,
    /// The script.
    pub code: &'a str,
    /// How long it may take.
    pub timeout_ms: u64,
}

/// What one run produced.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SandboxRun {
    /// The language it ran as.
    pub language: String,
    /// What ran it (`python3`, `bash`, `cargo`...).
    pub runtime: String,
    /// Whether it ran inside the OS sandbox.
    pub sandboxed: bool,
    /// How it ended, when it ended itself.
    pub exit_code: Option<i32>,
    /// Whether the sandbox stopped it.
    pub timed_out: bool,
    /// How long it took.
    pub duration_ms: u64,
    /// What it wrote out.
    pub stdout: String,
    /// What it wrote to its error stream.
    pub stderr: String,
    /// Whether an output stream was cut at the capture cap.
    pub truncated: bool,
}

/// Whether a block in `language` runs anywhere, as the web Studio's
/// `isRunnableLang` asks (then Run shows for it).
#[must_use]
pub fn is_runnable(language: &str) -> bool {
    runs(language) || runs_in_browser(language)
}

/// Whether the server's sandbox runs `language`.
#[must_use]
pub fn runs(language: &str) -> bool {
    let language = language.trim().to_ascii_lowercase();
    SERVER_LANGUAGES.contains(&language.as_str())
}

/// Whether the server's sandbox can run `language`, as the web Studio's
/// `canRunOnServer` asks: its script languages, and JavaScript's Node.
#[must_use]
pub fn runs_on_server(language: &str) -> bool {
    let language = language.trim().to_ascii_lowercase();
    runs(&language) || matches!(language.as_str(), "javascript" | "js" | "mjs")
}

/// Whether a block in `language` runs in both places, so the reply offers
/// the web's Execution runtime choice (Browser or Node Sandbox).
#[must_use]
pub fn chooses_runtime(language: &str) -> bool {
    runs_in_browser(language) && runs_on_server(language)
}

/// The file extension a code block in `language` saves as.
#[must_use]
pub fn extension(language: &str) -> &'static str {
    match language.trim().to_ascii_lowercase().as_str() {
        "python" | "py" | "python3" => "py",
        "bash" | "sh" | "shell" | "zsh" => "sh",
        "rust" | "rs" => "rs",
        "javascript" | "js" | "mjs" => "js",
        "typescript" | "ts" => "ts",
        "jsx" => "jsx",
        "tsx" => "tsx",
        "html" | "htm" => "html",
        "svg" => "svg",
        "css" => "css",
        "json" => "json",
        "markdown" | "md" => "md",
        "sql" => "sql",
        "toml" => "toml",
        "yaml" | "yml" => "yml",
        "xml" => "xml",
        "c" => "c",
        "cpp" | "c++" => "cpp",
        "java" => "java",
        "go" => "go",
        _ => "txt",
    }
}

/// Whether the page's worker runs `language`, as the web's browser sandbox
/// does.
#[must_use]
pub fn runs_in_browser(language: &str) -> bool {
    let language = language.trim().to_ascii_lowercase();
    BROWSER_LANGUAGES.contains(&language.as_str())
}

/// What the page's worker answers: whether the script ended, what it wrote.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BrowserRun {
    /// Whether the script ended without throwing.
    pub ok: bool,
    /// Whether the worker was terminated at the time limit.
    pub timed_out: bool,
    /// What it wrote out.
    pub stdout: String,
    /// What it wrote to its error stream, or why it failed.
    pub stderr: String,
}

/// Strips the types of a TypeScript block, as the web's sucrase does: no
/// type checking, syntax only.
///
/// # Errors
///
/// The parser's words for a block that does not parse.
pub fn strip_typescript(source: &str) -> Result<String, String> {
    let allocator = Allocator::default();
    let parsed = Parser::new(&allocator, source, SourceType::ts()).parse();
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
    let options = TransformOptions::default();
    Transformer::new(&allocator, Path::new("block.ts"), &options)
        .build_with_scoping(scoping, &mut program);
    Ok(Codegen::new().build(&program).code)
}

/// The page that runs scripts: the web Studio's worker bootstrap
/// (`apps/studio/src/sandbox.ts`), with `__tensaRun(source, timeoutMs)`
/// answering `{ ok, timedOut, stdout, stderr }`. A worker that cannot be
/// made runs the same wrapper in the page itself (then a stuck script is
/// ended by reloading the page).
pub const SANDBOX_HTML: &str = r#"<!doctype html>
<html><head><meta charset="utf-8"><title>tensa script sandbox</title></head>
<body><script>
(function () {
  const fmt = (v) => {
    if (typeof v === "string") return v;
    try { return JSON.stringify(v, null, 2); } catch { return String(v); }
  };
  const BOOT = `
    const logs = [];
    const errs = [];
    const fmt = (v) => {
      if (typeof v === "string") return v;
      try { return JSON.stringify(v, null, 2); } catch { return String(v); }
    };
    self.console = {
      log: (...a) => logs.push(a.map(fmt).join(" ")),
      info: (...a) => logs.push(a.map(fmt).join(" ")),
      debug: (...a) => logs.push(a.map(fmt).join(" ")),
      warn: (...a) => errs.push("[warn] " + a.map(fmt).join(" ")),
      error: (...a) => errs.push(a.map(fmt).join(" ")),
      assert: (cond, ...a) => { if (!cond) errs.push("Assertion failed: " + a.map(fmt).join(" ")); },
    };
    self.fetch = () => Promise.reject(new Error("Network access disabled in the sandbox"));
    self.importScripts = () => { throw new Error("importScripts disabled in the sandbox"); };
    self.onmessage = async (ev) => {
      const { source } = JSON.parse(ev.data);
      try {
        const AsyncFunction = Object.getPrototypeOf(async function(){}).constructor;
        const ret = await new AsyncFunction(source)();
        if (ret !== undefined) logs.push(fmt(ret));
        self.postMessage({ ok: true, stdout: logs.join("\\n"), stderr: errs.join("\\n") });
      } catch (e) {
        errs.push(e && e.stack ? String(e.stack) : String(e));
        self.postMessage({ ok: false, stdout: logs.join("\\n"), stderr: errs.join("\\n") });
      }
    };
  `;
  const timedOut = (timeoutMs) => ({
    ok: false,
    timedOut: true,
    stdout: "",
    stderr: "Execution timed out after " + timeoutMs + " ms",
  });
  function inline(source, timeoutMs) {
    return new Promise((resolve) => {
      const logs = [];
      const errs = [];
      const names = ["log", "info", "debug", "warn", "error"];
      const orig = {};
      for (const n of names) {
        orig[n] = console[n].bind(console);
        console[n] = (...a) => (n === "error" || n === "warn" ? errs : logs)
          .push((n === "warn" ? "[warn] " : "") + a.map(fmt).join(" "));
      }
      let settled = false;
      const done = (result) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        for (const n of names) console[n] = orig[n];
        resolve(result);
      };
      const timer = setTimeout(() => done(timedOut(timeoutMs)), timeoutMs);
      (async () => {
        try {
          const AsyncFunction = Object.getPrototypeOf(async function(){}).constructor;
          const ret = await new AsyncFunction(source)();
          if (ret !== undefined) logs.push(fmt(ret));
          done({ ok: true, timedOut: false, stdout: logs.join("\n"), stderr: errs.join("\n") });
        } catch (e) {
          errs.push(e && e.stack ? String(e.stack) : String(e));
          done({ ok: false, timedOut: false, stdout: logs.join("\n"), stderr: errs.join("\n") });
        }
      })();
    });
  }
  globalThis.__tensaRun = (source, timeoutMs) => new Promise((resolve) => {
    let worker;
    try {
      const url = URL.createObjectURL(new Blob([BOOT], { type: "application/javascript" }));
      worker = new Worker(url);
      URL.revokeObjectURL(url);
    } catch (e) {
      resolve(inline(source, timeoutMs));
      return;
    }
    let settled = false;
    const done = (result) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      worker.terminate();
      resolve(result);
    };
    const timer = setTimeout(() => done(timedOut(timeoutMs)), timeoutMs);
    worker.onmessage = (ev) => done({
      ok: ev.data.ok,
      timedOut: false,
      stdout: ev.data.stdout || "",
      stderr: ev.data.stderr || "",
    });
    worker.onerror = (ev) => done({
      ok: false,
      timedOut: false,
      stdout: "",
      stderr: String((ev && ev.message) || ev),
    });
    worker.postMessage(JSON.stringify({ source }));
  });
})();
</script></body></html>
"#;

/// Runs `code` in `language` once, in the server's sandbox.
///
/// # Errors
///
/// [`client::ApiError::Network`], [`client::ApiError::Http`] or
/// [`client::ApiError::Encode`].
pub async fn run(language: &str, code: &str) -> ApiResult<SandboxRun> {
    let body = client::json(&SandboxRunRequest {
        language: language.trim(),
        code,
        timeout_ms: TIMEOUT_MS,
    })?;
    client::write("POST", "/v1/sandbox/run", &body).await
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn test_should_know_what_the_sandbox_runs_and_how_it_is_saved() {
        assert!(runs("Python"));
        assert!(runs("bash"));
        assert!(runs("rs"));
        assert!(!runs("json"));
        assert!(runs_on_server("javascript"));
        assert!(runs_on_server("mjs"));
        assert!(runs_on_server("python"));
        assert!(!runs_on_server("typescript"));
        assert!(chooses_runtime("js"));
        assert!(!chooses_runtime("ts"));
        assert!(!chooses_runtime("python"));
        assert!(is_runnable("TypeScript"));
        assert!(!is_runnable("html"));
        assert!(!is_runnable("json"));
        assert_eq!(extension("python3"), "py");
        assert_eq!(extension("TSX"), "tsx");
        assert_eq!(extension("brainfuck"), "txt");
    }

    #[test]
    fn test_should_strip_typescript_as_sucrase_does() {
        let stripped = strip_typescript(
            "interface P { x: number }\nconst f = (a: number): number => a as \
             number;\nconsole.log(f(1));",
        )
        .unwrap();
        assert!(!stripped.contains("number"), "{stripped}");
        assert!(!stripped.contains("interface"), "{stripped}");
        assert!(stripped.contains("const f = (a) => a;"), "{stripped}");
        assert!(stripped.contains("console.log(f(1));"), "{stripped}");
        let error = strip_typescript("const x: = 1;").unwrap_err();
        assert!(error.contains("Unexpected"), "{error}");
        assert!(runs_in_browser("TypeScript"));
        assert!(runs_in_browser("mjs"));
        assert!(!runs_in_browser("python"));
    }

    #[test]
    fn test_should_read_a_run() {
        let run: SandboxRun = serde_json::from_str(
            r#"{"language":"python","runtime":"python3","sandboxed":true,"exitCode":0,"timedOut":false,"durationMs":42,"stdout":"hi\n","stderr":"","truncated":false}"#,
        )
        .unwrap();
        assert_eq!(run.exit_code, Some(0));
        assert_eq!(run.stdout, "hi\n");
    }
}
