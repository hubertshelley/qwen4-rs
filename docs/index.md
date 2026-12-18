# Docs

Documentation that is not a spec: research memos under [`research/`](research/),
each answering one question with a runnable artefact or cited sources.

## Research

| Memo | Question | Outcome |
| ---- | -------- | ------- |
| [`research/spike-run-js-ts-code-blocks-natively.md`](research/spike-run-js-ts-code-blocks-natively.md) | How does a JS/TS code block run locally in the NSH client, where the web uses a browser Worker and `sucrase`? | GO-with-amendments: hidden NSH `web_view` + `ElementRef::evaluate` (JavaScriptCore worker), TypeScript stripped in-process by oxc 0.163 |
