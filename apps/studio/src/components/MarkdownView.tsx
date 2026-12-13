import { createContext, memo, useContext, useMemo } from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import { CodeArtifact } from "./CodeArtifact";

interface ArtifactRenderContextValue {
  apiKey: string;
  isStreaming: boolean;
}

const ArtifactRenderContext = createContext<ArtifactRenderContextValue>({
  apiKey: "",
  isStreaming: false,
});

const REMARK_PLUGINS = [remarkGfm];

const MarkdownCodeBlock: NonNullable<Components["code"]> =
  function MarkdownCodeBlock({ node: _node, className, children, ...rest }) {
    void _node;
    const { apiKey, isStreaming } = useContext(ArtifactRenderContext);
    const match = /language-([\w-]+)/.exec(className ?? "");
    const raw = String(children).replace(/\n$/, "");
    const isBlock = Boolean(match) || String(children).includes("\n");
    if (isBlock) {
      return (
        <CodeArtifact
          lang={match?.[1] ?? "text"}
          code={raw}
          apiKey={apiKey}
          isStreaming={isStreaming}
        />
      );
    }
    return (
      <code
        className="rounded-md bg-[#EDEBE2] px-1.5 py-0.5 text-[13px] text-[#141413] dark:bg-[#353430] dark:text-[#F4F3EE]"
        {...rest}
      >
        {children}
      </code>
    );
  };

// Module-level stable component map so React never unmounts and remounts
// `<CodeArtifact>` (and its sandboxed preview `<iframe>`) on parent re-renders.
const MARKDOWN_COMPONENTS: Components = {
  pre({ children }) {
    return <>{children}</>;
  },
  code: MarkdownCodeBlock,
  table({ node: _node, children, ...rest }) {
    void _node;
    return (
      <div className="my-3.5 overflow-x-auto">
        <table {...rest}>{children}</table>
      </div>
    );
  },
  a({ node: _node, href, children, ...rest }) {
    void _node;
    return (
      <a
        href={href}
        target="_blank"
        rel="noopener noreferrer"
        className="text-[#C66647] underline decoration-[#D97757]/50 underline-offset-2 transition hover:decoration-[#D97757] dark:text-[#E3886A]"
        {...rest}
      >
        {children}
      </a>
    );
  },
};

export const MarkdownView = memo(function MarkdownView({
  content,
  apiKey = "",
  isStreaming = false,
}: {
  content: string;
  apiKey?: string;
  isStreaming?: boolean;
}) {
  const ctxValue = useMemo(
    () => ({ apiKey, isStreaming }),
    [apiKey, isStreaming],
  );

  return (
    <ArtifactRenderContext.Provider value={ctxValue}>
      <div className="markdown-body break-words text-[15.5px]">
        <ReactMarkdown
          remarkPlugins={REMARK_PLUGINS}
          components={MARKDOWN_COMPONENTS}
        >
          {content}
        </ReactMarkdown>
      </div>
    </ArtifactRenderContext.Provider>
  );
});
