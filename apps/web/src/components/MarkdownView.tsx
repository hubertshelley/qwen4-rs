import { Check, Copy } from "lucide-react";
import { useState, type ReactNode } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

function CodeBlock({
  className,
  children,
}: {
  className?: string;
  children: ReactNode;
}) {
  const [copied, setCopied] = useState(false);
  const match = /language-([\w-]+)/.exec(className ?? "");
  const lang = match?.[1] ?? "text";
  const raw = String(children).replace(/\n$/, "");

  const handleCopy = () => {
    void navigator.clipboard.writeText(raw);
    setCopied(true);
    setTimeout(() => setCopied(false), 1600);
  };

  return (
    <div className="my-3 overflow-hidden rounded-xl border border-black/10 bg-[#0d0d0d] text-[#ececec] dark:border-white/10">
      <div className="flex items-center justify-between bg-[#1a1a1a] px-3.5 py-1.5 text-xs text-neutral-400">
        <span className="font-mono lowercase">{lang}</span>
        <button
          type="button"
          onClick={handleCopy}
          className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-neutral-400 transition hover:bg-white/10 hover:text-white"
        >
          {copied ? (
            <>
              <Check className="h-3.5 w-3.5 text-emerald-400" />
              <span>Copied</span>
            </>
          ) : (
            <>
              <Copy className="h-3.5 w-3.5" />
              <span>Copy code</span>
            </>
          )}
        </button>
      </div>
      <pre className="overflow-x-auto p-3.5 text-[13px] leading-relaxed">
        <code>{raw}</code>
      </pre>
    </div>
  );
}

export function MarkdownView({ content }: { content: string }) {
  return (
    <div className="markdown-body break-words text-[15px]">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          pre({ children }) {
            return <>{children}</>;
          },
          code({ node: _node, className, children, ...rest }) {
            void _node;
            const isBlock =
              Boolean(className?.startsWith("language-")) ||
              String(children).includes("\n");
            if (isBlock) {
              return <CodeBlock className={className}>{children}</CodeBlock>;
            }
            return (
              <code
                className="rounded-md bg-black/10 px-1.5 py-0.5 text-[13px] dark:bg-white/10"
                {...rest}
              >
                {children}
              </code>
            );
          },
          a({ node: _node, href, children, ...rest }) {
            void _node;
            return (
              <a
                href={href}
                target="_blank"
                rel="noopener noreferrer"
                className="underline decoration-neutral-400 underline-offset-2 hover:opacity-80"
                {...rest}
              >
                {children}
              </a>
            );
          },
        }}
      >
        {content}
      </ReactMarkdown>
    </div>
  );
}
