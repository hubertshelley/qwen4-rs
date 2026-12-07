import { Check, Copy } from "lucide-react";
import { useState, type ReactNode } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { copyTextToClipboard } from "../clipboard";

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
    void copyTextToClipboard(raw).then((ok) => {
      if (!ok) return;
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    });
  };

  return (
    <div className="my-3.5 overflow-hidden rounded-xl border border-[#E5E2D9] bg-[#1C1B19] text-[#F4F3EE] dark:border-[#3D3C38]">
      <div className="flex items-center justify-between border-b border-white/10 bg-[#262522] px-3.5 py-1.5 font-sans text-xs text-[#A6A39A]">
        <span className="font-mono lowercase">{lang}</span>
        <button
          type="button"
          onClick={handleCopy}
          className="inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-[#A6A39A] transition hover:bg-white/10 hover:text-[#F4F3EE]"
        >
          {copied ? (
            <>
              <Check className="h-3.5 w-3.5 text-[#D97757]" />
              <span>Copied</span>
            </>
          ) : (
            <>
              <Copy className="h-3.5 w-3.5" />
              <span>Copy</span>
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
    <div className="markdown-body break-words text-[15.5px]">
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
                className="rounded-md bg-[#EDEBE2] px-1.5 py-0.5 text-[13px] text-[#141413] dark:bg-[#353430] dark:text-[#F4F3EE]"
                {...rest}
              >
                {children}
              </code>
            );
          },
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
        }}
      >
        {content}
      </ReactMarkdown>
    </div>
  );
}
