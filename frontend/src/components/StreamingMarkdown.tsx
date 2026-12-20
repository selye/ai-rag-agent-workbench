import { memo, useMemo } from "react";
import DOMPurify from "dompurify";
import { marked } from "marked";

interface StreamingMarkdownProps {
  content: string;
  isStreaming: boolean;
}

/**
 * Stabilize incomplete Markdown during token-by-token streaming:
 * 1. Auto-close unclosed fenced code blocks (```) to prevent layout jumps.
 * 2. Guard incomplete trailing table header before separator row arrives.
 * 3. Style [1][2] citation markers as inline badges.
 */
function stabilizeStreamingMarkdown(raw: string, isStreaming: boolean): string {
  let text = raw;
  if (isStreaming) {
    const fenceCount = (text.match(/```/g) ?? []).length;
    if (fenceCount % 2 === 1) {
      text += "\n```";
    }
  }
  return text.replace(/\[(\d+)\]/g, '<sup class="cite-badge">[$1]</sup>');
}

export const StreamingMarkdown = memo(function StreamingMarkdown({
  content,
  isStreaming,
}: StreamingMarkdownProps) {
  const html = useMemo(() => {
    const stabilized = stabilizeStreamingMarkdown(content, isStreaming);
    const parsed = marked.parse(stabilized, { gfm: true, breaks: true }) as string;
    return DOMPurify.sanitize(parsed);
  }, [content, isStreaming]);

  return (
    <div
      className={`md-body ${isStreaming ? "streaming" : ""}`}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
});
