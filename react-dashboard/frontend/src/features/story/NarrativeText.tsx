/**
 * NarrativeText - Renders narrative text with optional markdown support
 */
import ReactMarkdown from 'react-markdown';

interface NarrativeTextProps {
  text: string;
  className?: string;
}

export default function NarrativeText({ text, className = '' }: NarrativeTextProps) {
  // If text contains markdown indicators (**, ##, -, etc.), render as markdown
  const hasMarkdown = /[*#\-|`]/.test(text);

  if (hasMarkdown) {
    return (
      <div className={`prose prose-sm dark:prose-invert max-w-none prose-emerald ${className}`}>
        <ReactMarkdown>{text}</ReactMarkdown>
      </div>
    );
  }

  // Otherwise render as plain paragraphs
  return (
    <div className={className}>
      {text.split('\n').filter(p => p.trim()).map((paragraph, idx) => (
        <p key={idx} className="text-sm text-[var(--text-secondary)] leading-relaxed mb-2 last:mb-0">
          {paragraph}
        </p>
      ))}
    </div>
  );
}
