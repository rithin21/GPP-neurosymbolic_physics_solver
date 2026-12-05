import * as React from "react";
import { ChevronDown } from "lucide-react";
import { Separator } from "@/components/ui/primitives";
import { formatNarration, type NarrationLine } from "@/lib/narration";
import { cn } from "@/lib/utils";

/** Collapsible step-by-step explanation, LaTeX stripped out. */
export function Explanation({ narration }: { narration: string }) {
  const [open, setOpen] = React.useState(false);
  const lines = React.useMemo(() => formatNarration(narration), [narration]);
  if (lines.length === 0) return null;

  return (
    <>
      <Separator />
      <button onClick={() => setOpen((v) => !v)} className="flex w-full items-center justify-between text-left">
        <span className="text-sm font-semibold">Step-by-step explanation</span>
        <ChevronDown className={cn("h-4 w-4 text-muted-foreground transition-transform", open && "rotate-180")} />
      </button>
      {open && <NarrationLines lines={lines} className="animate-fade-up" />}
    </>
  );
}

/** Renders formatted narration lines, each styled by its kind. */
export function NarrationLines({ lines, className }: { lines: NarrationLine[]; className?: string }) {
  return (
    <div className={cn("space-y-2", className)}>
      {lines.map((line, i) => (
        <NarrationLineView key={i} line={line} />
      ))}
    </div>
  );
}

function NarrationLineView({ line }: { line: NarrationLine }) {
  switch (line.kind) {
    case "heading":
      return <p className="pt-2 text-xs font-semibold uppercase tracking-wide text-muted-foreground">{line.text}</p>;
    case "math":
      return <code className="block rounded bg-secondary px-3 py-1.5 text-sm">{line.text}</code>;
    case "bullet":
      return (
        <p className="flex gap-2 text-sm leading-relaxed text-foreground/90">
          <span className="text-muted-foreground">•</span>
          <span>{line.text}</span>
        </p>
      );
    default:
      return <p className="text-sm leading-relaxed text-foreground/90">{line.text}</p>;
  }
}
