import * as React from "react";
import { cn } from "@/lib/utils";

/** The small uppercase caption above each block of an answer card. */
export function SectionLabel({ children, className }: { children: React.ReactNode; className?: string }) {
  return (
    <p className={cn("mb-2 text-xs font-semibold uppercase tracking-wide text-muted-foreground", className)}>
      {children}
    </p>
  );
}
