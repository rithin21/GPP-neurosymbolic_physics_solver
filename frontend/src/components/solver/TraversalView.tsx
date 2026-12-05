import * as React from "react";
import { ArrowDown, XCircle } from "lucide-react";
import { Badge } from "@/components/ui/primitives";
import type { Diagnosis } from "@/lib/api";
import { knownSymbols, uniqueKnowns } from "@/lib/diagnosis";
import { prettyEquation, prettyUnit } from "@/lib/presentation";
import { cn } from "@/lib/utils";
import { SectionLabel } from "./SectionLabel";

/** Visual walk through the knowledge graph for an attempt that stopped short. */
export function TraversalView({ diagnosis }: { diagnosis: Diagnosis }) {
  const knowns = uniqueKnowns(diagnosis);
  const known = knownSymbols(diagnosis);
  const target = diagnosis.target;

  return (
    <div>
      <SectionLabel>Graph traversal</SectionLabel>
      <div className="space-y-1.5">
        <Stage title="Start from the known quantities">
          <div className="flex flex-wrap gap-1.5">
            {knowns.length === 0 && <span className="text-xs text-muted-foreground">none</span>}
            {knowns.map((k) => (
              <Badge key={k.symbol} variant="success">
                {k.symbol} = {k.value} {prettyUnit(k.unit)}
              </Badge>
            ))}
          </div>
        </Stage>

        <StageArrow />
        <Stage title="Apply constraints from the wording">
          {diagnosis.constraints_fired.length === 0 ? (
            <p className="text-xs text-muted-foreground">No trigger phrase matched, so nothing extra is implied.</p>
          ) : (
            <div className="flex flex-wrap gap-1.5">
              {diagnosis.constraints_fired.map((c) => (
                <Badge key={c.id} variant="secondary">{c.name}</Badge>
              ))}
            </div>
          )}
        </Stage>

        {diagnosis.derived.length > 0 && (
          <>
            <StageArrow />
            <Stage title="Derive what the known quantities allow">
              <ul className="space-y-1 text-xs">
                {diagnosis.derived.map((d) => (
                  <li key={d.symbol}>
                    <code>{prettyEquation(d.equation.expression)}</code>
                    {" → "}
                    <span className="font-medium">{d.symbol}</span>
                    <span className="text-muted-foreground"> ({d.equation.name})</span>
                  </li>
                ))}
              </ul>
            </Stage>
          </>
        )}

        <StageArrow />
        <Stage title={`Equations that contain ${target.symbol} (${target.name})`}>
          <ul className="space-y-2">
            {diagnosis.candidate_equations.map((c) => (
              <li key={c.id} className={cn("rounded-md border bg-card p-2.5 text-xs", !c.usable && "opacity-60")}>
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-medium">{c.name}</span>
                  {c.law && <Badge variant="outline">{c.law.name}</Badge>}
                  {!c.usable && <Badge variant="outline">doesn't apply to this situation</Badge>}
                </div>
                <code className="mt-1.5 block">{prettyEquation(c.expression)}</code>
                <div className="mt-1.5 flex flex-wrap gap-1.5">
                  {c.symbols.map((s) => (
                    <SymbolStatus key={s} symbol={s} isTarget={s === target.symbol} isKnown={known.has(s)} />
                  ))}
                </div>
              </li>
            ))}
          </ul>
        </Stage>

        <StageArrow />
        <div className="flex items-center gap-2 rounded-md border border-red-500/30 bg-red-500/5 px-3 py-2 text-xs">
          <XCircle className="h-4 w-4 shrink-0 text-red-600" />
          <span>
            Stopped: every route to <span className="font-medium">{target.symbol}</span> has a missing
            quantity, so no verified answer exists.
          </span>
        </div>
      </div>
    </div>
  );
}

function SymbolStatus({ symbol, isTarget, isKnown }: { symbol: string; isTarget: boolean; isKnown: boolean }) {
  const [variant, label] = isTarget
    ? (["warning", "wanted"] as const)
    : isKnown
      ? (["success", "known"] as const)
      : (["danger", "missing"] as const);
  return (
    <Badge variant={variant}>
      {symbol} · {label}
    </Badge>
  );
}

function Stage({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="rounded-md border bg-card/60 px-3 py-2">
      <p className="mb-1.5 text-xs font-medium">{title}</p>
      {children}
    </div>
  );
}

function StageArrow() {
  return (
    <div className="flex justify-center">
      <ArrowDown className="h-3.5 w-3.5 text-muted-foreground" />
    </div>
  );
}
