import { Network } from "lucide-react";
import { Badge } from "@/components/ui/primitives";
import type { Solution } from "@/lib/api";
import { PHASE_STATUS_COLOR, phaseLabel, prettyEquation, prettyUnit } from "@/lib/presentation";
import { cn } from "@/lib/utils";
import { SectionLabel } from "./SectionLabel";
import { TraversalView } from "./TraversalView";

/** Developer view: node ids, the phase trace, retrieved cases. */
export function GraphTrace({ solution }: { solution: Solution }) {
  return (
    <div className="space-y-4 rounded-lg border bg-secondary/30 p-4">
      <div className="flex items-center gap-2">
        <Network className="h-4 w-4 text-muted-foreground" />
        <p className="text-sm font-semibold">Knowledge-graph path</p>
        <Badge variant="outline" className="ml-auto">developer view</Badge>
      </div>

      {solution.diagnosis && <TraversalView diagnosis={solution.diagnosis} />}
      {solution.steps.length > 0 && <SolutionSteps solution={solution} />}
      <PhaseTraceList solution={solution} />

      {solution.retrieved_cases.length > 0 && (
        <div>
          <SectionLabel>Retrieved cases</SectionLabel>
          <div className="flex flex-wrap gap-2">
            {solution.retrieved_cases.map((c) => (
              <Badge key={c.case_id} variant="outline">
                {c.case_id} · {c.score.toFixed(2)}
              </Badge>
            ))}
          </div>
        </div>
      )}

      {solution.unit_validation && (
        <p className="text-xs text-muted-foreground">
          <span className="font-semibold">Verification: </span>
          {solution.unit_validation.message}
        </p>
      )}
    </div>
  );
}

function SolutionSteps({ solution }: { solution: Solution }) {
  return (
    <div>
      <SectionLabel>Solution steps</SectionLabel>
      <ol className="space-y-2">
        {solution.steps.map((step, i) => (
          <li key={i} className="rounded-md border bg-card p-3 text-sm">
            <div className="flex flex-wrap items-center gap-2">
              <Badge variant="outline">{step.equation_node}</Badge>
              <Badge variant="outline">{step.law_node}</Badge>
            </div>
            <code className="mt-2 block text-xs">{prettyEquation(step.equation)}</code>
            <p className="mt-1 text-xs text-muted-foreground">
              {Object.entries(step.substitution).map(([k, v]) => `${k}=${v}`).join(", ")}
              {" → "}
              <span className="font-medium text-foreground">
                {step.solved_symbol} = {step.value} {prettyUnit(step.unit)}
              </span>
            </p>
          </li>
        ))}
      </ol>
    </div>
  );
}

function PhaseTraceList({ solution }: { solution: Solution }) {
  return (
    <div>
      <SectionLabel>Phase trace</SectionLabel>
      <ul className="space-y-1 font-mono text-xs">
        {solution.phase_trace.map((phase, i) => (
          <li key={i} className="flex gap-2">
            <span className={cn("w-16 shrink-0 font-semibold", PHASE_STATUS_COLOR[phase.status] ?? "")}>
              {phase.status}
            </span>
            <span className="w-44 shrink-0 text-muted-foreground">{phaseLabel(phase.phase)}</span>
            <span className="min-w-0 flex-1 break-words text-foreground/80">{phase.detail}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}
