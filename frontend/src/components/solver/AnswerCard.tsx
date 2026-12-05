import { CheckCircle2 } from "lucide-react";
import { Badge, Card, CardContent, Separator } from "@/components/ui/primitives";
import type { Solution } from "@/lib/api";
import { constraintName, equationName, prettyEquation, prettyUnit, symbolName } from "@/lib/presentation";
import { cn } from "@/lib/utils";
import { Explanation } from "./Explanation";
import { GraphTrace } from "./GraphTrace";
import { SectionLabel } from "./SectionLabel";
import { UnresolvedExplanation } from "./UnresolvedExplanation";

/**
 * The card for one solved (or declined) problem.
 * Student view by default; the raw graph path only when `showGraph`.
 */
export function AnswerCard({ solution, showGraph }: { solution: Solution; showGraph: boolean }) {
  const unresolved = solution.was_unresolved;

  return (
    <Card className={cn("max-w-3xl", unresolved && "border-amber-500/40")}>
      <CardContent className="space-y-4 p-5">
        {unresolved ? <UnresolvedExplanation solution={solution} /> : <VerifiedAnswer solution={solution} />}

        {/* On an unresolved attempt the explanation is already shown in full
            above, so there is nothing to expand. */}
        {!unresolved && solution.narration && <Explanation narration={solution.narration} />}

        {showGraph && <GraphTrace solution={solution} />}
      </CardContent>
    </Card>
  );
}

/** Answer headline, givens, method and wording constraints — no node ids. */
function VerifiedAnswer({ solution }: { solution: Solution }) {
  const { answer } = solution;
  const givens = Object.values(solution.extraction.quantities);
  const finalStep = solution.steps[solution.steps.length - 1];
  const constraintLabels = [...new Set(solution.applied_constraints.map(constraintName))];

  return (
    <>
      <div className="flex items-baseline gap-3">
        <CheckCircle2 className="h-5 w-5 shrink-0 translate-y-1 text-emerald-500" />
        <div>
          <p className="text-xs font-medium uppercase tracking-wide text-muted-foreground">{symbolName(answer.symbol)}</p>
          <p className="text-3xl font-bold tracking-tight">
            {answer.value} <span className="text-xl text-muted-foreground">{prettyUnit(answer.unit)}</span>
          </p>
        </div>
        {solution.unit_validation?.is_valid && (
          <Badge variant="success" className="ml-auto">Verified</Badge>
        )}
      </div>

      <Separator />
      <div className="grid gap-4 sm:grid-cols-2">
        <div>
          <SectionLabel>Given</SectionLabel>
          <ul className="space-y-1 text-sm">
            {givens.map((q) => (
              <li key={q.symbol} className="flex justify-between gap-3">
                <span className="text-muted-foreground">{symbolName(q.symbol)}</span>
                <span className="font-medium">{q.value} {prettyUnit(q.unit)}</span>
              </li>
            ))}
          </ul>
        </div>
        <div>
          <SectionLabel>Method</SectionLabel>
          {finalStep && (
            <>
              <p className="text-sm font-medium">{equationName(finalStep.equation_node)}</p>
              <code className="mt-1 block rounded bg-secondary px-2 py-1 text-sm">
                {prettyEquation(finalStep.equation)}
              </code>
            </>
          )}
        </div>
      </div>

      {constraintLabels.length > 0 && (
        <div>
          <SectionLabel>What the wording told us</SectionLabel>
          <div className="flex flex-wrap gap-2">
            {constraintLabels.map((label) => (
              <Badge key={label} variant="secondary">{label}</Badge>
            ))}
          </div>
        </div>
      )}
    </>
  );
}
