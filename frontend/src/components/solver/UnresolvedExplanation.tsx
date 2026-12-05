import * as React from "react";
import { AlertCircle, Lightbulb } from "lucide-react";
import { Separator } from "@/components/ui/primitives";
import type { Diagnosis, NamedSymbol, Solution } from "@/lib/api";
import { blockingEquations, uniqueKnowns } from "@/lib/diagnosis";
import { formatNarration } from "@/lib/narration";
import { prettyEquation, prettyUnit, symbolName, unitHint } from "@/lib/presentation";
import { NarrationLines } from "./Explanation";
import { SectionLabel } from "./SectionLabel";

/** Student-facing "why I can't answer this", built from the graph traversal. */
export function UnresolvedExplanation({ solution }: { solution: Solution }) {
  const diagnosis = solution.diagnosis;
  const targetName = diagnosis?.target.name ?? symbolName(solution.answer.symbol);
  const lines = React.useMemo(() => formatNarration(solution.narration), [solution.narration]);

  // Without a diagnosis (a contradiction or failed check rather than missing
  // data) the backend's narration is the whole explanation.
  if (!diagnosis || diagnosis.target_reachable) {
    return (
      <div className="flex items-start gap-3">
        <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-amber-500" />
        <div className="min-w-0 flex-1">
          <p className="font-semibold text-amber-700">No verified answer for the {targetName}</p>
          <NarrationLines lines={lines} className="mt-2" />
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-4">
      <div className="flex items-start gap-3">
        <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-amber-500" />
        <div>
          <p className="font-semibold text-amber-700">Not enough information to find the {targetName}</p>
          <p className="mt-1 text-sm leading-relaxed text-muted-foreground">
            The maths isn't the problem: the question doesn't give enough information to pin down
            a single answer. Rather than guess a number, I stopped here and checked exactly
            what is missing.
          </p>
        </div>
      </div>

      <Separator />
      <div className="grid gap-4 sm:grid-cols-2">
        <WhatTheQuestionGives diagnosis={diagnosis} />
        <WhyThatIsNotEnough diagnosis={diagnosis} targetName={targetName} />
      </div>

      {diagnosis.suggestions.length > 0 && <HowToMakeItSolvable suggestions={diagnosis.suggestions} />}
    </div>
  );
}

function WhatTheQuestionGives({ diagnosis }: { diagnosis: Diagnosis }) {
  const knowns = uniqueKnowns(diagnosis);
  return (
    <div>
      <SectionLabel>What the question gives</SectionLabel>
      {knowns.length === 0 ? (
        <p className="text-sm text-muted-foreground">No numerical values could be read from the question.</p>
      ) : (
        <ul className="space-y-1 text-sm">
          {knowns.map((k) => (
            <li key={k.symbol} className="flex justify-between gap-3">
              <span className="text-muted-foreground">
                {k.name}
                {k.source === "implied" && <span className="text-xs"> (from the wording)</span>}
              </span>
              <span className="font-medium">{k.value} {prettyUnit(k.unit)}</span>
            </li>
          ))}
        </ul>
      )}
      {diagnosis.derived.length > 0 && (
        <p className="mt-2 text-xs text-muted-foreground">
          From these I could also work out the{" "}
          {diagnosis.derived.map((d) => d.name).join(", ")}, but that still wasn't enough.
        </p>
      )}
    </div>
  );
}

function WhyThatIsNotEnough({ diagnosis, targetName }: { diagnosis: Diagnosis; targetName: string }) {
  const blocking = blockingEquations(diagnosis);
  return (
    <div>
      <SectionLabel>Why that isn't enough</SectionLabel>
      {blocking.length === 0 ? (
        <p className="text-sm text-muted-foreground">
          None of the equations in this chapter can find the {targetName} from what is given.
        </p>
      ) : (
        <ul className="space-y-2 text-sm">
          {blocking.map((c) => (
            <li key={c.id}>
              <span className="font-medium">{c.name}</span>{" "}
              <code className="rounded bg-secondary px-1.5 py-0.5 text-xs">{prettyEquation(c.expression)}</code>
              <span className="block text-muted-foreground">
                also needs the {c.missing.map((m) => m.name).join(" and ")}
              </span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

const describeMissing = (group: NamedSymbol[]) => group.map((m) => `${m.name}${unitHint(m.symbol)}`).join(" and the ");

function HowToMakeItSolvable({ suggestions }: { suggestions: NamedSymbol[][] }) {
  return (
    <div className="flex items-start gap-3 rounded-lg border border-amber-500/30 bg-amber-500/5 p-3">
      <Lightbulb className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
      <div className="text-sm">
        <p className="font-medium">How to make it solvable</p>
        {suggestions.length === 1 ? (
          <p className="mt-1 text-muted-foreground">
            Add the {describeMissing(suggestions[0])} to the question, and I can solve it.
          </p>
        ) : (
          <>
            <p className="mt-1 text-muted-foreground">Add any one of these to the question, and I can solve it:</p>
            <ul className="mt-1 list-disc space-y-0.5 pl-5 text-muted-foreground">
              {suggestions.map((group, i) => (
                <li key={i}>the {describeMissing(group)}</li>
              ))}
            </ul>
          </>
        )}
      </div>
    </div>
  );
}
