/**
 * Solver page: a chat of questions and verified answers.
 *
 *   useSolverTurns          state + API calls          hooks/useSolverTurns.ts
 *   SampleQuestions         empty state                components/solver/
 *   TurnView -> AnswerCard  one question and its answer
 *   Composer                the input box
 */

import * as React from "react";
import { Network } from "lucide-react";
import { Switch } from "@/components/ui/primitives";
import { Composer } from "@/components/solver/Composer";
import { SampleQuestions } from "@/components/solver/SampleQuestions";
import { TurnView } from "@/components/solver/TurnView";
import { useSolverTurns } from "@/hooks/useSolverTurns";

export default function Solver() {
  const { turns, ask } = useSolverTurns();
  const [showGraph, setShowGraph] = React.useState(false);
  const bottomRef = React.useRef<HTMLDivElement>(null);

  React.useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [turns]);

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-3xl font-bold tracking-tight">Problem solver</h1>
          <p className="mt-1 text-muted-foreground">
            Motion in a Straight Line · every answer is symbolically verified before you see it
          </p>
        </div>

        {/* Refined answer by default, the raw knowledge-graph path on demand. */}
        <label className="flex cursor-pointer items-center gap-3 rounded-lg border bg-card px-4 py-2.5">
          <Network className="h-4 w-4 text-muted-foreground" />
          <span className="text-sm font-medium">Show reasoning graph</span>
          <Switch checked={showGraph} onCheckedChange={setShowGraph} />
        </label>
      </div>

      {turns.length === 0 && <SampleQuestions onPick={ask} />}

      <div className="space-y-5">
        {turns.map((turn) => (
          <TurnView key={turn.id} turn={turn} showGraph={showGraph} />
        ))}
        <div ref={bottomRef} />
      </div>

      <Composer onSubmit={ask} />
    </div>
  );
}
