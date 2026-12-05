import { Loader2, XCircle } from "lucide-react";
import { Card, CardContent } from "@/components/ui/primitives";
import type { Turn } from "@/hooks/useSolverTurns";
import { AnswerCard } from "./AnswerCard";

/** One question bubble plus whatever came back: pending, error, or answer. */
export function TurnView({ turn, showGraph }: { turn: Turn; showGraph: boolean }) {
  return (
    <div className="space-y-3 animate-fade-up">
      <div className="flex justify-end">
        <div className="max-w-2xl rounded-2xl rounded-br-sm bg-primary px-4 py-2.5 text-primary-foreground">
          {turn.question}
        </div>
      </div>

      {turn.pending && (
        <Card className="max-w-3xl">
          <CardContent className="flex items-center gap-3 p-5 text-muted-foreground">
            <Loader2 className="h-4 w-4 animate-spin" />
            <span className="text-sm">Extracting quantities, solving, verifying…</span>
          </CardContent>
        </Card>
      )}

      {turn.error && (
        <Card className="max-w-3xl border-destructive/40">
          <CardContent className="flex items-start gap-3 p-5">
            <XCircle className="mt-0.5 h-5 w-5 shrink-0 text-destructive" />
            <div>
              <p className="font-medium text-destructive">Could not process that</p>
              <p className="mt-1 text-sm text-muted-foreground">{turn.error}</p>
            </div>
          </CardContent>
        </Card>
      )}

      {turn.solution && <AnswerCard solution={turn.solution} showGraph={showGraph} />}
    </div>
  );
}
