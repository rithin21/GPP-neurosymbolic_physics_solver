import { Sparkles } from "lucide-react";
import { Card, CardContent } from "@/components/ui/primitives";

const SAMPLES = [
  "A motorcycle starts from rest and accelerates at 3 m/s^2 for 8 seconds. What is its final velocity?",
  "A ball is thrown upward with initial velocity 20 m/s. Find the maximum height.",
  "A school bus travels 36 km in 45 minutes. What is the average speed in km/h?",
  "An object moves for 5 seconds. How far does it go?",
];

/** Empty-state card: one click asks a sample question. */
export function SampleQuestions({ onPick }: { onPick: (question: string) => void }) {
  return (
    <Card>
      <CardContent className="space-y-4 p-6">
        <div className="flex items-center gap-2 text-primary">
          <Sparkles className="h-5 w-5" />
          <p className="font-semibold">Try one of these</p>
        </div>
        <div className="grid gap-2 sm:grid-cols-2">
          {SAMPLES.map((sample) => (
            <button
              key={sample}
              onClick={() => onPick(sample)}
              className="rounded-lg border bg-secondary/40 p-3 text-left text-sm transition-colors hover:border-primary/40 hover:bg-accent/40"
            >
              {sample}
            </button>
          ))}
        </div>
        <p className="text-xs text-muted-foreground">
          The last one is under-constrained on purpose — watch it decline to answer
          rather than invent a number.
        </p>
      </CardContent>
    </Card>
  );
}
