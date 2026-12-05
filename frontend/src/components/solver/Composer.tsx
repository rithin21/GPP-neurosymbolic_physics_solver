import * as React from "react";
import { CornerDownLeft } from "lucide-react";
import { Button, Input } from "@/components/ui/primitives";

/** The sticky "type a problem" input at the bottom of the page. */
export function Composer({ onSubmit }: { onSubmit: (question: string) => void }) {
  const [question, setQuestion] = React.useState("");

  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        onSubmit(question);
        setQuestion("");
      }}
      className="sticky bottom-4 flex items-center gap-2 rounded-xl border bg-card p-2 shadow-lg"
    >
      <Input
        value={question}
        onChange={(e) => setQuestion(e.target.value)}
        placeholder="Type a kinematics problem…"
        className="border-0 shadow-none focus-visible:ring-0"
      />
      <Button type="submit" disabled={!question.trim()}>
        Solve
        <CornerDownLeft className="h-4 w-4" />
      </Button>
    </form>
  );
}
