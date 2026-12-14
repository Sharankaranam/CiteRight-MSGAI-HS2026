import { ArrowRight, CircleAlert } from "lucide-react";
import { type ButtonHTMLAttributes, Fragment, type ReactNode, useEffect, useState } from "react";
import AILoadingState, { type AgentStep } from "@/components/kokonutui/ai-loading";
import type { Progress, Stage } from "@/lib/api";
import { cn } from "@/lib/utils";

export function RunButton({
  busy,
  busyLabel,
  children,
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement> & { busy: boolean; busyLabel: string }) {
  return (
    <button
      {...props}
      className={cn(
        "w-full border-[1.5px] border-navy bg-yellow px-5 py-3 font-bold text-lg text-navy",
        "transition-colors duration-150 hover:bg-navy hover:text-yellow active:bg-zinc-800",
        "disabled:cursor-progress disabled:bg-zinc-100 disabled:text-zinc-500"
      )}
      disabled={busy}
      type="submit"
    >
      {busy ? busyLabel : children}
    </button>
  );
}

export function Alert({ children }: { children: ReactNode }) {
  return (
    <p className="flex gap-3 border-[1.5px] border-rust bg-paper px-4 py-3 font-medium text-rust" role="alert">
      <CircleAlert aria-hidden="true" className="mt-0.5 size-5 shrink-0" />
      {children}
    </p>
  );
}

const LABELS: Record<Exclude<Stage, "queued" | "read">, { label: string; loading: string; detail: string }> = {
  find: {
    label: "Finding the 4 closest passages",
    loading: "Loading bge-small, the search model",
    detail: "Comparing the question with every passage",
  },
  write: {
    label: "Writing an answer with citations",
    loading: "Loading Qwen2.5-3B (only once)",
    detail: "Qwen2.5-3B reads the question and the passages",
  },
  check: {
    label: "Checking every cited sentence",
    loading: "Loading the LoRA v2 verifier (only once)",
    detail: "Scoring each sentence against the passage it cites",
  },
};

/** The real stage of the request on the server, not a timer. */
export function Working({ progress, stages }: { progress: Progress; stages: ("find" | "write" | "check")[] }) {
  const now = stages.indexOf(progress.stage as "find");
  const [waiting, setWaiting] = useState(false);
  useEffect(() => {
    setWaiting(false);
    if (progress.stage !== "queued") return;
    const timer = setTimeout(() => setWaiting(true), 1500);
    return () => clearTimeout(timer);
  }, [progress.stage]);
  const steps: AgentStep[] = stages.map((stage, index) => ({
    id: stage,
    label: LABELS[stage].label,
    status: index < now ? "done" : index === Math.max(now, 0) ? "running" : "pending",
    detail: index === now ? [progress.loading ? LABELS[stage].loading : LABELS[stage].detail] : undefined,
  }));
  return (
    <div className="border-[1.5px] border-navy bg-paper p-6">
      <AILoadingState className="justify-start [&_li_p]:text-base [&_output]:text-lg [&>div]:max-w-lg" steps={steps} />
      {waiting && (
        <p className="mt-5 border-navy/20 border-t pt-4 text-zinc-600">
          Another question is running. Yours starts right after it.
        </p>
      )}
      {progress.loading && (
        <p className="mt-5 border-navy/20 border-t pt-4 text-zinc-600">
          The first question takes longer because the models are loaded once. The next ones take a few seconds.
        </p>
      )}
    </div>
  );
}

/** Empty state: the system in one line, drawn as on the slides. */
export function Pipeline({ title, steps, children }: { title: string; steps: string[]; children: ReactNode }) {
  return (
    <div>
      <h2 className="max-w-[24ch] text-3xl leading-tight">{title}</h2>
      <ol className="mt-6 flex flex-wrap items-center gap-x-3 gap-y-3">
        {steps.map((step, index) => (
          <Fragment key={step}>
            {index > 0 && <ArrowRight aria-hidden="true" className="size-5" strokeWidth={2.5} />}
            <li
              className={cn(
                "border-[1.5px] border-navy px-4 py-3 font-semibold",
                step.startsWith("Check") ? "bg-navy text-yellow" : "bg-paper"
              )}
            >
              {step}
            </li>
          </Fragment>
        ))}
      </ol>
      <div className="mt-6 max-w-[62ch] space-y-3 text-lg text-zinc-700">{children}</div>
    </div>
  );
}

/** The two columns of every tab: what goes in, what comes out. */
export function Workspace({ input, output }: { input: ReactNode; output: ReactNode }) {
  return (
    <div className="grid grid-cols-[minmax(0,1fr)] items-start gap-8 lg:grid-cols-[minmax(19rem,25rem)_minmax(0,1fr)] lg:gap-10">
      <div className="space-y-5 lg:sticky lg:top-6">{input}</div>
      <div className="min-w-0">{output}</div>
    </div>
  );
}
