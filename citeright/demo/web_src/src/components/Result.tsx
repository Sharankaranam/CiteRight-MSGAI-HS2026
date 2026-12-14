import { createTimeline, stagger } from "animejs";
import { ArrowUpRight, ChevronDown } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import StatusMark from "@/components/reactbits/StatusMark";
import ScoreChart from "@/components/ScoreChart";
import type { Answer, Passage, Row } from "@/lib/api";
import { cn } from "@/lib/utils";

const NAVY = "#0f1b3d";
const RUST = "#8e2a14";
const CITATION = /(\[\d+\])/;

const isRemoved = (row: Row) => row.decision.startsWith("removed");

/** The answer exactly as Qwen wrote it, cut where the sentences of the verifier start and end. */
function cut(raw: string, rows: Row[]): { text: string; row: Row | null }[] {
  const parts: { text: string; row: Row | null }[] = [];
  let at = 0;
  for (const row of rows) {
    const start = raw.indexOf(row.sentence, at);
    if (start < 0) return [{ text: raw, row: null }];
    if (start > at) parts.push({ text: raw.slice(at, start), row: null });
    parts.push({ text: row.sentence, row });
    at = start + row.sentence.length;
  }
  if (at < raw.length) parts.push({ text: raw.slice(at), row: null });
  return parts;
}

function Cited({ text, onCite }: { text: string; onCite?: (n: number) => void }) {
  return text.split(CITATION).map((piece, index) => {
    if (!(CITATION.test(piece) && onCite)) return piece;
    const n = Number(piece.slice(1, -1));
    return (
      <button
        aria-label={`Show passage ${n}`}
        className="mx-0.5 inline bg-navy px-1.5 font-mono text-[0.8em] text-yellow hover:bg-zinc-700"
        // biome-ignore lint/suspicious/noArrayIndexKey: pieces of one fixed text
        key={index}
        onClick={() => onCite(n)}
        type="button"
      >
        {piece}
      </button>
    );
  });
}

function PassageItem({ passage, open, onToggle }: { passage: Passage; open: boolean; onToggle: () => void }) {
  const tag = {
    "supports a kept sentence": "bg-navy text-yellow",
    "cited, not confirmed": "bg-pink text-navy",
  }[passage.status];
  return (
    <li className="border-navy/20 border-b last:border-b-0" id={`passage-${passage.n}`}>
      <button
        aria-controls={`passage-${passage.n}-text`}
        aria-expanded={open}
        className="flex w-full flex-wrap items-center gap-x-3 gap-y-1 px-4 py-3 text-left hover:bg-zinc-50"
        onClick={onToggle}
        type="button"
      >
        <span className="font-mono font-bold">[{passage.n}]</span>
        <span className={cn("px-2 py-0.5 font-medium text-sm", tag ?? "bg-zinc-100 text-zinc-600")}>
          {passage.status}
        </span>
        <span className="ml-auto text-sm text-zinc-500">
          similarity <span className="font-mono">{passage.similarity.toFixed(3)}</span>
        </span>
        <ChevronDown
          aria-hidden="true"
          className={cn("size-4 transition-transform duration-200", open && "rotate-180")}
        />
      </button>
      <div
        className={cn(
          "grid transition-[grid-template-rows] duration-200 ease-out",
          open ? "grid-rows-[1fr]" : "grid-rows-[0fr]"
        )}
        id={`passage-${passage.n}-text`}
        inert={!open}
      >
        <div className="overflow-hidden">
          <div className="px-4 pb-4">
            <p className="mb-2 text-sm text-zinc-500">
              {passage.link ? (
                <a className="underline hover:text-navy" href={passage.link} rel="noreferrer" target="_blank">
                  {passage.title || passage.link}
                  <ArrowUpRight aria-hidden="true" className="mb-0.5 inline size-3.5" />
                </a>
              ) : (
                passage.title
              )}
              {passage.section && ` · ${passage.section}`}
            </p>
            <p className="max-w-[75ch] text-pretty leading-relaxed">{passage.text}</p>
          </div>
        </div>
      </div>
    </li>
  );
}

interface Props {
  answer: Answer;
  threshold: number;
  abstain: string;
  /** The "Check an answer" tab has no model answer and no retrieved passages. */
  labels?: { before: string; after: string; decisions: string };
}

const SYSTEM_LABELS = {
  before: "Answer of Qwen2.5\u20113B (before the verifier)",
  after: "Answer after the verifier",
  decisions: "Decision for each sentence",
};

export default function Result({ answer, threshold, abstain, labels = SYSTEM_LABELS }: Props) {
  const root = useRef<HTMLDivElement>(null);
  const parts = useMemo(() => cut(answer.raw, answer.rows), [answer]);
  const bars = useMemo(
    () =>
      answer.rows.flatMap((row, index) =>
        row.score === null ? [] : [{ name: `Sentence ${index + 1}`, score: row.score }]
      ),
    [answer]
  );
  const [open, setOpen] = useState<number[]>([]);
  useEffect(() => setOpen(answer.passages.filter((p) => p.status !== "not cited").map((p) => p.n)), [answer]);

  // The one moment of motion: the verifier strikes out what it removes, then the reader's answer appears.
  useEffect(() => {
    const element = root.current;
    if (!element || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const struck = element.querySelectorAll(".struck");
    const timeline = createTimeline({ defaults: { ease: "out(4)" } });
    if (struck.length) {
      timeline.add(struck, { "--strike": ["0%", "100%"], duration: 650, delay: stagger(200) }, 250);
    }
    timeline.add(element.querySelectorAll("[data-final]"), {
      clipPath: ["inset(0 100% 0 0)", "inset(0 0% 0 0)"],
      duration: 600,
    });
    return () => {
      timeline.revert();
    };
  }, [answer]);

  const showPassage = answer.passages.length
    ? (n: number) => {
        setOpen((now) => (now.includes(n) ? now : [...now, n]));
        document.getElementById(`passage-${n}`)?.scrollIntoView({ behavior: "smooth", block: "center" });
      }
    : undefined;
  const refused = answer.final === abstain;

  return (
    <div className="space-y-7" ref={root}>
      <div className="grid grid-cols-[minmax(0,1fr)] gap-5 xl:grid-cols-2">
        <section className="border-[1.5px] border-navy bg-paper p-5">
          <h2 className="mb-2 text-lg">{labels.before}</h2>
          <p className="whitespace-pre-line text-pretty text-lg">
            {parts.map((part, index) => (
              <span
                className={part.row && isRemoved(part.row) ? "struck" : undefined}
                // biome-ignore lint/suspicious/noArrayIndexKey: parts of one fixed answer
                key={index}
              >
                <Cited onCite={showPassage} text={part.text} />
              </span>
            ))}
          </p>
        </section>
        <section
          aria-live="polite"
          className="bg-navy p-5 text-paper shadow-[5px_5px_0_var(--color-yellow)] selection:bg-yellow"
        >
          <h2 className="mb-2 text-lg text-yellow">{labels.after}</h2>
          <p className={cn("text-pretty", refused ? "font-semibold text-2xl" : "text-lg")} data-final="">
            {answer.final}
          </p>
        </section>
      </div>

      <section>
        <h2 className="mb-3 text-xl">{labels.decisions}</h2>
        <div className="border-[1.5px] border-navy bg-paper">
          <div className="overflow-x-auto">
            <table className="w-full min-w-[34rem] text-left">
              <thead className="bg-navy text-yellow">
                <tr>
                  <th className="w-10 px-4 py-2 font-semibold" scope="col">
                    <span className="sr-only">Number</span>
                  </th>
                  <th className="px-2 py-2 font-semibold" scope="col">Sentence</th>
                  <th className="px-3 py-2 font-semibold" scope="col">Cites</th>
                  <th className="px-3 py-2 text-right font-semibold" scope="col">P(supported)</th>
                  <th className="px-4 py-2 font-semibold" scope="col">Decision</th>
                </tr>
              </thead>
              <tbody>
                {answer.rows.map((row, index) => (
                  // biome-ignore lint/suspicious/noArrayIndexKey: rows of one fixed answer
                  <tr className="border-navy/20 border-t align-top first:border-t-0" key={index}>
                    <td className="px-4 py-3 font-mono">{index + 1}</td>
                    <td className="px-2 py-3">{row.sentence}</td>
                    <td className="whitespace-nowrap px-3 py-3 font-mono">
                      {row.cited.map((n) => `[${n}]`).join(", ") || "-"}
                    </td>
                    <td className="px-3 py-3 text-right font-bold font-mono">{row.score ?? "-"}</td>
                    <td className="whitespace-nowrap px-4 py-3">
                      <span
                        className={cn(
                          "inline-flex items-center gap-2 font-semibold",
                          isRemoved(row) && "text-rust"
                        )}
                      >
                        <StatusMark
                          doneColor={NAVY}
                          errorColor={RUST}
                          status={isRemoved(row) ? "failed" : "done"}
                          strike={false}
                        />
                        {row.decision}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {bars.length > 0 && (
            <div className="border-navy/20 border-t px-3 pt-3 pb-2">
              <ScoreChart bars={bars} threshold={threshold} />
            </div>
          )}
        </div>
      </section>

      {answer.passages.length > 0 && (
        <section>
          <h2 className="mb-3 text-xl">Retrieved passages</h2>
          <ol className="border-[1.5px] border-navy bg-paper">
            {answer.passages.map((passage) => (
              <PassageItem
                key={passage.n}
                onToggle={() =>
                  setOpen((now) =>
                    now.includes(passage.n) ? now.filter((n) => n !== passage.n) : [...now, passage.n]
                  )
                }
                open={open.includes(passage.n)}
                passage={passage}
              />
            ))}
          </ol>
        </section>
      )}
    </div>
  );
}
