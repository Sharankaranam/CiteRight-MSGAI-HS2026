import { type FormEvent, useId, useState } from "react";
import FileUpload from "@/components/kokonutui/file-upload";
import { Alert, Pipeline, RunButton, Working, Workspace } from "@/components/parts";
import CountUp from "@/components/reactbits/CountUp";
import Result from "@/components/Result";
import ScoreChart from "@/components/ScoreChart";
import { QuestionCombobox } from "@/components/watermelon/question-combobox";
import { type Answer, type Doc, type Example, type Info, upload, type Verdict } from "@/lib/api";
import { useRun } from "@/lib/useRun";
import { cn } from "@/lib/utils";

const submit = (action: () => void) => (event: FormEvent) => {
  event.preventDefault();
  action();
};

const STEPS = ["Find passages", "Write answer", "Check citations", "Reader"];
const STAGES: ("find" | "write" | "check")[] = ["find", "write", "check"];

function Rule({ info }: { info: Info }) {
  return (
    <p>
      A sentence is kept if P(supported) is at least <strong>{info.threshold}</strong>. Sentences without a citation
      are removed. If nothing is left, the answer becomes <strong>{info.abstain}</strong>
    </p>
  );
}

export function AskTab({ info }: { info: Info }) {
  const id = useId();
  const [example, setExample] = useState<Example | null>(null);
  const [question, setQuestion] = useState("");
  const [source, setSource] = useState(info.sources[0]);
  const { busy, progress, result, error, start } = useRun<Answer>("ask");

  return (
    <Workspace
      input={
        <form
          className="space-y-5"
          onSubmit={submit(() => start({ question, source, paper_id: example?.paper_id ?? "" }))}
        >
          <div>
            <span className="label" id={id}>
              Example from the evaluation set (selects the paper)
            </span>
            <QuestionCombobox
              examples={info.examples}
              labelId={id}
              onSelect={(next) => {
                setExample(next);
                setQuestion(next.question);
              }}
              selected={example}
            />
          </div>
          <div>
            <label className="label" htmlFor={`${id}-q`}>
              Question (you can edit it)
            </label>
            <textarea
              className="field resize-y"
              id={`${id}-q`}
              onChange={(e) => setQuestion(e.target.value)}
              rows={2}
              value={question}
            />
          </div>
          <fieldset>
            <legend className="label">Passages from</legend>
            <div className="space-y-2">
              {info.sources.map((option) => (
                <label
                  className={cn(
                    "flex items-center gap-3 border-[1.5px] px-3 py-2.5 transition-colors duration-150 has-focus-visible:outline-3 has-focus-visible:outline-navy has-focus-visible:outline-offset-2",
                    source === option ? "border-navy bg-paper font-medium" : "border-navy/30 hover:border-navy"
                  )}
                  key={option}
                >
                  <input
                    checked={source === option}
                    className="size-4 shrink-0 accent-navy outline-none"
                    name={`${id}-source`}
                    onChange={() => setSource(option)}
                    type="radio"
                  />
                  {option}
                </label>
              ))}
            </div>
          </fieldset>
          <RunButton busy={busy} busyLabel="Working on it">
            Answer and verify
          </RunButton>
          {example && (
            <dl className="space-y-2 border-navy/20 border-t pt-4 text-[0.95rem]">
              <div>
                <dt className="font-semibold">Paper</dt>
                <dd>{example.title}</dd>
              </div>
              <div>
                <dt className="font-semibold">Gold answers (QASPER annotators)</dt>
                <dd>{example.gold.join(" | ")}</dd>
              </div>
              <div>
                <dt className="font-semibold">Answer of our evaluation run (V2, before the filter)</dt>
                <dd>{example.evaluation_answer}</dd>
              </div>
            </dl>
          )}
        </form>
      }
      output={
        error ? (
          <Alert>{error}</Alert>
        ) : progress ? (
          <Working progress={progress} stages={STAGES} />
        ) : result ? (
          <Result abstain={info.abstain} answer={result} threshold={info.threshold} />
        ) : (
          <Pipeline steps={STEPS} title="Ask a paper, then check every citation">
            <p>
              Qwen2.5-3B answers with [n] citations, then the LoRA v2 verifier (4-bit) checks every cited sentence.
            </p>
            <Rule info={info} />
          </Pipeline>
        )
      }
    />
  );
}

export function PaperTab({ info }: { info: Info }) {
  const id = useId();
  const [doc, setDoc] = useState<Doc | null>(null);
  const [question, setQuestion] = useState("");
  const { busy, progress, result, error, start } = useRun<Answer>("ask_document");

  return (
    <Workspace
      input={
        <form
          className="space-y-5"
          onSubmit={submit(() => start({ document: doc?.document ?? "", question }))}
        >
          <div>
            <span className="label">Paper (PDF, TXT or MD)</span>
            <FileUpload
              acceptedFileTypes={[".pdf", ".txt", ".md"]}
              className="max-w-none border-[1.5px] border-navy shadow-none"
              maxFileSize={100 * 1024 * 1024}
              multiple={false}
              onFileRemove={() => setDoc(null)}
              onUpload={async (file, { onProgress, signal }) => {
                const next = await upload(file, onProgress, signal);
                if (!signal.aborted) setDoc(next);
              }}
            />
            {doc && (
              <p className="mt-3" role="status">
                <strong>Ready:</strong> {doc.title} · {doc.pages} page(s) · {doc.passages} passages · prepared in{" "}
                {doc.seconds} s. Ask your question below.
              </p>
            )}
          </div>
          <div>
            <label className="label" htmlFor={`${id}-q`}>
              Question
            </label>
            <textarea
              className="field resize-y"
              id={`${id}-q`}
              onChange={(e) => setQuestion(e.target.value)}
              rows={2}
              value={question}
            />
          </div>
          <RunButton busy={busy} busyLabel="Working on it">
            Answer and verify
          </RunButton>
        </form>
      }
      output={
        error ? (
          <Alert>{error}</Alert>
        ) : progress ? (
          <Working progress={progress} stages={STAGES} />
        ) : result ? (
          <Result abstain={info.abstain} answer={result} threshold={info.threshold} />
        ) : (
          <Pipeline steps={["Read the file", ...STEPS.slice(0, 3)]} title="The same system on your own paper">
            <p>
              Upload a paper (PDF or text, at most {info.max_pages} pages) and ask a question about it: {info.top_k}{" "}
              passages, a cited answer, then the verifier.
            </p>
            <p>
              Not evaluated: text read from a PDF can be damaged (formulas, columns, tables), and scanned PDFs without
              a text layer cannot be read.
            </p>
          </Pipeline>
        )
      }
    />
  );
}

const CHECK_LABELS = {
  before: "Your answer",
  after: "Answer after the verifier",
  decisions: "Decision for each sentence",
};

export function AnswerTab({ info }: { info: Info }) {
  const id = useId();
  const [answer, setAnswer] = useState("");
  const [passages, setPassages] = useState("");
  const [question, setQuestion] = useState("");
  const { busy, progress, result, error, start } = useRun<Answer>("check_answer");

  return (
    <Workspace
      input={
        <form className="space-y-5" onSubmit={submit(() => start({ answer, passages, question }))}>
          <div>
            <label className="label" htmlFor={`${id}-a`}>
              Answer with [n] citations
            </label>
            <textarea
              className="field resize-y"
              id={`${id}-a`}
              onChange={(e) => setAnswer(e.target.value)}
              placeholder="The dataset has 29,794 articles. [2]"
              rows={4}
              value={answer}
            />
          </div>
          <div>
            <label className="label" htmlFor={`${id}-p`}>
              Numbered passages
            </label>
            <textarea
              className="field resize-y"
              id={`${id}-p`}
              onChange={(e) => setPassages(e.target.value)}
              placeholder={"[1] First passage ...\n[2] Second passage ..."}
              rows={7}
              value={passages}
            />
          </div>
          <div>
            <label className="label" htmlFor={`${id}-q`}>
              Question (optional: used for very short sentences such as "Yes [1].")
            </label>
            <input
              className="field"
              id={`${id}-q`}
              onChange={(e) => setQuestion(e.target.value)}
              value={question}
            />
          </div>
          <RunButton busy={busy} busyLabel="Checking">
            Verify
          </RunButton>
        </form>
      }
      output={
        error ? (
          <Alert>{error}</Alert>
        ) : progress ? (
          <Working progress={progress} stages={["check"]} />
        ) : result ? (
          <Result abstain={info.abstain} answer={result} labels={CHECK_LABELS} threshold={info.threshold} />
        ) : (
          <Pipeline steps={["Your answer", "Check citations", "Reader"]} title="Check an answer from anywhere">
            <p>
              Paste an answer written by you or by another chatbot, with the passages it cites. Each sentence is
              checked against the passage it cites.
            </p>
            <Rule info={info} />
          </Pipeline>
        )
      }
    />
  );
}

export function CitationTab({ info }: { info: Info }) {
  const id = useId();
  const [claim, setClaim] = useState("");
  const [passage, setPassage] = useState("");
  const { busy, progress, result, error, start } = useRun<Verdict>("check_citation");
  const supported = result ? result.score >= info.threshold : false;

  return (
    <Workspace
      input={
        <form className="space-y-5" onSubmit={submit(() => start({ claim, passage }))}>
          <div>
            <label className="label" htmlFor={`${id}-c`}>
              Claim
            </label>
            <textarea
              className="field resize-y"
              id={`${id}-c`}
              onChange={(e) => setClaim(e.target.value)}
              rows={2}
              value={claim}
            />
          </div>
          <div>
            <label className="label" htmlFor={`${id}-p`}>
              Cited passage
            </label>
            <textarea
              className="field resize-y"
              id={`${id}-p`}
              onChange={(e) => setPassage(e.target.value)}
              rows={8}
              value={passage}
            />
          </div>
          <RunButton busy={busy} busyLabel="Checking">
            Verify
          </RunButton>
        </form>
      }
      output={
        error ? (
          <Alert>{error}</Alert>
        ) : progress ? (
          <Working progress={progress} stages={["check"]} />
        ) : result ? (
          <section
            aria-live="polite"
            className={cn(
              "border-[1.5px] bg-paper",
              supported ? "border-navy" : "border-rust"
            )}
          >
            <div className={cn("px-6 py-5", supported ? "bg-navy text-yellow" : "bg-pink text-navy")}>
              <h2 className="text-3xl">{result.decision}</h2>
            </div>
            <div className="px-6 pt-5 pb-4">
              <p className="text-lg">
                P(supported){" "}
                <span className="ml-2 font-bold font-mono text-3xl">
                  <CountUp decimals={4} duration={0.7} key={result.score} to={result.score} />
                </span>
              </p>
              <ScoreChart bars={[{ name: "This claim", score: result.score }]} threshold={info.threshold} />
            </div>
          </section>
        ) : (
          <Pipeline steps={["One claim", "Check citations", "Supported or not"]} title="One claim, one passage">
            <p>The verifier alone: does the passage support everything the claim says?</p>
          </Pipeline>
        )
      }
    />
  );
}
