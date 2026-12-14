import { useEffect, useState } from "react";
import { Alert } from "@/components/parts";
import { ContinuousTabs } from "@/components/watermelon/continuous-tabs";
import { getInfo, type Info } from "@/lib/api";
import { AnswerTab, AskTab, CitationTab, PaperTab } from "@/tabs";

const TABS = [
  { id: "ask", label: "Ask a question", Panel: AskTab },
  { id: "paper", label: "Your own paper", Panel: PaperTab },
  { id: "answer", label: "Check an answer", Panel: AnswerTab },
  { id: "citation", label: "Check one citation", Panel: CitationTab },
];

export default function App() {
  const [info, setInfo] = useState<Info | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [active, setActive] = useState("ask");

  useEffect(() => {
    getInfo().then(setInfo, () =>
      setError("The demo server cannot be reached. Check that the last Colab cell is still running, then reload.")
    );
  }, []);

  return (
    <div className="mx-auto max-w-[88rem] px-4 pt-5 pb-16 sm:px-8">
      <header className="mb-8 flex flex-wrap items-center gap-x-8 gap-y-4">
        <h1 className="flex items-center gap-3 font-black text-3xl">
          <img alt="" className="h-8" src="./mark.svg" />
          CiteRight
        </h1>
        <ContinuousTabs active={active} onChange={setActive} tabs={TABS} />
      </header>
      <main>
        {error && <Alert>{error}</Alert>}
        {!(info || error) && <p className="text-zinc-600">Connecting to the demo server</p>}
        {info &&
          TABS.map(({ id, Panel }) => (
            <div aria-labelledby={`tab-${id}`} hidden={active !== id} id={`panel-${id}`} key={id} role="tabpanel">
              <Panel info={info} />
            </div>
          ))}
      </main>
    </div>
  );
}
