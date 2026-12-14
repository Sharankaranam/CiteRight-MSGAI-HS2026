// Combobox from Watermelon UI (ui.watermelon.sh): its popover with a searchable command list.
import { Command } from "cmdk";
import { Check, ChevronsUpDown, Search } from "lucide-react";
import { useState } from "react";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/watermelon/popover";
import type { Example } from "@/lib/api";
import { cn } from "@/lib/utils";

interface Props {
  examples: Example[];
  selected: Example | null;
  onSelect: (example: Example) => void;
  labelId: string;
}

export function QuestionCombobox({ examples, selected, onSelect, labelId }: Props) {
  const [open, setOpen] = useState(false);
  const number = selected ? examples.indexOf(selected) + 1 : 0;

  return (
    <Popover onOpenChange={setOpen} open={open}>
      <PopoverTrigger
        aria-expanded={open}
        aria-labelledby={`${labelId} ${labelId}-value`}
        className="field flex items-center gap-3 text-left hover:bg-zinc-50"
        role="combobox"
      >
        <span className="min-w-0 flex-1" id={`${labelId}-value`}>
          {selected ? (
            <>
              <span className="block truncate font-medium">
                Q{number}. {selected.question}
              </span>
              <span className="block truncate text-sm text-zinc-500">{selected.title}</span>
            </>
          ) : (
            <span className="text-zinc-500">Choose one of {examples.length} questions</span>
          )}
        </span>
        <ChevronsUpDown aria-hidden="true" className="size-4 shrink-0" />
      </PopoverTrigger>
      <PopoverContent
        align="start"
        className="w-[max(var(--radix-popover-trigger-width),min(34rem,92vw))] border-[1.5px] border-navy p-0 shadow-[0_16px_40px_-12px_rgb(15_27_61/0.35)]"
        transition={{ duration: 0.16, ease: [0.23, 1, 0.32, 1] }}
      >
        <Command
          defaultValue={selected?.label}
          filter={(value, search) => (value.toLowerCase().includes(search.trim().toLowerCase()) ? 1 : 0)}
        >
          <div className="flex items-center gap-2 border-navy border-b-[1.5px] px-3">
            <Search aria-hidden="true" className="size-4 shrink-0" />
            <Command.Input
              className="h-11 w-full bg-transparent outline-none placeholder:text-zinc-500"
              placeholder="Search by number, paper or question"
            />
          </div>
          <Command.List className="max-h-[min(22rem,50dvh)] overflow-y-auto overscroll-contain">
            <Command.Empty className="px-3 py-6 text-center text-zinc-500">
              No question matches. Try a number such as Q4.
            </Command.Empty>
            {examples.map((example, index) => (
              <Command.Item
                className="flex gap-3 px-3 py-2.5 data-[selected=true]:bg-zinc-100"
                key={example.label}
                onSelect={() => {
                  onSelect(example);
                  setOpen(false);
                }}
                value={example.label}
              >
                <span className="w-10 shrink-0 pt-0.5 font-mono text-sm tabular-nums">Q{index + 1}</span>
                <span className="min-w-0 flex-1">
                  <span className="block font-medium leading-snug">{example.question}</span>
                  <span className="block truncate text-sm text-zinc-500">
                    {example.answerable ? "answerable" : "unanswerable"} · {example.title}
                  </span>
                </span>
                <Check
                  aria-hidden="true"
                  className={cn("mt-1 size-4 shrink-0", example !== selected && "invisible")}
                />
              </Command.Item>
            ))}
          </Command.List>
        </Command>
      </PopoverContent>
    </Popover>
  );
}
