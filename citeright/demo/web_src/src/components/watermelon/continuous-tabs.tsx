// Continuous Tabs from Watermelon UI (ui.watermelon.sh), with the colours of the slides,
// the active tab held by the page, and the keyboard and ARIA behaviour of a tab list.
import { LayoutGroup, MotionConfig, motion } from "motion/react";
import { type FC, type KeyboardEvent, useRef } from "react";
import { cn } from "@/lib/utils";

export interface TabItem {
  id: string;
  label: string;
}

interface ContinuousTabsProps {
  tabs: TabItem[];
  active: string;
  onChange: (id: string) => void;
}

export const ContinuousTabs: FC<ContinuousTabsProps> = ({ tabs, active, onChange }) => {
  const list = useRef<HTMLDivElement>(null);

  const onKeyDown = (event: KeyboardEvent) => {
    const index = tabs.findIndex((tab) => tab.id === active);
    const next = { ArrowRight: index + 1, ArrowLeft: index - 1, Home: 0, End: tabs.length - 1 }[event.key];
    if (next === undefined) return;
    event.preventDefault();
    const tab = tabs[(next + tabs.length) % tabs.length];
    onChange(tab.id);
    list.current?.querySelector<HTMLElement>(`#tab-${tab.id}`)?.focus();
  };

  return (
    <MotionConfig reducedMotion="user">
      <LayoutGroup>
        <div
          aria-label="What to check"
          className="flex overflow-x-auto border-[1.5px] border-navy bg-paper p-1"
          onKeyDown={onKeyDown}
          ref={list}
          role="tablist"
        >
          {tabs.map((tab) => {
            const isActive = active === tab.id;
            return (
              <button
                aria-controls={`panel-${tab.id}`}
                aria-selected={isActive}
                className="relative shrink-0 px-3.5 py-2 sm:px-5"
                id={`tab-${tab.id}`}
                key={tab.id}
                onClick={() => onChange(tab.id)}
                role="tab"
                tabIndex={isActive ? 0 : -1}
                type="button"
              >
                {isActive && (
                  <motion.div
                    className="absolute inset-0 bg-navy"
                    layoutId="active-pill"
                    transition={{ type: "spring", stiffness: 380, damping: 34, mass: 0.9 }}
                  />
                )}
                <span
                  className={cn(
                    "relative z-10 font-semibold transition-colors duration-200",
                    isActive ? "text-yellow" : "text-zinc-600 hover:text-navy"
                  )}
                >
                  {tab.label}
                </span>
              </button>
            );
          })}
        </div>
      </LayoutGroup>
    </MotionConfig>
  );
};
