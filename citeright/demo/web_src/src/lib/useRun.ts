import { useCallback, useRef, useState } from "react";
import { type Progress, run } from "@/lib/api";

export interface RunState<T> {
  busy: boolean;
  progress: Progress | null;
  result: T | null;
  error: string | null;
}

/** One request at a time per tab; the last result stays until the next one starts. */
export function useRun<T>(name: string) {
  const [state, setState] = useState<RunState<T>>({ busy: false, progress: null, result: null, error: null });
  const running = useRef(false);

  const start = useCallback(
    async (body: object) => {
      if (running.current) return;
      running.current = true;
      window.scrollTo({ top: 0, behavior: "smooth" });   // the result is at the top of the page
      setState({ busy: true, progress: { stage: "queued", loading: false }, result: null, error: null });
      try {
        const result = await run<T>(name, body, (progress) => setState((now) => ({ ...now, progress })));
        setState({ busy: false, progress: null, result, error: null });
      } catch (error) {
        setState({ busy: false, progress: null, result: null, error: (error as Error).message });
      } finally {
        running.current = false;
      }
    },
    [name]
  );

  return { ...state, start };
}
