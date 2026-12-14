export interface Example {
  label: string;
  question: string;
  paper_id: string;
  answerable: boolean;
  title: string;
  gold: string[];
  evaluation_answer: string;
}

export interface Info {
  examples: Example[];
  threshold: number;
  abstain: string;
  top_k: number;
  max_pages: number;
  /** The two values the server knows: this paper, the whole index. */
  sources: [string, string];
}

export interface Row {
  sentence: string;
  cited: number[];
  score: number | null;
  decision: string;
}

export interface Passage {
  n: number;
  text: string;
  title: string;
  section: string;
  link: string | null;
  similarity: number;
  status: string;
}

export interface Answer {
  raw: string;
  final: string;
  rows: Row[];
  passages: Passage[];
}

export interface Doc {
  document: string;
  title: string;
  pages: number;
  passages: number;
  seconds: number;
}

export interface Verdict {
  decision: string;
  score: number;
}

/** The server answers with a message when an input is missing. */
export interface Message {
  message: string;
}

export type Stage = "queued" | "read" | "find" | "write" | "check";

interface JobView<T> {
  id: string;
  stage: Stage;
  loading: boolean;
  seconds: number;
  done: boolean;
  result: T | Message | null;
  error: string | null;
}

export interface Progress {
  stage: Stage;
  loading: boolean;
}

const POLL_MS = 500;
const MAX_MISSED = 30;
const wait = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

async function read<T>(response: Response): Promise<T> {
  const data = await response.json().catch(() => null);
  if (!response.ok || data === null) {
    throw new Error(data?.error ?? "The demo server did not answer. Check that the last Colab cell is still running.");
  }
  return data as T;
}

export const getInfo = async (): Promise<Info> => read(await fetch("api/info"));

/** Follows a job until it is done. A few lost polls are normal on a tunnel, so they are retried. */
async function follow<T>(first: JobView<T>, onProgress: (p: Progress) => void): Promise<T> {
  let job = first;
  let missed = 0;
  while (!job.done) {
    onProgress({ stage: job.stage, loading: job.loading });
    await wait(POLL_MS);
    let response: Response;
    try {
      response = await fetch(`api/job/${first.id}`);
      if (response.status >= 500) throw new Error("server");
    } catch {
      missed += 1;
      if (missed > MAX_MISSED) {
        throw new Error("The connection to the demo server was lost. Check that the last Colab cell is still running.");
      }
      continue;
    }
    missed = 0;
    job = await read<JobView<T>>(response);
  }
  if (job.error) throw new Error(job.error);
  const result = job.result as T | Message;
  if ("message" in (result as object)) throw new Error((result as Message).message);
  return result as T;
}

export async function run<T>(name: string, body: object, onProgress: (p: Progress) => void): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`api/${name}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch {
    throw new Error("The demo server cannot be reached. Check that the last Colab cell is still running.");
  }
  return follow<T>(await read<JobView<T>>(response), onProgress);
}

export async function upload(
  file: File,
  onPercent: (percent: number) => void,
  signal: AbortSignal
): Promise<Doc> {
  const job = await new Promise<JobView<Doc>>((resolve, reject) => {
    const request = new XMLHttpRequest();
    const form = new FormData();
    form.append("file", file);
    request.open("POST", "api/document");
    request.responseType = "json";
    request.upload.onprogress = (e) => e.lengthComputable && onPercent((e.loaded / e.total) * 100);
    request.onload = () =>
      request.status < 400 && request.response
        ? resolve(request.response)
        : reject(new Error(request.response?.error ?? "The upload failed. Try again."));
    request.onerror = () => reject(new Error("The upload failed. Try again."));
    signal.addEventListener("abort", () => request.abort(), { once: true });
    request.send(form);
  });
  return follow<Doc>(job, () => undefined);
}
