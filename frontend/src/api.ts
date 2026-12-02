import type { Analysis, Battle, Coach, Health, Job, Player, ReplayDetail, ReplayRow, Stats, VideoRow } from "./types";

export class ApiFail extends Error {
  constructor(public code: string, message: string, public status: number) { super(message); }
}

/** Static GitHub Pages build (`npm run build:demo`): reads a pre-computed report from demo/ instead of the local backend. */
export const DEMO = import.meta.env.VITE_DEMO === "1";
export const REPO_URL = "https://github.com/justinhwang24/royale-analyzer";
export const DEMO_MSG = "This is a static demo of a local app. The engine runs on your own machine: clone the repo and run scripts/run.sh to review your own games.";

function demoFile(path: string): string | null {
  const [p, q = ""] = path.split("?");
  const side = /side=(\d)/.exec(q)?.[1] ?? "0";
  if (p === "/api/health") return "demo/health.json";
  if (p === "/api/replays") return "demo/replays.json";
  let m = /^\/api\/replays\/(\d+)$/.exec(p);
  if (m) return `demo/replay-${m[1]}.json`;
  m = /^\/api\/replays\/(\d+)\/(analysis|coach)$/.exec(p);
  if (m) return `demo/${m[2]}-${m[1]}-${side}.json`;
  return null;
}

async function demoCall<T>(path: string, init?: RequestInit): Promise<T> {
  if (path === "/api/videos") return [] as T;
  const f = init?.method && init.method !== "GET" ? null : demoFile(path);
  if (!f) throw new ApiFail("demo", DEMO_MSG, 0);
  const r = await fetch(f);
  if (!r.ok) throw new ApiFail("not_in_demo", "That report isn't included in the demo.", r.status);
  return (await r.json()) as T;
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  if (DEMO) return demoCall<T>(path, init);
  let r: Response;
  try { r = await fetch(path, init); } catch (e) { throw new ApiFail("network", `backend unreachable: ${String(e)}`, 0); }
  const body = await r.json().catch(() => null);
  if (!r.ok) {
    const b = body as { error?: string; message?: string; detail?: string } | null;
    throw new ApiFail(b?.error ?? "http_" + r.status, b?.message ?? b?.detail ?? r.statusText, r.status);
  }
  return body as T;
}
const post = <T,>(p: string, b?: unknown) => call<T>(p, { method: "POST", headers: { "Content-Type": "application/json" }, body: b === undefined ? undefined : JSON.stringify(b) });
const tagUrl = (t: string) => encodeURIComponent(t);

export const api = {
  health: () => call<Health>("/api/health"),
  player: (t: string) => call<Player>(`/api/players/${tagUrl(t)}`),
  refresh: (t: string) => post<{ tag: string; fetched: number; new: number; duplicates: number }>(`/api/players/${tagUrl(t)}/refresh`),
  battles: (t: string) => call<Battle[]>(`/api/players/${tagUrl(t)}/battles?limit=200`),
  stats: (t: string) => call<Stats>(`/api/players/${tagUrl(t)}/stats`),
  replays: () => call<ReplayRow[]>("/api/replays"),
  replay: (id: number) => call<ReplayDetail>(`/api/replays/${id}`),
  importText: (text: string, name: string) => post<{ id: number; replay_tag: string; created: boolean }>("/api/replays/import", { text, name }),
  importParquet: (path: string, limit: number) => post<{ imported: number; seen: number; skipped: number }>("/api/replays/import-parquet", { path, limit }),
  analyze: (id: number, side: number, force = false) => post<{ cached: boolean; job: string | null }>(`/api/replays/${id}/analyze`, { side, force }),
  job: (id: string) => call<Job>(`/api/jobs/${id}`),
  analysis: (id: number, side: number) => call<Analysis>(`/api/replays/${id}/analysis?side=${side}`),
  link: (battleId: number, replayId: number) => post(`/api/battles/${battleId}/link`, { replay_id: replayId }),
  coach: (id: number, side: number) => call<Coach>(`/api/replays/${id}/coach?side=${side}`),
  videos: () => call<VideoRow[]>("/api/videos"),
  uploadVideo: (f: File) => call<{ name: string; bytes: number }>(`/api/videos/upload?name=${encodeURIComponent(f.name)}`, { method: "POST", body: f }),
  reviewVideo: (name: string, side: number, level: number | null) => post<{ job: string }>("/api/videos/review", { name, side, level }),
  reviewSample: () => post<{ replay_id: number; side: number; job: string | null }>("/api/sample/review", {}),
  /** Upload with progress (fetch cannot report upload progress). */
  uploadVideoProgress: (f: File, onProgress: (frac: number) => void) => new Promise<{ name: string; bytes: number }>((resolve, reject) => {
    if (DEMO) { reject(new ApiFail("demo", DEMO_MSG, 0)); return; }
    const x = new XMLHttpRequest();
    x.open("POST", `/api/videos/upload?name=${encodeURIComponent(f.name)}`);
    x.upload.onprogress = e => { if (e.lengthComputable) onProgress(e.loaded / e.total); };
    x.onload = () => {
      let body: { message?: string; detail?: string; name?: string; bytes?: number } = {};
      try { body = JSON.parse(x.responseText); } catch { /* not JSON */ }
      if (x.status >= 200 && x.status < 300) resolve(body as { name: string; bytes: number });
      else reject(new ApiFail("upload_failed", body.message ?? body.detail ?? `upload failed (${x.status})`, x.status));
    };
    x.onerror = () => reject(new ApiFail("network", "backend unreachable during upload", 0));
    x.send(f);
  }),
};

/** Poll a job until it finishes; returns the final job or throws with the job's error. */
export async function waitJob(id: string, onUpdate: (j: Job) => void): Promise<Job> {
  for (;;) {
    const j = await api.job(id);
    onUpdate(j);
    if (j.status === "error") throw new ApiFail("job_failed", j.error ?? "failed", 0);
    if (j.status === "done") return j;
    await new Promise(r => setTimeout(r, 1000));
  }
}

export { cardKey } from "./cards";
import { cardKey } from "./cards";
export const cardImg = (name: string) => DEMO ? `demo/cards/${cardKey(name)}.png` : `/api/cards/image/${cardKey(name)}`;
