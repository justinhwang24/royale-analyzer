import { useEffect, useRef, useState } from "react";
import { api, DEMO, DEMO_MSG, REPO_URL, waitJob } from "../api";
import type { ReplayRow, VideoRow } from "../types";
import { CardImg, ErrorBox } from "./Bits";

type Open = (id: number, side: number) => void;
type Step = { label: string; lo: number; hi: number };
type Busy = { title: string; steps: Step[]; frac: number; msg: string };

const VIDEO_STEPS: Step[] = [{ label: "Upload", lo: -1, hi: 0 }, { label: "Read video", lo: 0, hi: 0.45 }, { label: "Engine analysis", lo: 0.45, hi: 1 }, { label: "Coach report", lo: 1, hi: 1.01 }];
const SAMPLE_STEPS: Step[] = [{ label: "Pick a game", lo: -1, hi: 0 }, { label: "Engine analysis", lo: 0, hi: 1 }, { label: "Coach report", lo: 1, hi: 1.01 }];

export function Review({ onOpen }: { onOpen: Open }) {
  const [videos, setVideos] = useState<VideoRow[]>([]);
  const [reviews, setReviews] = useState<ReplayRow[]>([]);
  const [err, setErr] = useState<unknown>(null);
  const [busy, setBusy] = useState<Busy | null>(null);
  const [side, setSide] = useState(0);
  const [level, setLevel] = useState<number | null>(null);  // null = read from the towers
  const [over, setOver] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);

  const load = () => {
    api.videos().then(setVideos).catch(setErr);
    api.replays().then(rs => setReviews(rs.filter(r => r.analyses.length > 0))).catch(() => setReviews([]));
  };
  useEffect(load, []);

  const track = async (title: string, steps: Step[], job: string | null, fallback?: { replay_id: number; side: number }) => {
    if (job) {
      const j = await waitJob(job, x => setBusy({ title, steps, frac: x.progress, msg: x.message }));
      const res = j.result_key as { replay_id: number; side: number };
      onOpen(res.replay_id, res.side);
    } else if (fallback) onOpen(fallback.replay_id, fallback.side);
  };

  const reviewVideo = async (name: string) => {
    setErr(null); setBusy({ title: `Reviewing ${name}`, steps: VIDEO_STEPS, frac: 0, msg: "starting…" });
    try { const r = await api.reviewVideo(name, side, level); await track(`Reviewing ${name}`, VIDEO_STEPS, r.job); }
    catch (e) { setErr(e); } finally { setBusy(null); load(); }
  };

  const uploadAndReview = async (f: File | undefined) => {
    if (!f) return;
    setErr(null);
    const title = `Reviewing ${f.name}`;
    try {
      setBusy({ title, steps: VIDEO_STEPS, frac: -1, msg: "uploading 0%" });
      const up = await api.uploadVideoProgress(f, p => setBusy({ title, steps: VIDEO_STEPS, frac: -1 + p, msg: `uploading ${Math.round(p * 100)}%` }));
      const r = await api.reviewVideo(up.name, side, level);
      await track(title, VIDEO_STEPS, r.job);
    } catch (e) { setErr(e); } finally { setBusy(null); if (fileRef.current) fileRef.current.value = ""; load(); }
  };

  const sample = async () => {
    const title = "Reviewing a random sample game";
    setErr(null); setBusy({ title, steps: SAMPLE_STEPS, frac: -0.5, msg: "picking a game from the dataset…" });
    try { const r = await api.reviewSample(); await track(title, SAMPLE_STEPS, r.job, { replay_id: r.replay_id, side: r.side }); }
    catch (e) { setErr(e); } finally { setBusy(null); load(); }
  };

  return (
    <>
      <div className="hero">
        <h1>See what you did <span>wrong</span>.</h1>
        <p>Drop in a recording of a Clash Royale replay. It reads both hands and every card placement, replays the game in a simulator, and tests the alternatives to find the plays that cost you towers.</p>
      </div>

      {DEMO && <div className="banner info" style={{ display: "flex", gap: 14, alignItems: "center", justifyContent: "space-between" }}>
        <span>{DEMO_MSG}</span>
        <span style={{ display: "flex", gap: 8, flexShrink: 0 }}>
          {reviews[0] && <button className="gold" onClick={() => onOpen(reviews[0].id, reviews[0].analyses[0].side)}>Open the sample report</button>}
          <a href={REPO_URL} target="_blank" rel="noreferrer"><button>View on GitHub</button></a>
        </span>
      </div>}
      <ErrorBox e={err} />
      {busy && <Progress b={busy} />}

      <div className="actions">
        <div className="action">
          <h2><span className="icon">🎬</span>Review your video</h2>
          <div className={`drop ${over ? "over" : ""} ${DEMO ? "disabled" : ""}`} onClick={() => !busy && !DEMO && fileRef.current?.click()}
            onDragOver={e => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
            onDrop={e => { e.preventDefault(); setOver(false); if (!busy && !DEMO) void uploadAndReview(e.dataTransfer.files[0]); }}>
            <div className="big-ico">⬆</div>
            <b>{DEMO ? "Video review runs locally" : "Drop a video here or click to choose one"}</b>
            <span className="dim small">{DEMO ? "Clone the repo and run it on your machine to review your own recordings." : "MP4 / MOV, portrait. Processed on this machine and never uploaded anywhere else."}</span>
            <input ref={fileRef} type="file" accept="video/*" hidden onChange={e => void uploadAndReview(e.target.files?.[0])} />
          </div>
          <div className="row" style={{ alignItems: "center", justifyContent: "space-between", gap: 10 }}>
            <div className="row" style={{ alignItems: "center", gap: 8 }}>
              <span className="dim small">You are</span>
              <div className="seg">{["bottom", "top"].map((s, i) => <button key={s} className={side === i ? "on" : ""} onClick={() => setSide(i)}>{s} player</button>)}</div>
            </div>
            <label className="dim small" title="Each player's level is read from their Princess Towers' hit points. Type a number to simulate both decks at that level instead.">
              Card level <input type="number" min={1} max={16} placeholder="auto" value={level ?? ""} onChange={e => setLevel(e.target.value === "" ? null : Math.min(16, Math.max(1, +e.target.value)))} style={{ width: 58, marginLeft: 4 }} />
            </label>
          </div>
          <div className="tips">
            <div className="tip"><b>Record a replay</b>Battle log → ▶. A live game only shows your own hand.</div>
            <div className="tip"><b>Keep it portrait</b>Both hands and the clock must be visible.</div>
            <div className="tip"><b>~5 minutes</b>About 3 min to read a full game, then 2 min of analysis.</div>
          </div>
          {videos.length > 0 && <div>
            <div className="section-title" style={{ marginTop: 4 }}>Videos on this machine</div>
            {videos.map(v => (
              <div key={v.name} className="row" style={{ alignItems: "center", gap: 10, padding: "6px 0", borderTop: "1px solid var(--border)" }}>
                <span style={{ flex: 1, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>🎞 {v.name} <span className="faint small">{(v.bytes / 1e6).toFixed(0)} MB</span></span>
                {v.replay_id != null && <button className="ghost" onClick={() => onOpen(v.replay_id!, side)} disabled={!!busy}>Open report</button>}
                <button disabled={!!busy} onClick={() => void reviewVideo(v.name)}>{v.replay_id != null ? "Re-review" : "Review"}</button>
              </div>))}
          </div>}
        </div>

        <div className="action">
          <h2><span className="icon">🎲</span>Try a sample game</h2>
          <div className="sample-art">⚔️</div>
          <p className="dim" style={{ margin: 0 }}>No recording handy? Pull a random top-ladder game from the stored replay dataset and get a coaching report for the player who lost.</p>
          {DEMO ? <button className="gold big" disabled={!reviews[0]} onClick={() => reviews[0] && onOpen(reviews[0].id, reviews[0].analyses[0].side)}>Open the sample report</button>
            : <button className="gold big" disabled={!!busy} onClick={() => void sample()}>Review a random game</button>}
          <span className="faint small">{DEMO ? "A real game from the public IL_Replay_1115 dataset, analysed locally. Players are anonymised." : "Takes about 2 minutes. Players are anonymised."}</span>
        </div>
      </div>

      <div className="section-title" style={{ marginTop: 34 }}>Your reports</div>
      {reviews.length === 0 ? <div className="card empty"><div className="big-ico">📋</div>No reports yet. Review a video or a sample game to get started.</div>
        : <div className="reviews">{reviews.map(r => <ReviewItem key={r.id} r={r} onOpen={onOpen} />)}</div>}
    </>
  );
}

function Progress({ b }: { b: Busy }) {
  return (
    <div className="progress-card">
      <div className="row" style={{ alignItems: "center", justifyContent: "space-between" }}>
        <b><span className="spin" /> &nbsp;{b.title}</b>
        <span className="dim small">{b.msg}</span>
      </div>
      <div className="steps">
        {b.steps.map(s => {
          const w = s.lo < 0 ? Math.min(1, Math.max(0, b.frac - s.lo)) : Math.min(1, Math.max(0, (b.frac - s.lo) / (s.hi - s.lo)));
          const state = w >= 1 ? "done" : w > 0 || (b.frac >= s.lo && b.frac < s.hi) ? "now" : "";
          return <div key={s.label} className={`step ${state}`}><div className="pip"><div style={{ width: `${w * 100}%` }} /></div>{state === "done" ? "✓ " : ""}{s.label}</div>;
        })}
      </div>
      <div className="faint small">Everything runs locally. You can leave this tab open; the report opens when it's ready.</div>
    </div>
  );
}

function ReviewItem({ r, onOpen }: { r: ReplayRow; onOpen: Open }) {
  const video = r.source.startsWith("video:");
  const title = video ? r.source.slice(6) : r.source.startsWith("sample:") ? `Sample game #${r.id}` : `Replay #${r.id}`;
  const date = r.analyses.map(a => a.created_at).sort().pop() ?? r.imported_at;
  const me = r.analyses[0]?.side ?? 0; // show the reviewed player's deck first
  return (
    <div className="review-item">
      <div className="title">{video ? "🎬" : "🎲"} <span>{title}</span>
        <span style={{ marginLeft: "auto" }} className={`chip ${video ? "blue" : "amber"}`}>{video ? "your video" : "sample"}</span></div>
      <div>
        <div className="deck">{r.summary.decks[me].map((k, i) => <CardImg key={i} name={k} />)}</div>
        <div className="vs" style={{ margin: "3px 0" }}>VS</div>
        <div className="deck">{r.summary.decks[1 - me].map((k, i) => <CardImg key={i} name={k} />)}</div>
      </div>
      <div className="row" style={{ alignItems: "center", gap: 8 }}>
        <span className="faint small">{date.slice(0, 16).replace("T", " ")}{r.summary.duration_s ? ` · ${Math.round(r.summary.duration_s / 60)} min game` : ""}</span>
        <span style={{ marginLeft: "auto", display: "flex", gap: 6 }}>
          {r.analyses.map(a => <button key={a.side} className="primary" onClick={() => onOpen(r.id, a.side)}>
            {r.analyses.length > 1 ? `Open (${a.side === 0 ? (video ? "bottom" : "player 1") : video ? "top" : "player 2"})` : "Open report"}</button>)}
        </span>
      </div>
    </div>
  );
}
