import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import type { Analysis, Coach, ReplayDetail } from "../types";
import { Arena, type Mark } from "./Arena";
import { Badge, CardImg, ErrorBox, mmss } from "./Bits";
import { Alternatives, altDesc, CoachSummary, Habits } from "./CoachPanel";
import { Graph } from "./Graph";
import { PlayList, playRows } from "./PlayList";
import { type Focus, gameToVideo, VideoBoard } from "./VideoBoard";

type Target = { id: number; side: number };
const TRUST = { exact: ["good", "Exact"], partial: ["amber", "Mostly reproduced"], diverged: ["amber", "Approximate"] } as const;

export function Viewer({ target, onBack }: { target: Target | null; onBack: () => void }) {
  const [a, setA] = useState<Analysis | null>(null);
  const [c, setC] = useState<Coach | null>(null);
  const [cDone, setCDone] = useState(false); // coach request finished (it may fail: older analyses have none)
  const [rep, setRep] = useState<ReplayDetail | null>(null);
  const [err, setErr] = useState<unknown>(null);
  const [idx, setIdx] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(2);
  const [sel, setSel] = useState<number | null>(null); // tick the selected play lands on
  const [trust, setTrust] = useState(false);
  const [view, setView] = useState<"video" | "sim">("video");
  const [focus, setFocus] = useState<Focus | null>(null);
  const focusN = useRef(0);
  const timer = useRef<number | null>(null);

  useEffect(() => {
    setA(null); setC(null); setCDone(false); setRep(null); setErr(null); setIdx(0); setSel(null); setTrust(false); setFocus(null); setView("video");
    if (!target) return;
    api.analysis(target.id, target.side).then(setA).catch(setErr);
    api.coach(target.id, target.side).then(setC).catch(() => setC(null)).finally(() => setCDone(true));
    api.replay(target.id).then(setRep).catch(() => setRep(null));
  }, [target]);

  const n = a?.frames.length ?? 0;
  useEffect(() => {
    if (!playing) return;
    timer.current = window.setInterval(() => setIdx(i => { if (i >= n - 1) { setPlaying(false); return i; } return i + 1; }), 500 / speed);
    return () => { if (timer.current) clearInterval(timer.current); };
  }, [playing, speed, n]);

  const nearest = (tick: number) => { let best = 0; a?.frames.forEach((f, i) => { if (Math.abs(f.tick - tick) < Math.abs(a.frames[best].tick - tick)) best = i; }); return best; };
  const seek = (tick: number) => { if (!a) return; setIdx(nearest(tick)); setPlaying(false); };
  const focusOn = (tick: number) => setFocus({ tick, n: ++focusN.current });
  const pick = (tick: number) => { setSel(tick); seek(tick); focusOn(tick); };
  const pickD = (d: number) => pick(a?.moments.find(m => m.d === d)?.land ?? d + 20); // coach items are keyed by decision tick

  const rows = useMemo(() => (a ? playRows(a, c) : []), [a, c]);
  // open on the costliest lesson (else the first play) so the board isn't empty
  useEffect(() => {
    if (!a || !cDone || sel !== null) return;
    const first = c?.lessons[0]?.d;
    if (first != null) pickD(first); else if (rows[0]) pick(rows[0].tick);
  }, [a, c, cDone]); // eslint-disable-line react-hooks/exhaustive-deps

  const moment = useMemo(() => a?.moments.find(m => m.land === sel), [a, sel]);

  if (!target) return <div className="card empty"><div className="big-ico">📋</div>No report open. <button className="primary" onClick={onBack} style={{ marginLeft: 8 }}>Review a game</button></div>;
  if (err) return <ErrorBox e={err} />;
  if (!a) return <div className="card empty"><span className="spin" /> &nbsp;Loading report…</div>;

  const flipX = c?.flip_x ?? (!!rep?.video && a.mirrored);
  const vmeta = rep?.video && rep.video.layout?.tile_px ? rep.video : null;
  const showVideo = !!vmeta && view === "video";
  const video = rep?.source.startsWith("video:");
  const title = rep ? (video ? rep.source.slice(6).replace(/\.[a-z0-9]+$/i, "") : rep.source.startsWith("sample:") ? `Sample game #${rep.id}` : `Replay #${rep.id}`) : "Game report";
  const frame = a.frames[Math.min(idx, n - 1)];
  const s = a.summary;
  const marks: Mark[] = [];
  if (moment) {
    if (moment.actual.cell) marks.push({ cell: moment.actual.cell, color: "#fb923c", label: "you" });
    if (!moment.recommended.is_actual && moment.recommended.cell) marks.push({ cell: moment.recommended.cell, color: "#34d399", label: "better" });
  }
  const f = a.fidelity;
  const vs = f.video_sync;
  const vclock = (g: number) => mmss(vmeta ? gameToVideo(vmeta, g) : g);
  // video reviews: say how long the simulation matched the recording, which is what the ratings depend on
  const [tcls, tlabel] = vs && vs.checked ? (vs.diverged_at_s == null ? ["good", "Matches your video"] as const : ["amber", `Matches your video until ${vclock(vs.matched_until_s ?? 0)}`] as const) : TRUST[f.grade];
  const result = rep?.summary.result; // from the bottom (team) player's point of view
  const outcome = !result ? null : result === "draw" ? "Draw" : (result === "victory") === (target.side === 0) ? "Win" : "Loss";
  const nGood = rows.filter(r => r.cls === "good").length, nBad = rows.filter(r => r.cls === "bad").length;

  return (
    <>
      <div className="report-head">
        <div>
          <div className="row" style={{ alignItems: "center", gap: 10 }}>
            <button className="ghost" onClick={onBack} style={{ padding: "4px 8px" }}>←</button>
            <h1>{title}</h1>
            {outcome && <span className={`chip ${outcome === "Win" ? "good" : outcome === "Loss" ? "bad" : ""}`}>{outcome}</span>}
            <span className={`chip ${tcls} clickable`} onClick={() => setTrust(t => !t)} title="How closely the simulator reproduced the real game">ⓘ {tlabel}</span>
          </div>
          <div className="matchup row" style={{ flexDirection: "row", alignItems: "center", gap: 14, flexWrap: "wrap" }}>
            <div className="deck">{a.decks[0].map((k, i) => <CardImg key={i} name={k} />)}</div>
            <span className="faint small">vs</span>
            <div className="deck">{a.decks[1].map((k, i) => <CardImg key={i} name={k} />)}</div>
          </div>
        </div>
        <div className="tiles" style={{ gridTemplateColumns: "repeat(3, minmax(100px, 1fr))" }}>
          <div className={`tile ${nBad ? "bad" : "good"}`}><div className="v">{nBad}</div><div className="l">mistakes</div></div>
          <div className={`tile ${s.measured.total_gap_hp > 0 ? "bad" : ""}`}><div className="v">{Math.round(s.measured.total_gap_hp).toLocaleString()}</div><div className="l">tower HP lost to them</div></div>
          <div className="tile good"><div className="v">{nGood}</div><div className="l">good plays</div></div>
        </div>
      </div>

      {trust && <div className="card small stack" style={{ borderColor: "#fbbf2455" }}>
        {vs && vs.checked && vs.diverged_at_s != null && vs.first_difference ? <div>
          The simulation follows your video until <b>{vclock(vs.matched_until_s ?? 0)}</b>, then splits off ({vs.first_difference.tower} tower: {vs.first_difference.real_hp} HP in the video, {vs.first_difference.sim_hp} simulated).
          A close fight there went the other way, so later plays (marked ≈) are rated on a board that differs from yours.</div>
          : <div>Reproduced <b>{f.plays_reproduced[0]}/{f.plays_planned[0]}</b> of your plays and <b>{f.plays_reproduced[1]}/{f.plays_planned[1]}</b> of your opponent's.
          {f.grade === "diverged" && " The simulation drifts from the real game, so HP numbers are approximate."}</div>}
        {[...(c?.caveats ?? []), ...f.notes].map((x, i) => <div key={i} className="dim">• {x}</div>)}
      </div>}

      <div className="report">
        <aside>
          <div className="card arena-card">
            {vmeta && <div className="seg" style={{ marginBottom: 10, width: "100%" }}>
              <button className={view === "video" ? "on" : ""} style={{ flex: 1 }} onClick={() => setView("video")}>Video</button>
              <button className={view === "sim" ? "on" : ""} style={{ flex: 1 }} onClick={() => setView("sim")}>Simulation</button>
            </div>}
            {showVideo ? <VideoBoard rid={target.id} meta={vmeta!} mirrored={a.mirrored} moment={moment} focus={focus} onTick={tk => setIdx(nearest(tk))} />
            : <><div className="arena-wrap"><Arena frame={frame} marks={marks} flipX={flipX} /></div>
            <div className="controls">
              <button className="primary" onClick={() => setPlaying(p => !p)} style={{ width: 44 }}>{playing ? "❚❚" : "▶"}</button>
              <input type="range" min={0} max={n - 1} value={idx} onChange={e => { setIdx(+e.target.value); setPlaying(false); }} />
              <span className="mono small dim" style={{ minWidth: 34 }}>{mmss(frame.tick / 20)}</span>
              <select value={speed} onChange={e => setSpeed(+e.target.value)}>{[1, 2, 4, 8].map(x => <option key={x} value={x}>{x}×</option>)}</select>
            </div>
            {moment && <div className="legend">
              <span><i style={{ background: "#fb923c" }} />you: {altDesc(moment.actual, flipX)}</span>
              {!moment.recommended.is_actual && <span><i style={{ background: "var(--good)" }} />better: {altDesc(moment.recommended, flipX)}</span>}
            </div>}
            </>}
          </div>
        </aside>

        <section>
          {c && <CoachSummary c={c} />}
          <PlayList rows={rows} sel={sel} onPick={pick} vmeta={vmeta} />
          {c && <Habits c={c} onSeek={pickD} />}
          <Graph a={a} tick={frame.tick} onSeek={tk => { seek(tk); if (showVideo) focusOn(tk); }} moments={a.moments} />

          <details className="card">
            <summary><b>Details</b></summary>
            <div style={{ marginTop: 12 }}>
              {moment && <><div className="section-title">Options tested at {mmss(moment.t)}</div><Alternatives m={moment} flipX={flipX} /></>}
              <div className="stack small" style={{ marginTop: 14 }}>
                <div><Badge kind="measured" /> {s.measured.moments_evaluated} plays measured, {s.measured.mistakes} mistakes ({s.measured.blunders} blunders)</div>
                <div><Badge kind="policy" /> {s.policy.same_card_as_engine_top1} of {s.policy.decisions_with_play} plays used the engine's top card</div>
                <div><Badge kind="heuristic" /> {s.heuristic.seconds_at_full_elixir.toFixed(0)}s at full elixir</div>
                <div className="faint">Engine {a.engine.checkpoint} · {a.engine.rollouts.k} rollouts × {a.engine.rollouts.horizon_ticks / 20}s · analysed in {a.elapsed_s}s</div>
              </div>
            </div>
          </details>
        </section>
      </div>
    </>
  );
}
