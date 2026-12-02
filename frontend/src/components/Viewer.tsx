import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import type { Analysis, Coach, ReplayDetail } from "../types";
import { Arena, type Mark } from "./Arena";
import { Badge, CardImg, ErrorBox, mmss } from "./Bits";
import { Alternatives, altDesc, CoachSummary, GoodStuff, LessonCard } from "./CoachPanel";
import { Graph } from "./Graph";
import { type Focus, VideoBoard } from "./VideoBoard";

type Target = { id: number; side: number };
const TRUST = { exact: ["good", "High confidence"], partial: ["amber", "Mostly reproduced"], diverged: ["amber", "Approximate"] } as const;

export function Viewer({ target, onBack }: { target: Target | null; onBack: () => void }) {
  const [a, setA] = useState<Analysis | null>(null);
  const [c, setC] = useState<Coach | null>(null);
  const [rep, setRep] = useState<ReplayDetail | null>(null);
  const [err, setErr] = useState<unknown>(null);
  const [idx, setIdx] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(2);
  const [sel, setSel] = useState<number | null>(null);
  const [trust, setTrust] = useState(false);
  const [allLessons, setAllLessons] = useState(false);
  const [view, setView] = useState<"video" | "sim">("video");
  const [focus, setFocus] = useState<Focus | null>(null);
  const focusN = useRef(0);
  const timer = useRef<number | null>(null);

  useEffect(() => {
    setA(null); setC(null); setRep(null); setErr(null); setIdx(0); setSel(null); setTrust(false); setFocus(null); setView("video");
    if (!target) return;
    api.analysis(target.id, target.side).then(setA).catch(setErr);
    api.coach(target.id, target.side).then(setC).catch(() => setC(null));
    api.replay(target.id).then(setRep).catch(() => setRep(null));
  }, [target]);

  const n = a?.frames.length ?? 0;
  useEffect(() => {
    if (!playing) return;
    timer.current = window.setInterval(() => setIdx(i => { if (i >= n - 1) { setPlaying(false); return i; } return i + 1; }), 500 / speed);
    return () => { if (timer.current) clearInterval(timer.current); };
  }, [playing, speed, n]);

  const seek = (tick: number) => {
    if (!a) return;
    let best = 0;
    a.frames.forEach((f, i) => { if (Math.abs(f.tick - tick) < Math.abs(a.frames[best].tick - tick)) best = i; });
    setIdx(best); setPlaying(false);
  };
  const focusOn = (tick: number, mode: Focus["mode"] = "before") => setFocus({ tick, n: ++focusN.current, mode });
  const pick = (d: number) => {
    setSel(d); seek(d);
    const m = a?.moments.find(x => x.d === d);
    focusOn(m ? m.land : d);
  };

  // open on the most important lesson so the board isn't empty
  useEffect(() => { if (a && c && sel === null) { const first = c.lessons[0]?.d ?? a.moments[0]?.d; if (first != null) pick(first); } }, [a, c]); // eslint-disable-line react-hooks/exhaustive-deps

  const moment = useMemo(() => a?.moments.find(m => m.d === sel), [a, sel]);

  if (!target) return <div className="card empty"><div className="big-ico">📋</div>No report open. <button className="primary" onClick={onBack} style={{ marginLeft: 8 }}>Review a game</button></div>;
  if (err) return <ErrorBox e={err} />;
  if (!a) return <div className="card empty"><span className="spin" /> &nbsp;Loading report…</div>;

  const flipX = c?.flip_x ?? (!!rep?.video && a.mirrored);
  const vmeta = rep?.video && rep.video.layout?.tile_px ? rep.video : null;
  const showVideo = !!vmeta && view === "video";
  const video = rep?.source.startsWith("video:");
  const title = rep ? (video ? rep.source.slice(6) : rep.source.startsWith("sample:") ? `Sample game #${rep.id}` : `Replay #${rep.id}`) : "Game report";
  const frame = a.frames[Math.min(idx, n - 1)];
  const maxTick = a.frames[n - 1].tick;
  const s = a.summary;
  const marks: Mark[] = [];
  if (moment) {
    if (moment.actual.cell) marks.push({ cell: moment.actual.cell, color: "#fb923c", label: "you" });
    if (!moment.recommended.is_actual && moment.recommended.cell) marks.push({ cell: moment.recommended.cell, color: "#34d399", label: "better" });
  }
  const f = a.fidelity;
  const [tcls, tlabel] = TRUST[f.grade];
  const matched = c?.strengths.find(x => x.includes("critical moments"))?.match(/^(\d+) of (\d+)/);
  const lessons = c ? (allLessons ? c.lessons : c.lessons.slice(0, 5)) : [];
  const lessonD = new Set(c?.lessons.map(l => l.d));
  const result = rep?.summary.result; // from the bottom (team) player's point of view
  const outcome = !result ? null : result === "draw" ? "Draw" : (result === "victory") === (target.side === 0) ? "Win" : "Loss";

  return (
    <>
      <div className="report-head">
        <div>
          <div className="row" style={{ alignItems: "center", gap: 10 }}>
            <button className="ghost" onClick={onBack} style={{ padding: "4px 8px" }}>←</button>
            <h1>{title}</h1>
          </div>
          <div className="meta">
            <span className={`chip ${video ? "blue" : "amber"}`}>{video ? "🎬 your video" : "🎲 sample game"}</span>
            {outcome && <span className={`chip ${outcome === "Win" ? "good" : outcome === "Loss" ? "bad" : ""}`}>{outcome}</span>}
            {rep?.summary.duration_s && <span className="chip">{mmss(rep.summary.duration_s)} game</span>}
            <span className={`chip ${tcls} clickable`} onClick={() => setTrust(t => !t)} title="How closely the simulator reproduced the real game">ⓘ {tlabel}</span>
          </div>
          <div className="matchup">
            <div><div className="side-label" style={{ color: "var(--you)" }}>You</div><div className="deck lg">{a.decks[0].map((k, i) => <CardImg key={i} name={k} />)}</div></div>
            <div className="vs">VS</div>
            <div><div className="side-label" style={{ color: "var(--opp)" }}>Opponent</div><div className="deck lg">{a.decks[1].map((k, i) => <CardImg key={i} name={k} />)}</div></div>
          </div>
        </div>
        <div className="tiles">
          <div className={`tile ${s.measured.mistakes ? "bad" : "good"}`}><div className="v">{s.measured.mistakes}</div><div className="l">measured mistakes</div></div>
          <div className={`tile ${s.measured.total_gap_hp > 0 ? "bad" : ""}`}><div className="v">{Math.round(s.measured.total_gap_hp).toLocaleString()}</div><div className="l">tower HP thrown away</div></div>
          <div className="tile"><div className="v">{matched ? `${matched[1]}/${matched[2]}` : `${s.policy.same_card_as_engine_top1}/${s.policy.decisions_with_play}`}</div><div className="l">{matched ? "key moments played well" : "plays matching engine"}</div></div>
          <div className="tile"><div className="v">{s.heuristic.seconds_at_full_elixir.toFixed(0)}s</div><div className="l">at full elixir</div></div>
        </div>
      </div>

      {trust && <div className="card" style={{ borderColor: "#fbbf2455" }}>
        <h3>How much to trust this report</h3>
        <div className="stack small">
          <div>The simulator reproduced <b>{f.plays_reproduced[0]}/{f.plays_planned[0]}</b> of your plays and <b>{f.plays_reproduced[1]}/{f.plays_planned[1]}</b> of your opponent's.
            Simulated crowns {a.result.sim_crowns.join("–")} vs real {a.result.real_crowns.join("–")}.</div>
          {f.grade === "diverged" && <div className="dim">The simulated game drifts away from the real one over time, so tower-HP numbers are approximate. The advice about which card and where is still the engine's measured preference at that moment.</div>}
          {f.first_dropped_tick != null && <div className="dim">Plays after {mmss(f.first_dropped_tick / 20)} couldn't be reproduced, so later moments aren't analysed.</div>}
          {[...(c?.caveats ?? []), ...f.notes].map((x, i) => <div key={i} className="dim">• {x}</div>)}
        </div>
      </div>}

      <div className="report">
        <aside>
          <div className="card arena-card">
            {vmeta && <div className="seg" style={{ marginBottom: 10, width: "100%" }}>
              <button className={view === "video" ? "on" : ""} style={{ flex: 1 }} onClick={() => setView("video")}>🎬 Your video</button>
              <button className={view === "sim" ? "on" : ""} style={{ flex: 1 }} onClick={() => setView("sim")}>🧪 Simulation</button>
            </div>}
            {moment && <div className="row small" style={{ gap: 6, marginBottom: 8, alignItems: "center" }}>
              <span className="chip" style={{ color: "#fb923c" }}>● you: {altDesc(moment.actual, flipX)}</span>
              {!moment.recommended.is_actual && <span className="chip good">● better: {altDesc(moment.recommended, flipX)}</span>}
            </div>}
            {showVideo ? <VideoBoard rid={target.id} meta={vmeta!} mirrored={a.mirrored} moment={moment} focus={focus}
              onTick={tk => { let best = 0; a.frames.forEach((fr, i) => { if (Math.abs(fr.tick - tk) < Math.abs(a.frames[best].tick - tk)) best = i; }); setIdx(best); }} />
            : <><div className="arena-wrap"><Arena frame={frame} marks={marks} flipX={flipX} /></div>
            <div className="controls">
              <button className="primary" onClick={() => setPlaying(p => !p)} style={{ width: 44 }}>{playing ? "❚❚" : "▶"}</button>
              <input type="range" min={0} max={n - 1} value={idx} onChange={e => { setIdx(+e.target.value); setPlaying(false); }} />
              <select value={speed} onChange={e => setSpeed(+e.target.value)}>{[1, 2, 4, 8].map(x => <option key={x} value={x}>{x}×</option>)}</select>
            </div>
            </>}
            <Timeline a={a} maxTick={maxTick} tick={frame.tick} sel={sel} lessons={lessonD} onSeek={tk => showVideo ? focusOn(tk) : seek(tk)} onPick={pick} />
            {!showVideo && <><div className="row" style={{ alignItems: "center", gap: 12, marginTop: 10 }}>
              <span className="clock">{mmss(frame.tick / 20)}</span>{frame.ot && <span className="chip amber">overtime</span>}
              <div className="elixir" style={{ flex: 1 }}><span style={{ color: "var(--you)" }}>you</span><div className="bar"><div style={{ width: `${frame.p[0].elixir * 10}%` }} /></div><span className="mono">{frame.p[0].elixir.toFixed(1)}</span></div>
              <div className="elixir" style={{ flex: 1 }}><span style={{ color: "var(--opp)" }}>opp</span><div className="bar"><div style={{ width: `${frame.p[1].elixir * 10}%` }} /></div><span className="mono">{frame.p[1].elixir.toFixed(1)}</span></div>
            </div>
            <div className="hand">{frame.p[0].hand.map((x, i) => <CardImg key={i} name={x} />)}<span className="faint small" style={{ margin: "0 4px 0 8px" }}>next</span>{frame.p[0].next && <span style={{ opacity: .6 }}><CardImg name={frame.p[0].next} /></span>}</div>
            </>}
            <div className="legend">
              {!showVideo && <><span><i style={{ background: "var(--you)" }} />you</span><span><i style={{ background: "var(--opp)" }} />opponent</span></>}
              <span><i style={{ background: "#fb923c" }} />your play</span><span><i style={{ background: "var(--good)" }} />better play</span>
              <span className="faint">{showVideo ? "your recording, with the engine's suggestion drawn on" : flipX ? "left/right as in your video" : a.mirrored ? "mirrored so you're at the bottom" : ""}</span>
            </div>
          </div>
        </aside>

        <section>
          {c ? <CoachSummary c={c} onSeek={pick} /> : <div className="card dim">Coach notes unavailable for this analysis.</div>}

          {c && c.lessons.length > 0 && <>
            <div className="section-title">Key moments <span className="faint" style={{ textTransform: "none", letterSpacing: 0 }}>· click one to see it on the board</span></div>
            {lessons.map(l => <LessonCard key={l.d} l={l} m={a.moments.find(m => m.d === l.d)} sel={sel === l.d} onSelect={() => pick(l.d)} flipX={flipX} />)}
            {c.lessons.length > 5 && <button className="ghost" onClick={() => setAllLessons(x => !x)}>{allLessons ? "Show fewer" : `Show all ${c.lessons.length} moments`}</button>}
          </>}

          {c && <GoodStuff c={c} onSeek={pick} />}

          <Graph a={a} tick={frame.tick} onSeek={tk => { seek(tk); if (showVideo) focusOn(tk); }} moments={a.moments} />

          <details className="card">
            <summary><b>Technical details</b></summary>
            <div style={{ marginTop: 12 }}>
              {moment && !lessonD.has(moment.d) && <><div className="section-title">Selected moment at {mmss(moment.t)}</div><Alternatives m={moment} flipX={flipX} /></>}
              <div className="section-title">Every evaluated moment</div>
              <table style={{ fontSize: 13 }}><tbody>{a.moments.map(m => (
                <tr key={m.d} className="mom" onClick={() => pick(m.d)} style={sel === m.d ? { background: "#5b8cff14" } : undefined}>
                  <td className="mono">{mmss(m.t)}</td><td className={`v-${m.verdict}`}>{m.verdict.replace(/_/g, " ")}</td>
                  <td>{altDesc(m.actual, flipX)}</td><td className="dim">→ {altDesc(m.recommended, flipX)}</td><td className="mono">{m.gap_hp > 0 ? `+${m.gap_hp.toFixed(0)}` : "–"}</td></tr>))}</tbody></table>
              <div className="stack small" style={{ marginTop: 14 }}>
                <div><Badge kind="measured" /> {s.measured.moments_evaluated} moments evaluated, {s.measured.mistakes} mistakes ({s.measured.blunders} blunders), final simulated tower HP {s.measured.final_tower_hp.join(" vs ")}</div>
                <div><Badge kind="policy" /> {s.policy.same_card_as_engine_top1} of {s.policy.decisions_with_play} plays used the engine's top-ranked card</div>
                <div><Badge kind="heuristic" /> {s.heuristic.seconds_at_full_elixir.toFixed(1)}s spent at full elixir</div>
                <div className="faint">Engine {a.engine.checkpoint} ({a.engine.params_millions}M params, {a.engine.device}) · {a.engine.rollouts.k} rollouts × {a.engine.rollouts.horizon_ticks / 20}s · command delay {a.engine.command_delay_ticks} ticks · analysed in {a.elapsed_s}s · reconstruction {f.grade}</div>
              </div>
            </div>
          </details>
        </section>
      </div>
    </>
  );
}

function Timeline({ a, maxTick, tick, sel, lessons, onSeek, onPick }: { a: Analysis; maxTick: number; tick: number; sel: number | null; lessons: Set<number>; onSeek: (t: number) => void; onPick: (d: number) => void }) {
  const pos = (t: number) => `${(t / maxTick) * 100}%`;
  return (
    <div className="timeline" title="grey ticks: your plays · dots: key moments">
      {a.plays.filter(p => p.team === 0).map((p, i) => <div key={i} onClick={() => onSeek(p.tick)} style={{ position: "absolute", left: pos(p.tick), top: 15, width: 2, height: 7, background: "#5d6782", cursor: "pointer" }} />)}
      {a.moments.map(m => {
        const bad = m.verdict === "blunder" || m.verdict === "mistake";
        const col = bad ? "#f87171" : lessons.has(m.d) ? "#fbbf24" : "#34d399";
        return <div key={m.d} onClick={() => onPick(m.d)} title={`${mmss(m.t)} ${m.verdict.replace(/_/g, " ")}`}
          style={{ position: "absolute", left: pos(m.land), top: 4, width: 10, height: 10, marginLeft: -5, borderRadius: 5, cursor: "pointer", background: col, boxShadow: sel === m.d ? `0 0 0 3px ${col}55` : undefined }} />;
      })}
      <div style={{ position: "absolute", left: pos(tick), top: -2, width: 2, height: 28, background: "#fff", borderRadius: 1, pointerEvents: "none" }} />
    </div>
  );
}
