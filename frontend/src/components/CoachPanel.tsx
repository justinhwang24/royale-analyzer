import type { Alt, Coach, Lesson, Moment } from "../types";
import { cardName } from "../cards";
import { Badge, CardImg } from "./Bits";

const SEV: Record<string, { label: string; cls: string }> = {
  blunder: { label: "Blunder", cls: "blunder" }, mistake: { label: "Mistake", cls: "mistake" },
  inaccuracy_unconfirmed: { label: "Worth checking", cls: "check" }, no_clear_difference: { label: "Fine", cls: "good" },
};
export const when = (l: { clock: string; video_clock: string | null }) => l.video_clock ?? l.clock;

export function CoachSummary({ c, onSeek }: { c: Coach; onSeek: (d: number) => void }) {
  const maxCost = Math.max(1, ...c.habits.map(h => h.hp_cost ?? 0));
  return (
    <div className="card">
      <div className="section-title" style={{ marginTop: 0 }}>Coach's verdict</div>
      <div className="headline">{c.headline}</div>
      {c.habits.length > 0 && <>
        <div className="section-title">Habits to fix</div>
        <div className="habits">
          {c.habits.map((h, i) => (
            <div key={h.habit} className="habit">
              <div className="n">{i + 1}</div>
              <div className="t">{h.habit} {h.source === "heuristic" && <Badge kind="heuristic" />}</div>
              <p>{h.advice}{h.detail ? ` (${h.detail})` : ""}</p>
              {h.hp_cost ? <>
                <div className="bar red"><div style={{ width: `${(h.hp_cost / maxCost) * 100}%` }} /></div>
                <div className="faint small" style={{ marginTop: 4 }}>≈{h.hp_cost.toLocaleString()} tower HP{h.times ? ` · ${h.times}×` : ""}</div>
              </> : null}
              {h.examples.length > 0 && <div className="when">{h.examples.map((ex, j) => {
                const d = h.moments?.[j];
                return <span key={j} className={`chip ${d != null ? "clickable" : ""}`} onClick={() => d != null && onSeek(d)}>▶ {ex}</span>;
              })}</div>}
            </div>))}
        </div>
      </>}
      {c.drill && <div className="callout"><span className="ico">🎯</span><div><b>Next games:</b> {c.drill.replace(/^Next \d+ games:\s*/i, "")}</div></div>}
    </div>
  );
}

export function LessonCard({ l, m, sel, onSelect, flipX }: { l: Lesson; m: Moment | undefined; sel: boolean; onSelect: () => void; flipX: boolean }) {
  const sev = SEV[l.severity] ?? { label: l.severity, cls: "check" };
  return (
    <div className={`moment ${sev.cls} ${sel ? "sel" : ""}`} onClick={onSelect}>
      <div className="stripe" />
      <div className="body">
        <div className="hd">
          <span className="clock">{when(l)}</span>
          <span className={`chip ${sev.cls === "blunder" || sev.cls === "mistake" ? "bad" : "amber"}`}>{sev.label}</span>
          <span className="cat">{l.category}</span>
          {l.gap_hp > 0 && <span className="faint small" style={{ marginLeft: "auto" }}>{l.confidence === "measured" ? "" : "~"}{l.gap_hp.toLocaleString()} HP</span>}
        </div>
        <div className="what">{l.what_happened}</div>
        <div className="fix">→ {l.do_instead}</div>
        {sel && <>
          <div className="compare">
            <div className="opt you">{m?.actual.card && <CardImg name={m.actual.card} />}<div><div className="lbl">You played</div>{l.actual}</div></div>
            <div className="arrow">→</div>
            <div className="opt best">{m?.recommended.card && <CardImg name={m.recommended.card} />}<div><div className="lbl">Better</div>{l.better}</div></div>
          </div>
          <div className="board-facts">
            <span className="chip">⚡ you {l.board.your_elixir} · opp ~{l.board.opp_elixir}</span>
            {l.board.threats && <span className="chip bad">threat: {l.board.threats}</span>}
            {l.board.your_push && <span className="chip blue">your push: {l.board.your_push}</span>}
            {l.board.double_elixir && <span className="chip amber">double elixir</span>}
            {l.video_clock && <span className="chip">game clock {l.clock}</span>}
            {l.confidence === "unconfirmed" && <span className="chip amber">not statistically confirmed</span>}
          </div>
          {m && <details style={{ marginTop: 10 }} onClick={e => e.stopPropagation()}>
            <summary className="small">Every option the engine tested</summary>
            <Alternatives m={m} flipX={flipX} />
          </details>}
        </>}
      </div>
    </div>
  );
}

const f0 = (x: number) => (x >= 0 ? "+" : "") + x.toFixed(0);
export const altDesc = (a: Alt, flipX: boolean) => a.type === "wait" ? "Wait" : a.type === "ability" ? `Ability ${a.slot}`
  : `${cardName(a.card)} @ ${a.cell ? `${flipX ? 17 - a.cell[0] : a.cell[0]},${a.cell[1]}` : "?"}`;

export function Alternatives({ m, flipX }: { m: Moment; flipX: boolean }) {
  return (
    <>
      <table style={{ marginTop: 8, fontSize: 13 }}>
        <thead><tr><th>Option</th><th title="enemy tower HP lost − own tower HP lost over the rollout horizon">Tower-HP swing</th><th>vs yours</th><th>Better in</th><th title="raw policy output, uncalibrated">Engine pick</th></tr></thead>
        <tbody>{m.ranked.map(o => (
          <tr key={o.id} style={o.is_actual ? { background: "#fb923c14" } : undefined}>
            <td style={{ display: "flex", alignItems: "center", gap: 6 }}>{o.card ? <CardImg name={o.card} /> : <span className="cardtxt">⏸</span>}{altDesc(o, flipX)} {o.is_actual && <span className="chip" style={{ padding: "0 7px" }}>yours</span>}</td>
            <td className="mono">{f0(o.measured.mean)} <span className="faint">±{o.measured.sem.toFixed(0)}</span></td>
            <td className={`mono ${(o.measured.diff_vs_actual ?? 0) > 0 ? "win" : ""}`}>{o.measured.diff_vs_actual === undefined ? "–" : f0(o.measured.diff_vs_actual)}</td>
            <td className="mono">{o.measured.frac_better === undefined ? "–" : `${Math.round(o.measured.frac_better * 100)}%`}</td>
            <td className="mono faint">{(o.policy_prob * 100).toFixed(1)}%</td></tr>))}</tbody>
      </table>
      <div className="faint small" style={{ marginTop: 6 }}>Mean of {m.n_rollouts} paired simulator rollouts over {m.horizon_s}s after the card lands. The opponent replays their recorded plays. This is a simulator measurement, not a win probability.</div>
    </>
  );
}

export function GoodStuff({ c, onSeek }: { c: Coach; onSeek: (d: number) => void }) {
  if (!c.strengths.length && !c.good_moments.length) return null;
  return (
    <div className="card">
      <h3>✅ What went well</h3>
      {c.strengths.map((s, i) => <div key={i} style={{ marginBottom: 4 }}>{s}</div>)}
      {c.good_moments.length > 0 && <div className="when" style={{ display: "flex", gap: 6, flexWrap: "wrap", marginTop: 10 }}>
        {c.good_moments.map(g => <span key={g.d} className="chip good clickable" onClick={() => onSeek(g.d)} title={g.move}>▶ {g.video_clock ?? g.clock} · {g.move.split(" (")[0]}</span>)}
      </div>}
    </div>
  );
}
