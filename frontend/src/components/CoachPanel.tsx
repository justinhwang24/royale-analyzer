import type { Alt, Coach, Moment } from "../types";
import { cardName } from "../cards";
import { CardImg } from "./Bits";

export function CoachSummary({ c }: { c: Coach }) {
  return (
    <div className="card">
      <div className="headline">{c.headline}</div>
      {c.drill && <div className="dim small" style={{ marginTop: 6 }}>🎯 {c.drill.replace(/^Next \d+ games:\s*/i, "")}</div>}
    </div>
  );
}

export function Habits({ c, onSeek }: { c: Coach; onSeek: (d: number) => void }) {
  if (!c.habits.length) return null;
  return (
    <div className="card">
      <h3>Habits to fix</h3>
      <div className="habits compact">
        {c.habits.slice(0, 3).map(h => (
          <div key={h.habit} className="habit">
            <div className="t">{h.habit}{h.hp_cost ? <span className="faint small" style={{ fontWeight: 400, textTransform: "none" }}> · ≈{h.hp_cost.toLocaleString()} HP</span> : null}</div>
            <p style={{ margin: 0 }}>{h.advice}</p>
            {h.moments && h.moments.length > 0 && <div className="when">{h.examples.map((ex, j) => {
              const d = h.moments?.[j];
              return d != null ? <span key={j} className="chip clickable" onClick={() => onSeek(d)}>▶ {ex.split(" ")[0]}</span> : null;
            })}</div>}
          </div>))}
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
      <div className="faint small" style={{ marginTop: 6 }}>{m.n_rollouts} simulator rollouts, {m.horizon_s}s each.</div>
    </>
  );
}
