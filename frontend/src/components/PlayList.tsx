import { useState } from "react";
import { cardName } from "../cards";
import type { Analysis, Coach, Lesson, Moment, VideoMeta } from "../types";
import { CardImg, mmss } from "./Bits";
import { gameToVideo } from "./VideoBoard";

type Cls = "bad" | "amber" | "good" | "ok" | "none";
export interface PlayRow { tick: number; card: string; ability: boolean; label: string; cls: Cls; tip: string; moment?: Moment; lesson?: Lesson; drifted: boolean }

const isBad = (c: Cls) => c === "bad";
const isGood = (c: Cls) => c === "good";

/** Every play of the reviewed player, rated by the engine's measurement where it measured one. */
export function playRows(a: Analysis, c: Coach | null): PlayRow[] {
  const acts = (a.decisions ?? []).filter(x => x.kind === "act");
  const great = new Set(c?.good_moments.map(g => g.d));
  return a.plays.filter(p => p.team === 0).map(p => {
    const dec = acts.find(x => x.land === p.tick) ?? acts.find(x => Math.abs(x.land - p.tick) <= 3);
    const m = a.moments.find(x => x.land === p.tick) ?? (dec ? a.moments.find(x => x.d === dec.d) : undefined);
    const lesson = m ? c?.lessons.find(l => l.d === m.d) : undefined;
    const ability = p.type === "ability";
    let label = "Not checked", cls: Cls = "none", tip = "The engine didn't measure this play.";
    if (ability) { label = "Ability"; tip = "Ability activation."; }
    else if (m) {
      tip = "Measured in the simulator.";
      if (m.verdict === "blunder") { label = "Blunder"; cls = "bad"; }
      else if (m.verdict === "mistake") { label = "Mistake"; cls = "bad"; }
      else if (m.verdict === "inaccuracy_unconfirmed") { label = "Unsure"; cls = "amber"; tip = "Maybe worse than the alternative; not confirmed."; }
      else if (great.has(m.d)) { label = "Great"; cls = "good"; }
      else if (m.recommended.is_actual) { label = "Best"; cls = "good"; }
      else { label = "Good"; cls = "good"; tip = "No clearly better option."; }
    } else if (dec?.top?.[0]?.card && dec.top[0].card === p.card) {
      label = "OK"; cls = "ok"; tip = "Not measured; the engine's top pick was the same card.";
    }
    const div = a.fidelity.video_sync?.diverged_at_s;
    const drifted = div != null && p.tick / 20 >= div;
    return { tick: p.tick, card: p.card, ability, label, cls, tip, moment: m, lesson, drifted };
  });
}

export function PlayList({ rows, sel, onPick, vmeta }: { rows: PlayRow[]; sel: number | null; onPick: (tick: number) => void; vmeta: VideoMeta | null }) {
  const [filter, setFilter] = useState<"all" | "bad" | "good">("all");
  const nBad = rows.filter(r => isBad(r.cls)).length, nGood = rows.filter(r => isGood(r.cls)).length;
  const shown = rows.filter(r => filter === "all" || (filter === "bad" ? isBad(r.cls) : isGood(r.cls)));
  const clock = (tick: number) => mmss(vmeta ? gameToVideo(vmeta, tick / 20) : tick / 20);
  return (
    <div className="card">
      <div className="row" style={{ alignItems: "center", justifyContent: "space-between", marginBottom: 10 }}>
        <h3 style={{ margin: 0 }}>Your plays</h3>
        <div className="seg">
          <button className={filter === "all" ? "on" : ""} onClick={() => setFilter("all")}>All {rows.length}</button>
          <button className={filter === "bad" ? "on" : ""} onClick={() => setFilter("bad")}>Bad {nBad}</button>
          <button className={filter === "good" ? "on" : ""} onClick={() => setFilter("good")}>Good {nGood}</button>
        </div>
      </div>
      <div className="plays">
        {shown.map(r => {
          const on = sel === r.tick, l = r.lesson, m = r.moment;
          return (
            <div key={r.tick} className={`play ${r.cls} ${on ? "sel" : ""}`} onClick={() => onPick(r.tick)}>
              <div className="ph">
                <span className="mono dim">{clock(r.tick)}</span>
                <CardImg name={r.card} />
                <span className="pname">{r.ability ? `${cardName(r.card)} ability` : cardName(r.card)}</span>
                {r.drifted && <span className="faint small" title="After the simulation split off from your video: rated on a board that differs from yours">≈</span>}
                {r.cls === "none" ? <span className="faint small" title={r.tip}>{r.label}</span> : <span className={`chip ${r.cls === "ok" ? "good" : r.cls}`} title={r.tip}>{r.label}</span>}
                {l && l.gap_hp > 0 && <span className="faint small">−{l.gap_hp.toLocaleString()} HP</span>}
              </div>
              {on && l && <div className="pd">
                <div>{l.what_happened}</div>
                <div className="fix">→ {l.better}</div>
              </div>}
              {on && !l && m && !m.recommended.is_actual && (r.cls === "bad" || r.cls === "amber") && <div className="pd"><div className="fix">→ Better: {m.recommended.type === "wait" ? "wait" : cardName(m.recommended.card)}</div></div>}
            </div>
          );
        })}
        {!shown.length && <div className="faint small">Nothing here.</div>}
      </div>
    </div>
  );
}
