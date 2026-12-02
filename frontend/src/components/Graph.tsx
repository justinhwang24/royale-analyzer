import { useState } from "react";
import type { Analysis, Moment } from "../types";
import { mmss } from "./Bits";

const YOU = "#4c9aff", OPP = "#f26464", GRID = "#263049", INK = "#8b95ad";

/** Two aligned charts on one time axis (no dual y-axis): tower-HP lead, then elixir. Hover shows values; click seeks. */
export function Graph({ a, tick, onSeek, moments }: { a: Analysis; tick: number; onSeek: (tick: number) => void; moments: Moment[] }) {
  const [hover, setHover] = useState<number | null>(null);
  const S = a.series;
  if (S.length < 2) return null;
  const W = 720, L = 48, R = 62, H1 = 130, H2 = 80, GAP = 30, TOP = 22;
  const maxT = S[S.length - 1].tick || 1;
  const maxB = Math.max(500, ...S.map(s => Math.abs(s.balance)));
  const x = (t: number) => L + (t / maxT) * (W - L - R);
  const yb = (v: number) => TOP + H1 / 2 - (v / maxB) * (H1 / 2 - 4);
  const e0 = TOP + H1 + GAP;
  const ye = (v: number) => e0 + H2 - (v / 10) * H2;
  const line = (pts: [number, number][]) => pts.map((p, i) => (i ? "L" : "M") + p[0].toFixed(1) + " " + p[1].toFixed(1)).join(" ");
  const bal = S.map(s => [x(s.tick), yb(s.balance)] as [number, number]);
  const area = `${line(bal)} L ${x(maxT)} ${yb(0)} L ${x(0)} ${yb(0)} Z`;
  const total = e0 + H2 + 20;
  const near = (t: number) => S.reduce((b, s) => (Math.abs(s.tick - t) < Math.abs(b.tick - t) ? s : b), S[0]);
  const toTick = (e: React.MouseEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    return Math.max(0, Math.min(maxT, (((e.clientX - r.left) / r.width) * W - L) / (W - L - R) * maxT));
  };
  const h = hover != null ? near(hover) : null;
  const last = S[S.length - 1];
  const fmt = (v: number) => (v > 0 ? "+" : "") + Math.round(v).toLocaleString();

  return (
    <div className="card">
      <h3>How the game went <span className="faint small" style={{ fontWeight: 400 }}>· simulated · click to jump</span></h3>
      <div style={{ position: "relative" }}>
        <svg viewBox={`0 0 ${W} ${total}`} style={{ width: "100%", cursor: "crosshair", display: "block" }}
          onMouseMove={e => setHover(toTick(e))} onMouseLeave={() => setHover(null)} onClick={e => onSeek(Math.round(toTick(e) / 10) * 10)}>
          <defs>
            <clipPath id="above"><rect x={0} y={0} width={W} height={yb(0)} /></clipPath>
            <clipPath id="below"><rect x={0} y={yb(0)} width={W} height={H1} /></clipPath>
          </defs>
          {/* panel 1: tower-HP lead */}
          <text x={L} y={10} fontSize={10} fontWeight={600} fill={INK}>Tower-HP lead</text>
          {[maxB, 0, -maxB].map(v => <g key={v}><line x1={L} x2={W - R} y1={yb(v)} y2={yb(v)} stroke={GRID} strokeWidth={v === 0 ? 1 : 0.5} />
            <text x={L - 6} y={yb(v) + 3} fontSize={9} fill={INK} textAnchor="end">{v === 0 ? "even" : fmt(v)}</text></g>)}
          <path d={area} fill={YOU} fillOpacity={0.18} clipPath="url(#above)" />
          <path d={area} fill={OPP} fillOpacity={0.18} clipPath="url(#below)" />
          <path d={line(bal)} fill="none" stroke="#e9edf5" strokeWidth={2} strokeLinejoin="round" />
          <text x={W - R + 6} y={yb(maxB * 0.6)} fontSize={9} fill={INK}>you ahead</text>
          <text x={W - R + 6} y={yb(-maxB * 0.6)} fontSize={9} fill={INK}>behind</text>
          {moments.map(m => { const bad = m.verdict === "blunder" || m.verdict === "mistake";
            return <g key={m.d} style={{ cursor: "pointer" }} onClick={ev => { ev.stopPropagation(); onSeek(m.d); }}>
              <line x1={x(m.land)} x2={x(m.land)} y1={TOP} y2={e0 + H2} stroke={bad ? OPP : INK} strokeWidth={1} strokeDasharray="2 3" opacity={0.7} />
              {bad && <circle cx={x(m.land)} cy={TOP + 2} r={4} fill={OPP} stroke="#131927" strokeWidth={2} />}
            </g>; })}

          {/* panel 2: elixir */}
          <text x={L} y={e0 - 10} fontSize={10} fontWeight={600} fill={INK}>Elixir</text>
          {[10, 5, 0].map(v => <g key={v}><line x1={L} x2={W - R} y1={ye(v)} y2={ye(v)} stroke={GRID} strokeWidth={0.5} />
            <text x={L - 6} y={ye(v) + 3} fontSize={9} fill={INK} textAnchor="end">{v}</text></g>)}
          <path d={line(S.map(s => [x(s.tick), ye(s.opp_elixir)]))} fill="none" stroke={OPP} strokeWidth={1.5} opacity={0.85} />
          <path d={line(S.map(s => [x(s.tick), ye(s.own_elixir)]))} fill="none" stroke={YOU} strokeWidth={2} />
          <text x={W - R + 6} y={ye(last.own_elixir) + 3} fontSize={9} fill="#e9edf5">you</text>
          <text x={W - R + 6} y={ye(last.opp_elixir) + (Math.abs(last.opp_elixir - last.own_elixir) < 1.5 ? 13 : 3)} fontSize={9} fill="#e9edf5">opp</text>

          {/* time axis */}
          {Array.from({ length: Math.floor(maxT / 1200) + 1 }, (_, i) => i * 1200).map(t => <text key={t} x={x(t)} y={total - 4} fontSize={9} fill={INK} textAnchor="middle">{mmss(t / 20)}</text>)}
          <line x1={x(tick)} x2={x(tick)} y1={TOP} y2={e0 + H2} stroke="#e9edf5" strokeWidth={1.5} />
          {h && <g pointerEvents="none">
            <line x1={x(h.tick)} x2={x(h.tick)} y1={TOP} y2={e0 + H2} stroke="#e9edf5" strokeWidth={0.75} opacity={0.5} />
            <circle cx={x(h.tick)} cy={yb(h.balance)} r={4} fill="#e9edf5" stroke="#131927" strokeWidth={2} />
            <circle cx={x(h.tick)} cy={ye(h.own_elixir)} r={4} fill={YOU} stroke="#131927" strokeWidth={2} />
            <circle cx={x(h.tick)} cy={ye(h.opp_elixir)} r={4} fill={OPP} stroke="#131927" strokeWidth={2} />
          </g>}
        </svg>
        {h && <div className="tooltip" style={{ left: `${(x(h.tick) / W) * 100}%` }}>
          <b>{mmss(h.tick / 20)}</b>
          <div>Tower-HP lead <span className="mono">{fmt(h.balance)}</span></div>
          <div><i style={{ background: YOU }} />Your elixir <span className="mono">{h.own_elixir.toFixed(1)}</span></div>
          <div><i style={{ background: OPP }} />Opp elixir <span className="mono">{h.opp_elixir.toFixed(1)}</span></div>
        </div>}
      </div>
      <div className="legend"><span><i style={{ background: YOU }} />you</span><span><i style={{ background: OPP }} />opponent</span><span><i style={{ background: OPP, borderRadius: 5 }} />measured mistake</span><span className="faint">dashed lines = moments the engine tested</span></div>
    </div>
  );
}
