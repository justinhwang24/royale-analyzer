import type { Frame } from "../types";
import { unitName } from "../cards";

export interface Mark { cell: number[]; color: string; label: string }

/** One name label per crowded spot: units close to an already-labelled unit stay unlabelled (hover still shows the name). */
function labelIds(frame: Frame | undefined): Set<number> {
  const out = new Set<number>(), pts: [number, number][] = [];
  for (const e of frame?.ents ?? []) {
    if (e.k === 2 || e.k === 3 || pts.some(([x, y]) => Math.abs(x - e.x) < 2.2 && Math.abs(y - e.y) < 1.4)) continue;
    out.add(e.id); pts.push([e.x, e.y]);
  }
  return out;
}
const YOU = "#4c9aff", OPP = "#f26464";

export function Arena({ frame, marks, flipX = false }: { frame: Frame | undefined; marks: Mark[]; flipX?: boolean }) {
  const flipY = (y: number) => 32 - y;
  const fx = (x: number) => (flipX ? 18 - x : x); // recordings: draw the arena the way the player saw it
  const cx0 = (c: number) => (flipX ? 17 - c : c);
  const labels = labelIds(frame);
  return (
    <svg viewBox="0 0 18 32" style={{ width: "100%", display: "block" }}>
      <defs>
        <pattern id="tiles" width="2" height="2" patternUnits="userSpaceOnUse">
          <rect width="2" height="2" fill="#2f6b3f" /><rect width="1" height="1" fill="#34743f" /><rect x="1" y="1" width="1" height="1" fill="#34743f" />
        </pattern>
        <linearGradient id="river" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stopColor="#2b7bc4" /><stop offset="1" stopColor="#1f5f9e" /></linearGradient>
        <radialGradient id="vignette" cx="50%" cy="50%" r="75%"><stop offset="60%" stopColor="#000" stopOpacity="0" /><stop offset="100%" stopColor="#000" stopOpacity="0.45" /></radialGradient>
      </defs>
      <rect x={0} y={0} width={18} height={32} fill="url(#tiles)" />
      <rect x={0} y={0} width={18} height={15} fill={OPP} fillOpacity={0.05} /><rect x={0} y={17} width={18} height={15} fill={YOU} fillOpacity={0.05} />
      <rect x={0} y={15} width={18} height={2} fill="url(#river)" />
      {[2.5, 13.5].map(bx => <g key={bx}><rect x={bx} y={14.8} width={2} height={2.4} rx={0.2} fill="#a27b4d" /><rect x={bx} y={14.8} width={2} height={2.4} rx={0.2} fill="none" stroke="#6e5232" strokeWidth={0.08} />
        {[15.3, 15.8, 16.3, 16.8].map(y => <line key={y} x1={bx} x2={bx + 2} y1={y} y2={y} stroke="#6e5232" strokeWidth={0.05} />)}</g>)}
      <rect x={0} y={0} width={18} height={32} fill="url(#vignette)" />

      {marks.map((m, i) => {
        const x = cx0(m.cell[0]), y = 31 - m.cell[1];
        return <g key={i}>
          <rect x={x - 0.15} y={y - 0.15} width={1.3} height={1.3} rx={0.3} fill={m.color} fillOpacity={0.35} stroke={m.color} strokeWidth={0.12} />
          <circle cx={x + 0.5} cy={y + 0.5} r={1.4} fill="none" stroke={m.color} strokeWidth={0.07} strokeDasharray="0.25 0.18" opacity={0.9} />
          <rect x={x + 0.5 - 1.25} y={y - 1.35} width={2.5} height={0.85} rx={0.42} fill={m.color} />
          <text x={x + 0.5} y={y - 0.72} fontSize={0.6} fontWeight={700} fill="#0b0e15" textAnchor="middle">{m.label}</text>
        </g>;
      })}

      {frame?.spells.map((s, i) => { const col = s.t === 0 ? YOU : OPP;
        return <circle key={i} cx={fx(s.x)} cy={flipY(s.y)} r={1.5} fill={col} fillOpacity={0.2} stroke={col} strokeWidth={0.08} strokeDasharray="0.3 0.2" />; })}

      {frame?.ents.map(e => {
        const col = e.t === 0 ? YOU : OPP;
        const tower = e.k === 2 || e.k === 3;
        const w = tower ? (e.k === 2 ? 3.4 : 2.6) : 0.95;
        const f = Math.max(0, Math.min(1, e.hp / Math.max(1, e.mhp)));
        const cx = fx(e.x), cy = flipY(e.y);
        if (tower && e.hp <= 0) return <g key={e.id} opacity={0.6}><rect x={cx - w / 2} y={cy - w / 2} width={w} height={w} rx={0.4} fill="#00000055" stroke="#ffffff30" strokeWidth={0.06} />
          <text x={cx} y={cy + 0.35} fontSize={1} textAnchor="middle">💥</text></g>;
        const hpBar = <><rect x={cx - w / 2} y={cy - w / 2 - 0.42} width={w} height={0.24} rx={0.12} fill="#000a" />
          <rect x={cx - w / 2} y={cy - w / 2 - 0.42} width={w * f} height={0.24} rx={0.12} fill={f > 0.5 ? "#34d399" : f > 0.25 ? "#fbbf24" : "#f87171"} /></>;
        if (tower) return (
          <g key={e.id}>
            <rect x={cx - w / 2} y={cy - w / 2} width={w} height={w} rx={0.45} fill={col} fillOpacity={0.28} stroke={col} strokeWidth={0.12} />
            <rect x={cx - w / 2 + 0.35} y={cy - w / 2 + 0.35} width={w - 0.7} height={w - 0.7} rx={0.3} fill={col} fillOpacity={0.35} />
            <text x={cx} y={cy + 0.28} fontSize={0.72} fontWeight={700} fill="#fff" textAnchor="middle">{Math.max(0, e.hp)}</text>
            {hpBar}
          </g>);
        return (
          <g key={e.id}>
            <title>{unitName(e.n)}</title>
            {e.f ? <ellipse cx={cx} cy={cy + 0.75} rx={0.38} ry={0.14} fill="#0006" /> : null}
            <circle cx={cx} cy={cy} r={w / 2} fill={col} stroke="#0b0e15" strokeWidth={0.08} opacity={e.f ? 0.85 : 1} />
            {e.f ? <circle cx={cx} cy={cy} r={w / 2 + 0.12} fill="none" stroke="#fff" strokeWidth={0.06} strokeDasharray="0.18 0.12" /> : null}
            {hpBar}
            {labels.has(e.id) && <text x={cx} y={cy + w / 2 + 0.68} fontSize={0.55} fontWeight={600} fill="#fff" textAnchor="middle" stroke="#0b0e15" strokeWidth={0.12} paintOrder="stroke">{unitName(e.n).slice(0, 12)}</text>}
          </g>
        );
      })}
    </svg>
  );
}
