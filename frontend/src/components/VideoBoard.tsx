import { useEffect, useRef, useState } from "react";
import { cardImg } from "../api";
import { cardName } from "../cards";
import type { Alt, Moment, VideoMeta } from "../types";
import { mmss } from "./Bits";

/** Piecewise-linear video <-> game clock map from the anchors the video reader found ([video_s, game_s] pairs). */
function interp(pts: [number, number][], v: number, from: 0 | 1): number {
  const to = 1 - from;
  const p = [...pts].sort((a, b) => a[from] - b[from]);
  if (p.length < 2) return v;
  if (v <= p[0][from]) return p[0][to] + (v - p[0][from]);
  for (let i = 1; i < p.length; i++) {
    const [a, b] = [p[i - 1], p[i]];
    if (v <= b[from]) return a[to] + ((b[to] - a[to]) * (v - a[from])) / Math.max(1e-6, b[from] - a[from]);
  }
  const last = p[p.length - 1];
  return last[to] + (v - last[from]);
}
export const gameToVideo = (m: VideoMeta, gameS: number) => interp(m.anchors, gameS, 1);
export const videoToGame = (m: VideoMeta, videoS: number) => interp(m.anchors, videoS, 0);

export interface Focus { tick: number; n: number }

const LEAD = 0.4; // a selected play opens just before the card lands
const SHOW_BEFORE = 3, SHOW_AFTER = 2; // the suggestion is drawn this long around the play
const JUMP = 5;

/**
 * The real recording with the engine's suggestion drawn on top of the frame.
 * Analysis cells are in the analysed player's frame. For recordings the bottom player's analysis is the mirrored one
 * (the payload stores them as data_i = 0, which the parser treats as owner 1): screen col = 17 - x, row = y.
 * The top player's analysis is unmirrored: col = x, row = 31 - y (see coach_ep in backend/rfa/main.py).
 */
export function VideoBoard({ rid, meta, mirrored, moment, focus, onTick }:
  { rid: number; meta: VideoMeta; mirrored: boolean; moment: Moment | undefined; focus: Focus | null; onTick: (tick: number) => void }) {
  const ref = useRef<HTMLVideoElement>(null);
  const pending = useRef<number | null>(null); // seek requested before the video had loaded
  const [t, setT] = useState(0);
  const [dur, setDur] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [failed, setFailed] = useState<string | null>(null);
  const L = meta.layout;
  const [tw, th] = L.tile_px;
  const [ox, oy] = L.arena_origin_px;

  const momentT = moment ? gameToVideo(meta, moment.land / 20) : null;
  const go = (videoS: number) => {
    const v = ref.current; if (!v) return;
    if (v.readyState < 1) { pending.current = videoS; return; } // the load algorithm would reset currentTime
    v.currentTime = Math.max(0, Math.min(v.duration || videoS, videoS));
  };
  const toggle = () => { const v = ref.current; if (!v) return; if (v.paused) void v.play(); else v.pause(); };
  const jump = (dt: number) => go((ref.current?.currentTime ?? t) + dt);

  useEffect(() => {
    if (!focus) return;
    ref.current?.pause();
    go(gameToVideo(meta, focus.tick / 20) - LEAD);
  }, [focus]); // eslint-disable-line react-hooks/exhaustive-deps

  const onTime = () => {
    const v = ref.current; if (!v) return;
    setT(v.currentTime);
    onTick(Math.max(0, Math.round(videoToGame(meta, v.currentTime) * 20)));
  };

  const px = (cell: number[]) => {
    const col = mirrored ? 17 - cell[0] : cell[0];
    const row = mirrored ? cell[1] : 31 - cell[1];
    return [ox + (col + 0.5) * tw, oy - (row + 0.5) * th];
  };
  // show the suggestion around the moment it is about (just before your card lands until shortly after)
  const near = momentT != null && t >= momentT - SHOW_BEFORE && t <= momentT + SHOW_AFTER;
  const act = moment?.actual, rec = moment?.recommended;
  const recDiffers = !!rec && !rec.is_actual;

  // crop the blurred letterbox around the game panel
  const cropW = L.panel_width || L.width, cropX = L.panel_x0 || 0;

  return (
    <div>
      <div className="vboard" style={{ aspectRatio: `${cropW} / ${L.height}`, cursor: "pointer" }} onClick={toggle} title={playing ? "Click to pause" : "Click to play"}>
        <div className="vinner" style={{ width: `${(L.width / cropW) * 100}%`, left: `${(-cropX / cropW) * 100}%` }}>
          <video ref={ref} src={`/api/replays/${rid}/video`} preload="auto" playsInline muted
            onTimeUpdate={onTime} onSeeked={onTime} onLoadedMetadata={e => {
              const v = e.currentTarget; setDur(v.duration);
              const p = pending.current; pending.current = null;
              if (p != null) v.currentTime = Math.max(0, Math.min(v.duration, p));
            }}
            onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)}
            onError={() => setFailed("The original video couldn't be loaded (moved or deleted from data/videos/, or the browser can't decode it).")} />
          {near && moment && <svg viewBox={`0 0 ${L.width} ${L.height}`} className="voverlay">
            <defs>
              <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#34d399" /></marker>
              <filter id="glow"><feDropShadow dx="0" dy="0" stdDeviation="6" floodColor="#000" floodOpacity="0.9" /></filter>
            </defs>
            {act?.cell && rec?.cell && recDiffers && (() => {
              const [x1, y1] = px(act.cell), [x2, y2] = px(rec.cell);
              const d = Math.hypot(x2 - x1, y2 - y1), r = tw * 1.15;
              if (d < r * 2.2) return null;
              const ux = (x2 - x1) / d, uy = (y2 - y1) / d;
              return <line x1={x1 + ux * r} y1={y1 + uy * r} x2={x2 - ux * r * 1.1} y2={y2 - uy * r * 1.1} stroke="#34d399" strokeWidth={tw * 0.12} strokeDasharray={`${tw * 0.3} ${tw * 0.2}`} markerEnd="url(#arrow)" filter="url(#glow)" />;
            })()}
            {act?.cell && <Spot at={px(act.cell)} tw={tw} color="#fb923c" label={recDiffers ? `you: ${short(act)}` : `${short(act)} ✓ best`}
              below={!!(rec?.cell && recDiffers && px(rec.cell)[1] < px(act.cell)[1])} />}
            {rec?.cell && recDiffers && <Spot at={px(rec.cell)} tw={tw} color="#34d399" label={`better: ${short(rec)}`} card={rec.card}
              below={!!(act?.cell && px(act.cell)[1] < px(rec.cell)[1])} />}
            {recDiffers && rec?.type === "wait" && <Banner w={L.width} y={oy - 17.6 * th} text="Better: wait and hold your elixir" />}
            {recDiffers && rec?.type === "card" && !rec.cell && <Banner w={L.width} y={oy - 17.6 * th} text={`Better: ${short(rec)}`} />}
          </svg>}
        </div>
        {!playing && <div className="vplay">▶ click to play</div>}
      </div>
      {failed && <div className="banner err small" style={{ marginTop: 8 }}>{failed}</div>}
      <div className="controls">
        <button className="small" onClick={() => jump(-JUMP)} title="Back 5 seconds">−5s</button>
        <button className="primary small" onClick={toggle} style={{ width: 40 }}>{playing ? "❚❚" : "▶"}</button>
        <button className="small" onClick={() => jump(JUMP)} title="Forward 5 seconds">+5s</button>
        <input type="range" min={0} max={dur || 1} step={0.05} value={t} onChange={e => go(+e.target.value)} />
        <span className="mono small dim" style={{ minWidth: 34 }}>{mmss(t)}</span>
      </div>
    </div>
  );
}

const short = (a: Alt) => a.type === "wait" ? "wait" : cardName(a.card).replace(/ \((evo|hero)\)$/, "");

function Spot({ at: [x, y], tw, color, label, card, below = false }: { at: number[]; tw: number; color: string; label: string; card?: string | null; below?: boolean }) {
  const r = tw * 1.2, fs = tw * 0.62, lw = Math.max(label.length * fs * 0.56 + fs * 1.2, tw * 2);
  const above = !below && y > tw * 6; // label on the side away from the other spot, and inside the frame
  const ly = above ? y - r - fs * 1.9 : y + r + fs * 0.4;
  return (
    <g filter="url(#glow)">
      <circle cx={x} cy={y} r={r} fill={color} fillOpacity={0.22} stroke={color} strokeWidth={tw * 0.1} />
      <circle cx={x} cy={y} r={r * 1.45} fill="none" stroke={color} strokeWidth={tw * 0.05} strokeDasharray={`${tw * 0.25} ${tw * 0.18}`}>
        <animate attributeName="r" values={`${r * 1.3};${r * 1.6};${r * 1.3}`} dur="1.6s" repeatCount="indefinite" />
      </circle>
      {card && <image href={cardImg(card)} x={x - tw * 0.62} y={y - tw * 0.75} width={tw * 1.24} height={tw * 1.5} opacity={0.95} />}
      <rect x={x - lw / 2} y={ly} width={lw} height={fs * 1.5} rx={fs * 0.75} fill={color} />
      <text x={x} y={ly + fs * 1.08} fontSize={fs} fontWeight={800} fill="#0b0e15" textAnchor="middle" fontFamily="Inter, system-ui, sans-serif">{label}</text>
    </g>
  );
}

function Banner({ w, y, text }: { w: number; y: number; text: string }) {
  const fs = w * 0.032, bw = text.length * fs * 0.55 + fs * 2;
  return <g filter="url(#glow)"><rect x={(w - bw) / 2} y={y} width={bw} height={fs * 1.8} rx={fs * 0.9} fill="#34d399" />
    <text x={w / 2} y={y + fs * 1.25} fontSize={fs} fontWeight={800} fill="#0b0e15" textAnchor="middle" fontFamily="Inter, system-ui, sans-serif">{text}</text></g>;
}
