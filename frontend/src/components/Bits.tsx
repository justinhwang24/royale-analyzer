import { useState } from "react";
import { cardImg } from "../api";
import type { DeckCard } from "../types";

export const Badge = ({ kind }: { kind: "measured" | "policy" | "heuristic" }) => {
  const tip = { measured: "Measured in the simulator (rollouts / reconstructed state)", policy: "Raw checkpoint output, uncalibrated, not a win probability", heuristic: "Rule of thumb computed by this app" }[kind];
  return <span className={`badge ${kind}`} title={tip}>{kind.toUpperCase()}</span>;
};

export function CardImg({ name, src }: { name: string; src?: string | null }) {
  const [stage, setStage] = useState(src ? 0 : 1);
  if (stage === 2) return <span className="cardtxt" title={name}>{name}</span>;
  const url = stage === 0 && src ? src : cardImg(name);
  return <img className="cardimg" src={url} alt={name} title={name} onError={() => setStage(stage + 1)} />;
}

export const Deck = ({ cards }: { cards: DeckCard[] }) => (
  <div className="deck">{cards.map((c, i) => <CardImg key={i} name={c.name} src={c.icon} />)}</div>
);

export const ErrorBox = ({ e }: { e: unknown }) => {
  if (!e) return null;
  const x = e as { code?: string; message?: string };
  return <div className="banner err"><b>{x.code ?? "error"}</b>: {x.message ?? String(e)}</div>;
};

export const pct = (x: number | null | undefined) => (x == null ? "–" : (x * 100).toFixed(0) + "%");
export const mmss = (sec: number) => `${Math.floor(sec / 60)}:${String(Math.floor(sec % 60)).padStart(2, "0")}`;
