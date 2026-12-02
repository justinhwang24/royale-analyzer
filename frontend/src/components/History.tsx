import { useCallback, useEffect, useState } from "react";
import { api } from "../api";
import type { Battle, Player, Stats } from "../types";
import { Badge, Deck, ErrorBox, pct } from "./Bits";

export function History({ tag, onTag, tokenMissing }: { tag: string; onTag: (t: string) => void; tokenMissing: boolean }) {
  const [q, setQ] = useState(tag);
  useEffect(() => setQ(tag), [tag]);
  const [player, setPlayer] = useState<Player | null>(null);
  const [battles, setBattles] = useState<Battle[]>([]);
  const [stats, setStats] = useState<Stats | null>(null);
  const [err, setErr] = useState<unknown>(null);
  const [msg, setMsg] = useState("");
  const [busy, setBusy] = useState(false);

  const loadStored = useCallback(async () => {
    try { const [b, s] = await Promise.all([api.battles(tag), api.stats(tag)]); setBattles(b); setStats(s); } catch (e) { setErr(e); }
  }, [tag]);

  useEffect(() => {
    setErr(null); setPlayer(null); setMsg("");
    if (!tag) return;
    void loadStored();
    api.player(tag).then(setPlayer).catch(e => setErr(e));
  }, [tag, loadStored]);

  const refresh = async () => {
    setBusy(true); setErr(null);
    try { const r = await api.refresh(tag); setMsg(`fetched ${r.fetched}, ${r.new} new, ${r.duplicates} already stored`); await loadStored(); }
    catch (e) { setErr(e); } finally { setBusy(false); }
  };

  return (
    <>
      <div className="report-head" style={{ gridTemplateColumns: "1fr auto" }}>
        <div><h1>Battle log</h1><div className="meta">Your recent ladder battles and win rates from the official Clash Royale API.</div></div>
        <form className="row" style={{ gap: 8, alignItems: "center" }} onSubmit={e => { e.preventDefault(); if (q.trim()) onTag(q.trim()); }}>
          <input value={q} onChange={e => setQ(e.target.value)} placeholder="#PLAYERTAG" size={14} /> <button className="primary" type="submit">Look up</button>
        </form>
      </div>
      {tokenMissing && <div className="banner warn"><code>CR_API_TOKEN</code> isn't set in <code>.env</code>, so profiles and new battles can't be fetched. Already stored battles still show. Video and sample reviews don't need it.</div>}
      <ErrorBox e={err} />
      <div className="panel row">
        <div className="grow">
          <h3>{player ? `${player.name} ${player.tag}` : tag}</h3>
          {player ? <div>Trophies {player.trophies} (best {player.bestTrophies}) · {player.wins}W / {player.losses}L · {player.arena ?? "?"}{player.clan ? ` · ${player.clan}` : ""}</div> : <div className="dim">profile unavailable (see message above)</div>}
          {player && <div style={{ marginTop: 6 }}><Deck cards={player.currentDeck} /></div>}
        </div>
        <div><button onClick={refresh} disabled={busy}>{busy ? "Refreshing…" : "Refresh battle log"}</button><div className="dim">{msg}</div>
          <div className="dim" style={{ maxWidth: 260, fontSize: 12 }}>Battle history comes from the official API (about the latest 25 battles per fetch; stored and deduplicated locally). It has no card placements, so a battle cannot be replayed from it.</div></div>
      </div>
      {stats && stats.battles > 0 && <StatsPanel stats={stats} />}
      <div className="panel">
        <h3>Recent battles ({battles.length})</h3>
        <table><thead><tr><th>time</th><th>mode</th><th>result</th><th>score</th><th>trophies</th><th>opponent</th><th>your deck</th><th>opponent deck</th></tr></thead>
          <tbody>{battles.map(b => (
            <tr key={b.id}><td className="dim">{fmtTime(b.battle_time)}</td><td>{b.game_mode ?? b.type}</td><td className={b.result}>{b.result}</td><td>{b.crowns}–{b.opp_crowns}</td>
              <td className={(b.trophy_change ?? 0) >= 0 ? "win" : "loss"}>{b.trophy_change == null ? "–" : (b.trophy_change > 0 ? "+" : "") + b.trophy_change}</td>
              <td>{b.opp_name}<div className="dim" style={{ fontSize: 11 }}>{b.opp_tag}</div></td><td><Deck cards={b.deck} /></td><td><Deck cards={b.opp_deck} /></td></tr>))}
            {battles.length === 0 && <tr><td colSpan={8} className="dim">No stored battles. Press “Refresh battle log” (needs CR_API_TOKEN).</td></tr>}</tbody></table>
      </div>
    </>
  );
}

const fmtTime = (t: string) => t.length >= 15 ? `${t.slice(0, 4)}-${t.slice(4, 6)}-${t.slice(6, 8)} ${t.slice(9, 11)}:${t.slice(11, 13)}` : t;

function StatsPanel({ stats }: { stats: Stats }) {
  return (
    <div className="panel">
      <h3>Aggregate performance <Badge kind="measured" /></h3>
      <div>{stats.wins}W {stats.losses}L of {stats.battles} · win rate <b>{pct(stats.win_rate)}</b> · net trophies {stats.trophy_change_total}</div>
      <div className="dim" style={{ fontSize: 12 }}>{stats.note}</div>
      <div className="row" style={{ marginTop: 8 }}>
        <div className="grow"><b>By deck</b><table><tbody>{stats.by_deck.slice(0, 6).map((d, i) => <tr key={i}><td><Deck cards={d.deck} /></td><td>{d.wins}/{d.battles}</td><td>{pct(d.win_rate)}</td></tr>)}</tbody></table></div>
        <div className="grow"><b>Toughest opponent cards (≥2 games)</b><table><tbody>{stats.vs_opponent_card.slice(0, 10).map(c => <tr key={c.card}><td>{c.card}</td><td>{c.wins}/{c.battles}</td><td>{pct(c.win_rate)}</td></tr>)}</tbody></table></div>
        <div className="grow"><b>By mode</b><table><tbody>{Object.entries(stats.by_mode).map(([k, v]) => <tr key={k}><td>{k}</td><td>{v.wins}/{v.battles}</td><td>{pct(v.win_rate)}</td></tr>)}</tbody></table></div>
      </div>
    </div>
  );
}
