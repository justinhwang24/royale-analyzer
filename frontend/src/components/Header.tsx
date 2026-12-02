import { DEMO } from "../api";
import type { Health } from "../types";

const TABS: [string, string][] = DEMO ? [["review", "Home"]] : [["review", "Review"], ["replays", "Replays"], ["history", "Battle log"]];

export function Header({ health, page, onPage, hasReport }: { health: Health | null; page: string; onPage: (p: string) => void; hasReport: boolean }) {
  const ready = health?.checkpoint_exists;
  const tip = health ? `engine ${health.checkpoint} · ${health.device_pref} · RoyaleSim ${health.royalesim ?? "?"}${health.remote_worker ? " · remote worker" : ""}` : "backend unreachable";
  return (
    <>
      <header className="top">
        <div className="brand" onClick={() => onPage("review")} style={{ cursor: "pointer" }}>
          <div className="logo">♛</div>
          <div>RoyaleFish<small>gameplay coach</small></div>
        </div>
        <nav className="tabs">
          {TABS.map(([k, label]) => <button key={k} className={page === k ? "active" : ""} onClick={() => onPage(k)}>{label}</button>)}
          {hasReport && <button className={page === "viewer" ? "active" : ""} onClick={() => onPage("viewer")}>Report</button>}
        </nav>
        <div className="status">
          {DEMO ? <span className="chip warn" title="Pre-computed report; the engine runs locally"><span className="dot" />static demo</span>
            : <span className={`chip ${!health ? "err" : ready ? "" : "err"}`} title={tip}>
              <span className="dot" />{!health ? "offline" : ready ? "engine ready" : "engine missing"}
            </span>}
        </div>
      </header>
      {health && !health.checkpoint_exists && (
        <div style={{ maxWidth: 1440, margin: "16px auto 0", padding: "0 28px" }}>
          <div className="banner err">Engine checkpoint <code>{health.checkpoint}</code> was not found, so games can't be analysed.</div>
        </div>
      )}
    </>
  );
}
