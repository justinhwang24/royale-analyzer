import { useEffect, useState } from "react";
import { api, DEMO } from "./api";
import { Header } from "./components/Header";
import { History } from "./components/History";
import { Replays } from "./components/Replays";
import { Review } from "./components/Review";
import { Viewer } from "./components/Viewer";
import type { Health } from "./types";

type Target = { id: number; side: number };
const parse = (h: string): Target | null => { const m = /^#viewer\/(\d+)\/([01])$/.exec(h); return m ? { id: Number(m[1]), side: Number(m[2]) } : null; };

export function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [tag, setTag] = useState("");
  const initial = parse(window.location.hash);
  const [page, setPage] = useState(initial ? "viewer" : "review");
  const [target, setTarget] = useState<Target | null>(initial);

  const go = (p: string) => { setPage(p); if (p !== "viewer") window.location.hash = p === "review" ? "" : p; else if (target) window.location.hash = `viewer/${target.id}/${target.side}`; window.scrollTo(0, 0); };
  const open = (id: number, side: number) => { setTarget({ id, side }); setPage("viewer"); window.location.hash = `viewer/${id}/${side}`; window.scrollTo(0, 0); };

  useEffect(() => {
    api.health().then(h => { setHealth(h); setTag(t => t || h.default_tag); }).catch(() => setTag(t => t || "#2VP922YLP"));
    const h = window.location.hash.slice(1);
    if (!DEMO && (h === "replays" || h === "history")) setPage(h);
  }, []);

  return (
    <>
      <Header health={health} page={page} onPage={go} hasReport={!!target} />
      <main>
        {page === "review" && <Review onOpen={open} />}
        {page === "history" && <History tag={tag} onTag={setTag} tokenMissing={health ? !health.api_token_configured : false} />}
        {page === "replays" && <Replays onOpen={open} />}
        {page === "viewer" && <Viewer target={target} onBack={() => go("review")} />}
      </main>
    </>
  );
}
