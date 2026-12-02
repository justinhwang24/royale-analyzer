import { useEffect, useRef, useState } from "react";
import { api } from "../api";
import type { ReplayRow } from "../types";
import { CardImg, ErrorBox } from "./Bits";

export function Replays({ onOpen }: { onOpen: (id: number, side: number) => void }) {
  const [rows, setRows] = useState<ReplayRow[]>([]);
  const [err, setErr] = useState<unknown>(null);
  const [note, setNote] = useState("");
  const [path, setPath] = useState("data/datasets/il1115/part-000000.parquet");
  const [limit, setLimit] = useState(10);
  const [jobs, setJobs] = useState<Record<string, { msg: string; p: number }>>({});
  const fileRef = useRef<HTMLInputElement>(null);

  const load = () => api.replays().then(setRows).catch(setErr);
  useEffect(() => { void load(); }, []);

  const doImport = async (files: FileList | null) => {
    if (!files) return; setErr(null);
    for (const f of Array.from(files)) {
      try { const r = await api.importText(await f.text(), f.name); setNote(`${f.name}: ${r.created ? "imported" : "already present"} (id ${r.id})`); }
      catch (e) { setErr(e); }
    }
    if (fileRef.current) fileRef.current.value = ""; void load();
  };
  const importPq = async () => {
    setErr(null);
    try { const r = await api.importParquet(path, limit); setNote(`parquet: ${r.imported} new of ${r.seen} read, ${r.skipped} skipped`); void load(); } catch (e) { setErr(e); }
  };
  const analyze = async (id: number, side: number) => {
    const key = `${id}:${side}`; setErr(null);
    try {
      const r = await api.analyze(id, side);
      if (r.cached || !r.job) { setNote("cached analysis available"); void load(); return; }
      for (;;) {
        const j = await api.job(r.job);
        setJobs(s => ({ ...s, [key]: { msg: j.message, p: j.progress } }));
        if (j.status === "error") { setErr({ code: "analysis_failed", message: j.error }); break; }
        if (j.status === "done") break;
        await new Promise(res => setTimeout(res, 1000));
      }
      void load();
    } catch (e) { setErr(e); }
    setJobs(s => { const n = { ...s }; delete n[key]; return n; });
  };

  return (
    <>
      <ErrorBox e={err} />
      <div className="panel">
        <h3>Import replays</h3>
        <div className="row">
          <div className="grow"><b>Replay JSON</b> (royaleapi-battle-replay.v1)<br /><input ref={fileRef} type="file" accept=".json,application/json" multiple onChange={e => void doImport(e.target.files)} /></div>
          <div className="grow"><b>Public dataset parquet</b> (must be under data/)<br /><input value={path} onChange={e => setPath(e.target.value)} size={40} /> <input type="number" value={limit} min={1} max={500} onChange={e => setLimit(+e.target.value)} style={{ width: 70 }} /> <button onClick={importPq}>Import</button></div>
        </div>
        <div className="dim">{note}</div>
        <div className="dim" style={{ fontSize: 12 }}>Public datasets are anonymised, so imported replays cannot be matched to your own API battle log.</div>
      </div>
      <div className="panel">
        <h3>Replays ({rows.length})</h3>
        <table><thead><tr><th>id</th><th>source</th><th>decks (team vs opponent)</th><th>result</th><th>events</th><th>analyze / open</th></tr></thead><tbody>
          {rows.map(r => (
            <tr key={r.id}><td>{r.id}</td><td className="dim">{r.source}</td>
              <td><div className="deck">{r.summary.decks[0].map((k, i) => <CardImg key={i} name={k} />)}</div><div className="deck" style={{ marginTop: 2 }}>{r.summary.decks[1].map((k, i) => <CardImg key={i} name={k} />)}</div></td>
              <td>{r.summary.result} {r.summary.crowns[0]}–{r.summary.crowns[1]}</td><td>{r.summary.events}</td>
              <td>{[0, 1].map(side => { const key = `${r.id}:${side}`; const j = jobs[key]; const done = r.analyses.some(a => a.side === side);
                return <div key={side} style={{ marginBottom: 4 }}>
                  {j ? <span>side {side}: {j.msg} <span className="bar" style={{ display: "inline-block", width: 90 }}><div style={{ width: `${j.p * 100}%` }} /></span></span>
                    : <><button onClick={() => void analyze(r.id, side)}>{done ? "Re-run" : "Analyze"} {side === 0 ? "team" : "opponent"}</button> {done && <button onClick={() => onOpen(r.id, side)}>Open</button>}</>}</div>; })}</td></tr>))}
          {rows.length === 0 && <tr><td colSpan={6} className="dim">No replays imported yet.</td></tr>}</tbody></table>
      </div>
    </>
  );
}
