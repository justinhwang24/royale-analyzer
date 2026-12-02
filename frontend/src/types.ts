export interface Health {
  ok: boolean; default_tag: string; api_token_configured: boolean; checkpoint: string; checkpoint_exists: boolean;
  device_pref: string; royalesim: string | null; card_data_16635_runtime_built: boolean; remote_worker: boolean;
  capabilities: Record<string, boolean | string>;
}
export interface DeckCard { id?: number; name: string; level?: number; maxLevel?: number; elixir?: number; icon?: string | null; evo_icon?: string | null }
export interface Player {
  tag: string; name: string; trophies: number; bestTrophies: number; wins: number; losses: number; arena: string | null; clan: string | null;
  currentDeck: DeckCard[];
}
export interface Battle {
  id: number; battle_time: string; opp_tag: string; type: string | null; game_mode: string | null; arena: string | null; result: "win" | "loss" | "draw";
  crowns: number; opp_crowns: number; trophy_change: number | null; opp_name: string | null; deck: DeckCard[]; opp_deck: DeckCard[]; replay_id: number | null;
}
export interface Rate { battles: number; wins: number; win_rate: number | null }
export interface Stats {
  battles: number; wins: number; losses: number; win_rate: number | null; trophy_change_total: number;
  by_deck: (Rate & { deck: DeckCard[] })[]; by_mode: Record<string, Rate>; vs_opponent_card: (Rate & { card: string })[]; note: string;
}
export interface ReplaySummary {
  result: string | null; crowns: (number | null)[]; decks: string[][]; events: number; duration_s: number | null; players: (string | null)[];
}
export interface ReplayRow {
  id: number; replay_tag: string; source: string; summary: ReplaySummary; imported_at: string;
  analyses: { side: number; engine: string; version: number; settings: string; created_at: string }[];
}
export interface Job {
  id: string; status: "queued" | "running" | "done" | "error"; progress: number; message: string; error: string | null;
  result_key: { replay_id: number; side: number } | string | null;
}
export interface VideoRow { name: string; bytes: number; replay_id: number | null }
export interface Lesson {
  t: number; clock: string; video_t: number | null; video_clock: string | null; d: number; severity: string; category: string;
  what_happened: string; do_instead: string; gap_hp: number; actual: string; better: string; confidence: "measured" | "unconfirmed";
  board: { your_elixir: number; opp_elixir: number; threats: string | null; your_push: string | null; double_elixir: boolean };
}
export interface Habit { habit: string; advice: string; times: number | null; hp_cost: number | null; examples: string[]; moments?: number[]; source: string; detail?: string }
export interface Coach {
  headline: string; lessons: Lesson[]; habits: Habit[]; good_moments: { clock: string; video_clock: string | null; d: number; move: string }[];
  strengths: string[]; caveats: string[]; drill: string | null; flip_x?: boolean;
}
export interface Ent { id: number; t: number; k: number; n: string; c: string | null; x: number; y: number; hp: number; mhp: number; f: number }
export interface Frame {
  tick: number; ents: Ent[]; spells: { t: number; c: string; x: number; y: number }[]; ot: boolean;
  p: { elixir: number; towers: number[]; crowns: number; hand: string[]; next: string | null }[];
}
export interface Measured {
  n: number; mean: number; sd: number; sem: number; own_lost: number; enemy_lost: number; invalid: number; scores: number[];
  diff_vs_actual?: number; diff_sem?: number; frac_better?: number;
}
export interface Alt {
  id: string; label: string; type: string; card: string | null; cell: number[] | null; slot: number; is_actual: boolean; policy_prob: number; measured: Measured;
}
export interface Moment {
  d: number; land: number; t: number; kind: string; actual: Alt; recommended: Alt; ranked: Alt[]; verdict: string; gap_hp: number;
  engine_surprise: number; p_wait: number; n_rollouts: number; horizon_s: number;
  /** false once the simulation no longer matches the recording (video reviews) */
  synced?: boolean;
}
export interface Fidelity {
  grade: "exact" | "partial" | "diverged"; plays_planned: number[]; plays_reproduced: number[]; sequence_matches: boolean; plays_missing: number;
  dropped: { tick: number; team: number; kind: string; card: string | null }[]; first_dropped_tick: number | null; crowns_match_real: boolean;
  notes: string[]; deal_is_inferred: boolean; stats: Record<string, number>;
  /** video reviews: simulated vs real (read from the recording) tower HP */
  video_sync?: { checked: number; samples: number; diverged_at_s: number | null; matched_until_s: number | null;
    first_difference?: { tower: string; real_hp: number; sim_hp: number } } | null;
}
export interface Decision { d: number; land: number; kind: string; trusted: boolean; actual: { type: string; card?: string | null } | null; top: { card?: string | null }[] }
export interface Play { tick: number; team: number; type: string; card: string; form: number; x: number | null; y: number | null }
export interface Analysis {
  version: number; tag: string; side: number; mirrored: boolean; elapsed_s: number;
  engine: { checkpoint: string; params_millions: number; tau: number; device: string; command_delay_ticks: number; rollouts: { k: number; horizon_ticks: number; protocol: string } };
  fidelity: Fidelity; result: { sim_crowns: number[]; real_crowns: number[]; sim_tower_hp: number[]; real_tower_hp: number[]; end_tick: number };
  decks: string[][]; frames: Frame[]; plays: Play[];
  series: { tick: number; own_hp: number; opp_hp: number; balance: number; own_elixir: number; opp_elixir: number }[];
  critic: { tick: number; critic_raw: number }[]; moments: Moment[]; decisions?: Decision[];
  summary: {
    measured: { moments_evaluated: number; mistakes: number; blunders: number; total_gap_hp: number; final_tower_hp: number[]; plays: number[] };
    policy: { decisions_with_play: number; same_card_as_engine_top1: number };
    heuristic: { seconds_at_full_elixir: number };
  };
}
export interface VideoLayout { width: number; height: number; panel_x0: number; panel_width: number; tile_px: number[]; arena_origin_px: number[] }
export interface VideoMeta { file: string; anchors: [number, number][]; layout: VideoLayout }
export interface ReplayDetail { id: number; replay_tag: string; source: string; summary: ReplaySummary; battle: any; events: number; video?: VideoMeta | null }
