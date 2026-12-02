// Simulator card names -> RoyaleAPI keys where the CamelCase name does not convert directly (engine internal names).
const SIM_ALIAS: Record<string, string> = {
  Archer: "archers", Assassin: "bandit", BarbLog: "barbarian-barrel", MovingCannon: "cannon-cart", BlowdartGoblin: "dart-goblin",
  AngryBarbarians: "elite-barbarians", AxeMan: "executioner", FireSpirits: "fire-spirit", DartBarrell: "flying-machine", FirespiritHut: "furnace",
  Snowball: "giant-snowball", SkeletonWarriors: "guards", Heal: "heal-spirit", IceGolemite: "ice-golem", IceSpirits: "ice-spirit",
  RageBarbarian: "lumberjack", EliteArcher: "magic-archer", WitchMother: "mother-witch", DarkWitch: "night-witch", Ghost: "royal-ghost",
  GiantBuffer: "rune-giant", SkeletonBalloon: "skeleton-barrel", ZapMachine: "sparky", MergeMaiden: "spirit-empress", Log: "the-log",
  DarkMagic: "void", Wallbreakers: "wall-breakers", Xbow: "x-bow", MiniSparkys: "zappies",
};

export const cardKey = (name: string) =>
  SIM_ALIAS[name.replace(/\s+/g, "")] ?? name.replace(/([a-z0-9])([A-Z])/g, "$1-$2").replace(/[_\s]+/g, "-").toLowerCase();

const SPECIAL: Record<string, string> = { pekka: "P.E.K.K.A", "mini-pekka": "Mini P.E.K.K.A", "x-bow": "X-Bow", "the-log": "The Log" };

/** Human-readable card name from a simulator name or a RoyaleAPI key (evolution / hero suffixes noted). */
export function cardName(name: string | null | undefined): string {
  if (!name) return "?";
  let k = name.includes("-") || name === name.toLowerCase() ? name : cardKey(name);
  let suffix = "";
  if (k.endsWith("-ev1")) { k = k.slice(0, -4); suffix = " (evo)"; }
  if (k.endsWith("-hero")) { k = k.slice(0, -5); suffix = " (hero)"; }
  return (SPECIAL[k] ?? k.split("-").map(w => w[0]?.toUpperCase() + w.slice(1)).join(" ")) + suffix;
}

/** Display name for an arena unit: drop the simulator's form suffixes (_EV1, _Mounted, Hero_Walking …) and map internal names. */
export const unitName = (n: string) => cardName(n.replace(/_.*$/, "").replace(/Hero$/, "")).replace(/ \((evo|hero)\)$/, "");
