import { PHASES, SPLITS, type Thread } from "../thread";

/** What a row of the table is, in one plain line: shown when it is pointed at or has the focus. */
const HELP: Array<[RegExp, string]> = [
  [/^circuit\.clock/, "Time of one clock of the arrays. The slowest block on the die sets it for all."],
  [/^tile\.dense/, "Clocks an array spends on one block of weights of a layer that every token passes. The slowest of the listed terms sets it."],
  [/^tile\.expert/, "The same for one expert, which only a few tokens pass. Loading its weights is then most of the work."],
  [/^layer\.experts/, "The feed-forward parts of which each token uses a few. Many weights, few tokens for each."],
  [/^layer\.attention/, "Each new token against the keys and values of the tokens before it."],
  [/^layer\.recurrent/, "A state of fixed size that stands in for past tokens, updated by every new one."],
  [/^layer\.streams/, "Mixing of the parallel residual streams that carry the model's state from layer to layer."],
  [/^layer\.dense/, "Products with weights that every token passes: projections and heads."],
  [/^layer\.optim/, "The update of the weights at the end of a training step."],
  [/^layer\.rest/, "Work on the vector lanes between the products: norms, additions, picking the next token."],
  [/^layer/, "Time of these operations in one step, over all layers."],
  [/^step/, "Time of one step of one chip."],
  [/^chip\.tokens_per_s/, "Tokens of all users together in a second, on one chip."],
  [/^chip\.mj_busy/, "Energy of one token on a chip that always has work. A faster chip spreads its standing power over more tokens."],
  [/^chip\.mj_same_traffic/, "Energy of one token when both chips get the same work. The faster one waits with its standing power on."],
  [/^chip\.watts/, "Average power of a chip that always has work. A faster chip takes more of it, so more is neither better nor worse."],
  [/^chip\.mm2/, "Area of the die in use."],
  [/^scale/, "Tokens a second of this many chips together, each group of users on all of them. The network between them does not get faster."],
];
export const helpOf = (id: string) => HELP.find(([is]) => is.test(id))?.[1] ?? null;

/** What a limit means, for the words that a newcomer does not know. */
export const LIMITS: Record<string, string> = {
  "sum ports": "Every column reads and writes a partial sum in the SRAM at the arrays for every token. Its ports are full.",
  "weight loader": "The next block of weights is not in yet.",
  "tokens through the array": "The arrays multiply all the time: only more or faster multipliers help.",
  arrays: "The arrays' own time: tokens passing, weights loading, filling and draining.",
  "vector lanes": "Norms, softmax, recurrent state and casts wait for a lane.",
  "bus across the die": "The wires from the memory controllers to the arrays are full.",
  network: "The chips wait for one another's data.",
  "the chips": "The chips' own work, not the network, takes the most time.",
};

export const workOf = (t: Thread, model: string) =>
  `${model}, ${PHASES[t.phase].toLowerCase()}, ${t.users} ${t.phase === "decode" ? (t.users === 1 ? "user" : "users") : t.users === 1 ? "sequence" : "sequences"}, ${t.context.toLocaleString("en-US")} tokens`;
export const splitOf = (t: Thread) => SPLITS[t.split];
