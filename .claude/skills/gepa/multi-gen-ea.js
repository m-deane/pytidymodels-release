export const meta = {
  name: "multi-gen-ea",
  description: "Bounded multi-generation evolutionary search over candidate answers to one task. Reflective mutation from survivors; structured fitness scores. Not prompt-fragment crossover and not prompt-space GEPA.",
  phases: [
    { title: "Generate population" },
    { title: "Score fitness" },
    { title: "Select survivors" },
  ],
};

const { task, populationSize = 3, rounds = 3 } = args;
const k = populationSize > 5 ? 5 : populationSize < 1 ? 3 : populationSize;
const maxRounds = rounds > 3 ? 3 : rounds < 1 ? 3 : rounds;

if (!task) {
  throw new Error("multi-gen-ea: args.task is required");
}

let survivors = [];
let lastFront = [];

for (let round = 0; round < maxRounds; round++) {
  if (budget.total && budget.remaining() <= 0) {
    break;
  }

  phase("Generate population");
  const seed = survivors.length
    ? `Previous-round survivors (quote their weaknesses; do not copy them verbatim):\n${survivors
        .map(
          (s, i) =>
            `#${i + 1} score=${s.score}\nweakness: ${s.weakness}\nrationale: ${s.rationale}\n${s.candidate}`
        )
        .join("\n\n")}`
    : "No prior survivors. Solve independently.";

  const generated = (
    await parallel(
      Array.from({ length: k }, (_, i) => () =>
        agent(
          `Solve independently, candidate #${i}, round ${round + 1} of ${maxRounds}.\n` +
            `Task:\n${task}\n\n${seed}\n\n` +
            `Mutate away from the survivors' stated weaknesses. ` +
            `Do not splice fragments from two survivors into one answer.`
        )
      )
    )
  ).filter(Boolean);

  if (!generated.length) {
    break;
  }

  phase("Score fitness");
  const ranked = (
    await parallel(
      generated.map((candidate) => async () => ({
        candidate,
        ...(await agent(`Score 0-10 against the task. Return only the schema.\nTask:\n${task}\n\nCandidate:\n${candidate}`, {
          schema: {
            type: "object",
            properties: {
              score: { type: "number" },
              rationale: { type: "string" },
              weakness: { type: "string" },
            },
            required: ["score", "rationale", "weakness"],
          },
        })),
      }))
    )
  )
    .filter(Boolean);

  if (!ranked.length) {
    break;
  }

  phase("Select survivors");
  // Survivors compete with the new population, so an unchanged front means
  // no new candidate displaced them. Identity is the candidate text, so a
  // regenerated copy of an incumbent must not take a second elite slot.
  const seenText = new Set();
  const pool = [...survivors, ...ranked]
    .sort((a, b) => b.score - a.score)
    .filter((s) => {
      if (seenText.has(s.candidate)) return false;
      seenText.add(s.candidate);
      return true;
    });
  const keep = pool.length < 2 ? pool.length : 2;
  const next = pool.slice(0, keep);
  const nextIds = next.map((s) => s.candidate);
  const unchanged =
    lastFront.length === nextIds.length &&
    lastFront.every((id, i) => id === nextIds[i]);
  survivors = next;
  lastFront = nextIds;
  if (round > 0 && unchanged) {
    break;
  }
}

if (!survivors.length) {
  throw new Error("multi-gen-ea: no scored survivor");
}

return survivors[0].candidate;
