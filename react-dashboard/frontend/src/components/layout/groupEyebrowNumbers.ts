/**
 * G4 room eyebrows (cinematic concept 2026-06-10 §2): serial numbers for the
 * sidebar's group headings, in the `.engraved` serial-plate idiom. Only a
 * group with more than one item shows a heading, so only those are numbered,
 * in order (01, 02, ...): the numbers a user sees never skip.
 */
export function groupEyebrowNumbers(
  groups: ReadonlyArray<{ id: string; items: readonly unknown[] }>,
): Record<string, string> {
  const numbers: Record<string, string> = {};
  let shown = 0;
  for (const group of groups) {
    if (group.items.length > 1) {
      shown += 1;
      numbers[group.id] = String(shown).padStart(2, '0');
    }
  }
  return numbers;
}
