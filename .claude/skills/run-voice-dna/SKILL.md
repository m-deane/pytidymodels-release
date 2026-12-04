---
name: run-voice-dna
description: Write or rewrite any prose meant for human readers (articles, reports, slides, docs, READMEs, PR descriptions, summaries, emails, posts) in the owner's voice, then prove it with the voice-lint gate. Bans the vocabulary, reframes and rhythm that mark text as machine-written.
argument-hint: "[file-or-draft] (optional; omit to apply to the output you are about to write)"
allowed-tools: Read, Edit, Write, Bash(python3 .claude/scripts/voice-lint.py *)
cluster: build
priority: 60
when_to_use: Before handing over any prose a person will read. Always on for articles, reports, slide decks, docs, READMEs, PR bodies, release notes, emails and posts. Skip for code, commit subjects, logs, JSON/YAML, and chat replies that are pure tool status.
disable-model-invocation: false
user-invocable: true
---

# Voice DNA

The owner's voice guide lives next to this file in `voice-dna.md`. Read it in full before you write. It is the source of truth; this file only adds precedence, exemptions and the gate.

## Precedence

When two rules collide, the higher one wins:

1. **Evidence.** Sourced claims, statistics, named people and direct quotations stay exactly as the source has them. The Three-Tier evidence rules and any fair-use quotation budget outrank every voice rule. "Take a stance" stops where the evidence stops.
2. **Operator rules.** The repo's `CLAUDE.md` Constitution and `.claude/CLAUDE.md` Prohibited Patterns. Where `voice-dna.md` §1 asks for hedges ("kinda", "maybe") and the Prohibited Patterns ban hedging language, the ban wins: calibrated uncertainty with a reason stays ("probably, because X"; "I haven't verified this"); bare softeners ("might", "could potentially", "kinda") go.
3. **Format contracts.** A build contract (JSX article components, frontmatter keys, slide templates) wins over formatting preferences.
4. **Mode register.** Economist, Encyclopaedic and Review Essay modes keep their third-person register. The banned lists, the reframe ban and the rhythm rules still apply inside them.
5. **Voice DNA.** Everything else in `voice-dna.md`.

## Exemptions

Code (fenced and inline), commands, tool output, direct quotations, pull quotes, proper nouns, product names, titles of cited works, frontmatter and data keys.

Terms of art are exempt only when listed in `allowlist.txt` ("robust standard errors", "dynamic programming", "posterior predictive"). Add a phrase there when a banned word is the precise technical term. Never add a general escape.

"Harness" as a noun (an agent harness, a test harness) is a term of art and is legal. The verb is banned. "Optimisation" and "optimiser" as nouns are legal. The verb "optimize" is banned.

## Procedure

1. Draft in the voice. Short paragraphs, varied sentence length, contractions, digits for numbers, sentence-case headers, no em dashes.
2. Run the gate on the file:

```bash
python3 .claude/scripts/voice-lint.py path/to/draft.md
```

For a draft that only exists in the conversation, pipe it in with `--stdin`.

3. Fix every FATAL and HARD finding by rewriting the sentence. Don't swap in a synonym for a banned word; say the plain thing. For a reframe, rewrite the sentence so it states the claim on its own and reads as a complete sentence. If the negated half carries information (a scope limit, an evidence tier, a technical contrast), keep it as its own sentence or a colon: 'Bar lengths are editorial: they do not measure named people.' Re-read the sentence after every edit.
4. Read the SOFT findings and fix the ones that are real: Title Case headers, walls of sentences, metronome rhythm, reflexive triplets. SOFT is advisory; the litmus test in `voice-dna.md` §5 decides.
5. Re-run until HARD and FATAL are 0. Report the before and after counts when you hand the work over.

Never fix voice findings with a bulk regex or sed. Em dash to ' , ', 'and' to ', plus', and lowercasing a title each cleared the linter and broke published prose.

## What the gate can't see

It matches patterns. It can't tell whether a stance is earned, whether an example is real, or whether the piece sounds like the owner. A clean run means the mechanical tells are gone. Read the draft once more with the litmus question from `voice-dna.md` before you ship it.

## Scope

In: articles, book summaries, course chapters, reports, slide text, speaker notes, docs pages, READMEs, PR descriptions, release notes, emails, posts, summaries written for a person.

Out: source code and code comments, commit subjects, CLI output, machine-read files, and quoted source material.
