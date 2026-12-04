---
name: story_safety
description: Headline the held-out split, and compute relationships before exporting them.
---

# Story safety

Use this when a `py_story.ModelStory` is about to be shown to someone who will read the first number as the result.

1. Construct `py_story.ModelStory` on a fitted model.
2. Call `py_story.ModelStory.generate_executive_summary`. The default `split` is `"test"`. `"train"` headlines the in-sample fit. `"all"` does not pool the splits: the narrator quotes the first matching row, which is the train row on an evaluated fit.
3. Call `py_story.ModelStory.analyze_relationships` before `py_story.ModelStory.relationships_to_dataframe`. The second raises `RuntimeError` if the first has not run.

Failure modes:

- `split="train"` on a model that has a held-out set prints an in-sample R² that can sit near 1.
- Calling `relationships_to_dataframe` first raises `RuntimeError` with the message to call `analyze_relationships` first.
