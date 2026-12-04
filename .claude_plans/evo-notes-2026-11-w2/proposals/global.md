# Global items: decisions still open

Date: 2026-11-14. Repo state: HEAD `e28a3b6` on `evo/evo-notes-2026-11-w2/base`.

Paths are relative to the repo root. Line numbers refer to that commit, before the scheduled fixes change the files.

One short name is used throughout. `DataUploadSection.tsx` is `react-dashboard/frontend/src/features/workflow/DataUploadSection.tsx`.

This note covers the global items that need your call before anyone writes code:

| Id | Topic |
|---|---|
| G3 | A separate Hugging Face app for recipe steps, recipe templates and recipe grid templates |
| G2a | An as-of example dataset in the Example Datasets list |
| G4a | The preview sits about 2,200px down the Data tab at 1366x768 |
| G4b | The upload drop zone wraps its text in the 280px rail |
| G5a | The "Sample dataset unavailable" message runs two sentences together |

The fixes already scheduled are taken as done wherever a recommendation depends on them: the zoom setting (G1), the example list and the two unbundled datasets (G2), the preview width, compact table and Saved Datasets controls (G4), and the popup size, timer, duplicates and placement (G5). Each section says when it does.

## Measurements used below

I started the backend (`uvicorn main:app` from `react-dashboard/backend`) and the Vite dev server from this checkout and drove Chromium at 1366x768 with the sidebar open. Uploads and results went to a temporary folder outside the repo. The dataset was `refinery_margins.csv` (1,920 rows, 20 columns), loaded from the Example Datasets list. Distances are from the top of the page's scroll region.

Data tab with the dataset loaded:

| What | Value |
|---|---|
| Scroll region | 2,921px tall in a 768px window |
| Stage (one column beside the 280px rail) | 810px wide |
| Target select | 481px down |
| Column Role Assignment card | 938px tall |
| Validation banner, date range banner | 42px, 44px |
| Date window card | 229px |
| As-of date card | 205px |
| Filtered dataset card | 353px |
| Rows and columns summary line | 68px |
| Data Preview card | starts 2,185px down, 587px tall |

Upload card on a first visit:

| What | Value |
|---|---|
| Drop zone | 214px wide, 306px tall, 32px padding, 146px left for text |
| "Drop files here or click to upload", 16px | needs 248px on one line, wraps to 2 |
| "Supports CSV and Parquet files", 14px | needs 208px, wraps to 2 |
| "Maximum file size: 100 MB (CSV)", 12px | needs 188px, wraps to 2 |
| Upload Data card | 415px tall |
| Example Datasets heading, first example | 886px and 984px down |

Recipe endpoints, asked of the running backend:

| Request | Answer |
|---|---|
| `GET /api/recipes/steps` | 200 steps, 199 of them with a parameter schema |
| `GET /api/recipes/categories` | 12 categories |
| `GET /api/recipes/templates` | 3 templates |
| `GET /api/templates` | 2 workflow-set templates (`core_tabular`, `hybrid_ts`) |
| `POST /api/recipes/validate` with a one-step recipe and no dataset | 200, `valid: true` |

`notebooks/gdist/_state/gdist_vintage.parquet`, read with pandas: 8,766 rows and 25 columns. It holds 2 plants (`GOE_MED`, `GOE_NW`), 1,461 daily dates from 2020-01-01 to 2023-12-31, and 3 releases of every date, published 0, 30 and 60 days after it. It is 1.85 MB as Parquet and 3.7 MB as CSV. I uploaded it to the running backend and asked for the 2022-06-30 snapshot through `GET /api/data/preview/{file_id}` with `vintage_column=as_of_date`, `date_column=date` and `group_column=group`: 8,766 rows became 1,824, which is 912 dates for each plant.

I also loaded that table through the Data tab's own uploader 3 ways: the Parquet file as it is, one plant (`GOE_NW`) saved as CSV in the file's column order, and the same CSV with `date` moved to the first column. The one-plant CSV is 4,383 rows, 23 columns and 1.7 MB. The G2a section says which roles each one got.

---

## G3: a separate Hugging Face app for recipe steps, templates and recipe grids

**What exists today**

Recipes, templates and recipe grids are built inside the dashboard's builder. Nothing in the repo is a separate recipe app.

- **Recipe builder.** `RecipeStudio` (`react-dashboard/frontend/src/features/workflow/recipe/RecipeStudio.tsx`) is mounted in one place, `react-dashboard/frontend/src/features/workflow/UnifiedWorkflowBuilder.tsx` line 490. It does not wait for data. With no dataset loaded, the text of `/workflow/build` includes the Studio's toolbar (Add step, Save as template, Load recipe template, Recipe grid) and the formula reads `outcome ~ .` (seen in the browser). I did not click through it.
- **Recipe grid.** `RecipeGridBuilder` (`react-dashboard/frontend/src/components/workflow/RecipeGridBuilder.tsx`) is imported in one place, `react-dashboard/frontend/src/components/workflow/WorkflowWizard.tsx` line 16. A grid is a list of stages, each stage holds alternative steps or a skip, and any parameter can carry several values (`recipeGridTypes.ts` in the same folder). `expandRecipeGrid` in `recipeGridExpand.ts` (line 328) turns a grid into recipes in the browser.
- **Templates.** There are 4 kinds, and every user-saved one lives in the browser's localStorage under the key `py-tidymodels-templates` (`react-dashboard/frontend/src/features/workflow/templateStore.ts`, line 130):
  - recipe templates, saved and loaded by `RecipeTemplateManager.tsx`. The menu also lists 6 curated presets from `curatedRecipePresets.ts` and the server's 3 from `GET /api/recipes/templates`;
  - step-group templates (`saveStepGroupTemplate`, `templateStore.ts` line 319);
  - whole-grid templates, saved and loaded by `RecipeGridTemplateManager.tsx`, with no curated ones;
  - single-stage templates, in `GridStageTemplateManager.tsx`, with 13 curated stages from `curatedRecipeGridStageTemplates.ts`.
  The store has no file export or import. Only `templateStore.ts` and `builder/TemplateSelector.tsx` read or write that key.
- **Step catalogue.** It exists 3 times. `py_core/catalog.json` lists 183 steps with name, module, category and description and no parameters. The backend's `STEP_DEFINITIONS` in `react-dashboard/backend/api/routes/recipes.py` serves 200 entries, the library steps plus dashboard aliases. The frontend's `react-dashboard/frontend/src/data/recipeSteps.ts` (3,904 lines) holds the parameter editors' definitions. `react-dashboard/tests/test_catalog_parity.py` and `test_recipe_step_parity.py` refer to the frontend file. I did not read them.
- **Backend routes** in `recipes.py`: `GET /steps`, `GET /steps/{step_type}`, `POST /validate`, `GET /templates`, `GET /categories`, `POST /bake`, `POST /recommend` and `GET /feature-selection-catalogue`. Validation needs no dataset. The bake preview needs an uploaded `file_id`, and it can apply 52 of the 200 step types (`_bake_supported_step_types`, line 2993). The rest come back in `unsupported_steps`.
- **Code export.** `generateRecipe` in `react-dashboard/frontend/src/utils/codeGenerator.ts` (line 857) writes the Python for a recipe in the browser. A search of `py_mcp`, `py_recipes`, `py_workflows`, `py_workflowsets` and the backend for a Python-side recipe code generator found none.
- **Library.** `generate_recipe_combinations` (line 294) and `generate_recipe_grid` (line 524) in `py_workflowsets/recipe_generator.py` build recipe grids in Python.
- **A coupling that matters for hosting.** `recipes.py` (lines 14 to 18) imports 3 helpers from `react-dashboard/backend/services/workflow_executor.py`. That module imports `py_workflows`, `py_workflowsets`, `py_tune`, `py_rsample`, `py_parsnip` and `py_yardstick` at the top. A backend that mounts only the recipe routes still loads the whole modelling stack.
- **Hosting today.** 2 Spaces, each with its own deploy script and both declared `sdk: docker`:
  - `react-dashboard/deploy/deploy_to_hf.py` (Space `helwyr55/py-tidymodels-dashboard`) uploads `py_*/**`, the backend and the frontend with its prebuilt `dist/`. The header of `react-dashboard/deploy/Dockerfile` says the frontend has to be built locally because the Space's build container runs out of memory on it.
  - `streamlit_docs/deploy/deploy_to_hf.py` (Space `helwyr55/py-tidymodels-textbook`) ships a Streamlit app. Its image is `python:3.10-slim` with `streamlit` and `pyyaml`.
- **A page of its own inside the dashboard already has a precedent.** Feature Selection has its own route (`/feature-selection`, `react-dashboard/frontend/src/navigation/routes.ts` line 62), its own store and folder (`react-dashboard/frontend/src/features/featureSelection/`) and its own backend route file.
- **Moving work into the dashboard.** The dashboard's Config import (`parseConfig`, `react-dashboard/frontend/src/utils/configExport.ts` line 153) refuses a file without `recipes`, `models` and `workflowSetConfig`. A file that holds only recipes or templates has no way in today.

**Options**

- **A. A Recipes page inside the existing dashboard, with no new Space.** A page built like Feature Selection, with its own route and sidebar entry, that mounts `RecipeStudio`, `RecipeGridBuilder`, the 3 template managers and a code pane.
  - For: every component is reused. Templates are shared with the builder at once, because the page and the builder are on the same origin and read the same localStorage key. One deploy. Preview on data keeps working.
  - Against: it is a page of the dashboard and loads the dashboard's bundle, so it is not the separate app you asked for. 6 files under `recipe/` and 2 grid files read `useWorkflowStore`, so the page would edit the builder's own recipes unless it gets a store of its own. You'd have to say which you want.
- **B. A second Space that serves the same React components as a recipe-only app.** The page from option A becomes the whole app. `react-dashboard/frontend/src/main.tsx` already picks a shell from the path when it loads (lines 45 to 50), so a build switch can make the Recipes page the only shell. It needs a new deploy folder modelled on `react-dashboard/deploy/`. There are 2 ways to host it:
  - **B1, no backend.** The catalogue (`recipeSteps.ts`), grid expansion, code export and templates all run in the browser. The app would lose validation, the preview on data and step recommendations.

    The Studio's calls to `/recipes/templates`, `/recipes/feature-selection-catalogue`, `/recipes/recommend` and `/recipes/bake` would have to be hidden. Only the first has a fallback today (`RecipeStudio.tsx` lines 149 to 171), and I have not run the Studio without a backend. Hugging Face has a static Space type for this, which I did not check in this session.
  - **B2, with the dashboard backend.** Everything works, including the preview on an uploaded file. The image is as heavy as the dashboard's until the 3 helpers move out of `workflow_executor.py`.
  - For: a separate URL and a focused screen, with full parity with the Studio and no second implementation to keep in step.
  - Against: a second Space to deploy and watch. It is a different origin, so templates saved there do not appear in the dashboard and the other way round, unless templates can be exported to a file and imported. With B2, a second Dockerfile also has to follow new `py_*` packages. `react-dashboard/deploy/README.md` says `tests/test_architecture/test_deploy_manifest.py` guards that for the dashboard's Dockerfile, so the new one would need the same guard.
- **C. A Streamlit app in a new Space,** built like `streamlit_docs/`. Python only: list the catalogue from `py_core/catalog.json`, build a recipe with `py_recipes`, expand grids with `generate_recipe_grid`, preview by calling the library directly, print the Python code.
  - For: the smallest deploy and the simplest UI code. It can be read and forked by someone who knows Python and no React. It calls each `Recipe.step_*` method itself, so it would not inherit the 52-step limit of the dashboard's bake route. That part would need building and testing.
  - Against: it is a second implementation of everything the Studio does.
    - Parameter schemas exist only in the backend's `STEP_DEFINITIONS` and the frontend's `recipeSteps.ts`, so the app has to import the dashboard backend or read the step signatures itself.
    - The code export has to be written again in Python.
    - Templates would use a format of their own unless someone matches it by hand to the dashboard's `SavedRecipeTemplate` and `RecipeGridSpec` shapes.
    - It adds a fourth consumer of the step catalogue to keep in parity.

**Recommendation:** B, built in 2 steps. First build the page (that is option A, and it is useful inside the dashboard from day 1). Then publish the same page as its own Space, starting with B1 if you can live without the preview on data.

Whichever option you pick, add "Export templates" and "Import templates" as a JSON file to the template managers. A template saved in one browser is otherwise stuck there, and a separate Space makes that visible on the first day.

Pick C only if a Python-only app is a goal in itself.

For a first version I'd include the step catalogue with search, the recipe builder, the recipe grid builder, the 4 template kinds with file export and import, and the Python code pane. I'd leave the preview on data for later.

**Your decision:**

1. Do you want a separate Space, a Recipes page inside the dashboard, or the page first and the Space after?
2. React (reuse the Studio) or Streamlit (a new Python app)?
3. Which parts belong in the first version: catalogue, recipe builder, grid builder, templates, code export, preview on data?
4. If the preview on data is in, the app needs the backend and file upload (B2). Is that acceptable for a "simple" app?
5. Should templates travel between this app and the dashboard by file export and import?
6. The Space's name, and whether it is private. The deploy READMEs call both existing Spaces private, while `react-dashboard/deploy/Dockerfile` (lines 97 and 98) calls the dashboard "a deliberate public demo with no key". I could not check the real setting from here.

---

## G2a: an as-of example dataset

**What exists today**

- None of the 6 files in `react-dashboard/backend/sample_data/` has a vintage column (I read their header rows). The scheduled G2 work adds the 2 unbundled files from `_md/__data` (18.5 MB together), and neither of those is a vintage table.
- The sample loader reads `sample_data/<name>.csv` and nothing else (`load_sample_dataset`, `react-dashboard/backend/api/routes/data.py` from line 1000). A Parquet file would have to be converted, or the loader extended.
- The listing has hints for the outcome, date and group columns and none for a vintage column (`SampleDatasetDetail`, `data.py` line 884). The Data tab reads none of these hints at this commit: nothing under `react-dashboard/frontend/src` refers to `sample-datasets` or `default_outcome`. Roles come from automatic detection.
- The Data tab suggests a vintage column by its name: `as_of_date`, `realtime_start`, `vintage` or `vintage_date` (`react-dashboard/frontend/src/services/asOf.ts` lines 23 and 24, used by `AsOfCard.tsx`).
- **Automatic detection gets this table wrong** (seen in the browser, through the Data tab's uploader):
  - One plant as CSV, columns in the file's own order (`as_of_date` first): Target is `target` and the vintage column is `as_of_date`, but the Date select reads "No date column". `as_of_date` is taken as the date first. Then the as-of card moves it to the vintage role (`setColumnRole`, `react-dashboard/frontend/src/store/workflowStore.ts` line 794), and nothing puts `date` in its place. Without a date column the server refuses the snapshot (`apply_as_of`, `react-dashboard/backend/services/as_of.py` lines 59 and 60).
  - The same CSV with `date` as the first column: Date is `date` and Target is `target`, but no vintage column is suggested and `as_of_date` stays a predictor. I did not trace why.
  - The Parquet file as it is: no roles at all. Target is empty, there is no date column and every column is a predictor. The upload message says the column preview is available for CSV only.
- `notebooks/gdist/_state/gdist_vintage.parquet` is tracked in git. `ensure_vintage()` in `notebooks/gdist/gdistlib.py` (line 161) writes it from the generator's daily panel with `py_backtest.create_vintage_data` (3 releases, one month apart, seed 42). Its shape and the snapshot test are in the measurements above. Bundled as it stands, the file has 2 problems:
  1. **It carries the outcome twice.** `target` and `target_gasoil_spread_m2m3` are equal on the last release of each date and differ on the first 2. Their correlation is 0.963. `ensure_vintage()` drops the second column when it reads the file (comment at line 165). A `target ~ .` formula on the raw file would use a near-copy of the outcome as a predictor.
  2. **It holds 2 series.** `/api/backtest/run` refuses a table with more than one row for the same observation date and vintage (`_refuse_several_series`, `react-dashboard/backend/api/routes/backtest.py` line 111). The file has 4,383 such pairs. One plant alone has none.
- `_md/__data/generate_gdist_fvm_synthetic.py` has `generate_synthetic_data` (a daily panel with no as-of column), `generate_forward_settlement` (a forward curve and settlements) and a `main()` that writes `_md/__data/gdist_fvm_synthetic.csv`. That file matches `.gitignore` line 69. The G2 check `react-dashboard/tests/acceptance_evo_notes_2026_11_w2/test_global_repo_datasets.py` (lines 37 and 85) requires every CSV directly under `_md/__data` to be a bundled sample, so a generated CSV left in that folder fails the check on that machine.
- The Signals tab already runs the generator on request: `data_source="generated"` on `POST /api/signals/asof/run` (`react-dashboard/backend/api/routes/signals.py` lines 184 to 232). The deploy script's allow list (`react-dashboard/deploy/deploy_to_hf.py` lines 42 to 50) has no `_md/` entry and `react-dashboard/backend/_md` does not exist. By that reading the generator is missing on the Space and the route answers 503 there. I did not check the live Space.
- Constraints on a new sample: its name must differ from the 5 names `react-dashboard/tests/test_sample_alias_route.py` pins to 404 (`walmart_sales`, `energy_demand`, `retail_sales`, `rossmann_store`, `m5_sales`), and the G2 check requires `has_groups` to be true exactly when `default_group` is set (line 123).

**Options**

1. **Bundle one plant as a prepared CSV.** For example `react-dashboard/backend/sample_data/gdist_vintage.csv`: plant `GOE_NW`, with the duplicate outcome column and the constant `group` column dropped. That is 4,383 rows, 23 columns and 1.7 MB. Being one series, it is the shape a backtest accepts.

   The file alone is not enough, because automatic detection leaves either the date or the vintage column unset (see above). It needs 3 more things:
   - a vintage hint in the listing beside `default_date`, and the Data tab applying both when the sample loads;
   - a browser check that the as-of card reports a row count for a chosen date;
   - a small script that rebuilds the CSV from the Parquet file, and a test that the bundled file equals the rebuild.

   The weakness is a derived copy that can drift from the notebook's state file. The data is also synthetic, with only 3 releases per date.
2. **Bundle both plants.** About 3.6 MB as CSV without the duplicate column. It shows a grouped snapshot (one per plant) and needs the same hints as option 1 plus a group hint. But a backtest refuses it, so the example would lead straight into a 422 on the Backtest sub-tab.
3. **Generate it on request.** A "Generate as-of example" action that runs the generator and `create_vintage_data` on the server and registers the result like an upload. No data file is added, and the number of plants, the seed and the releases could be options. It needs a new route and the generator shipped to the Space (it is absent there today). The roles still have to be set for the user, as in option 1. It also stops being a plain entry in the list.
4. **Leave it out.** People who need as-of upload their own vintage table, and the Signals tab keeps its own generated mode.

**Recommendation:** Option 1, with the hints. It is the only one that works on the Space as deployed today and in both places an as-of user goes next (the snapshot picker and a backtest).

**Your decision:** Do you want an as-of example in the list? If so, one plant (works with a backtest) or both plants (shows a grouped snapshot, refused by a backtest)? A bundled file or one generated on request?

A related question, outside this item: the 3 detection results above also apply to a vintage table a user uploads. Do you want those looked at as a defect in their own right?

---

## G4a: the preview sits about 2,200px down the Data tab at 1366x768

**What exists today**

- At 1366x768 the stage is one 810px column. The whole column-roles column comes first and is 2,023px tall, so the Data Preview card starts 2,185px down, on the third screen. The first screen after a load shows the role chips and the Target, Date and Grouping selects, and no data.
- The order is deliberate. Comment H-P1-38 (`DataUploadSection.tsx` lines 224 and 2205) says the preview shows 5 rows "so the required Target select is never pushed below a 400px table". `react-dashboard/frontend/e2e/ipad-builder.spec.ts` (lines 182 to 190) pins the Target select above the preview in portrait.
- Once the Data container is 1,240px wide the stage splits in 2, with the preview on the left and the roles on the right (lines 1478, 1479 and 2153). The G4 check (`react-dashboard/frontend/e2e/acceptance-evo-notes-2026-11-w2/global/data-tab-layout.spec.ts`) records the preview table at 744px, 412px and 522px wide at 1366, 1536 and 1920 before the fix. It requires at least 700px at all 3 sizes and no narrower table in a wider window (lines 119 to 122), so the scheduled fix has to end that split at 1536 and 1920.
- Side by side stays possible only on very wide windows. At 1366 the sidebar, rail, gaps and padding take 556px (1,366 less the 810px stage), and the table is 66px narrower than its column (744px in 810px). Two columns that each hold a 700px table need a stage of about 1,560px, which is a window of about 2,100px with the sidebar open. So after the fix most windows get the one-column order, and the preview's place in that order matters at 1536 and 1920 too.
- The preview card has an "Expand data preview" button that opens a full-screen table (line 2169). The button is on the card, so it is 2,200px down as well.
- The "Advanced: All Column Roles" panel is open by default (`showColumnConfig`, line 230). With 20 columns it makes up about half of the 938px roles card.

**Options**

1. **Keep the order and add a way to reach the preview from the top.** A "Preview data" button in the Column Role Assignment header that opens the existing full-screen preview. It is the smallest change and no layout moves. The data is one click away but still not visible while you assign roles.
2. **Move the preview up within the column:** Column Role Assignment, then the preview (5 rows), then date window, as-of, filtered dataset and the rest. The Target select stays above the preview (481px against about 1,100px), so the H-P1-38 intent and the iPad check hold. The preview is still below the first screen.
3. **Option 2, and close "All Column Roles" by default.** The roles card then ends near 600px (read off the screenshot, where the Target, Date and Grouping box ends at about 575px), and the preview's header and first rows reach the first screen. People with many columns lose the at-a-glance list of every role and have to open it with the "All columns" button.
4. **Leave it.** The order stays as designed for touch, and the preview stays 3 screens down on a laptop.

**Recommendation:** Option 2, with the "Preview data" button from option 1 as well. Decide option 3 separately, because it changes what a returning user sees by default.

Any of these has to keep the two iPad checks: the Target select above the preview in portrait (`ipad-builder.spec.ts`), and each column-role control at least 200px wide at 1366x1024 (`react-dashboard/frontend/e2e/ipad-layout.spec.ts`, lines 53 to 60).

**Your decision:** Should the preview move up to sit under the Column Role Assignment card? Should "All Column Roles" start closed? And on windows wider than about 2,100px, do you want the preview and the roles side by side, or one column at every width?

---

## G4b: the upload drop zone wraps its text in the 280px rail

**What exists today**

- The rail is fixed at 280px (`DataUploadSection.tsx` line 1151). The drop zone inside it has 32px of padding (`p-8`, line 1172) and a 48px icon, which leaves 146px for text.
- All 3 lines wrap: the 16px line needs 248px, the 14px line 208px and the 12px line 188px (lines 1183 to 1192). The 16px line would wrap even with no padding at all, because the zone itself is 214px.
- The card is 415px tall, more than half of a 768px window. On a first visit the Example Datasets heading is 886px down and the first example 984px down, below the first screen.
- After a dataset is loaded the Dataset library collapses, but the Upload Data card keeps its full height (seen in the browser).
- On touch devices the first line reads "Tap to choose a CSV or Parquet file" (line 1184), which is longer still.

**Options**

1. **Shorten the text and tighten the box.** One 14px line such as "Drop a CSV or Parquet file", one 12px line "Up to 100 MB", 16px padding and a smaller icon. By proportion from the measured widths the 14px line needs about 166px, inside the 178px that 16px padding leaves. By the same arithmetic the zone drops from 306px to roughly half. Both figures have to be confirmed in the browser.
2. **Shrink the card once a file is loaded.** Keep the full drop zone while nothing is loaded. After that show one row, "Upload another file", and keep accepting a drop on the card. By my arithmetic it frees roughly 300px of the rail for the uploaded-files list and the library.

   It is more work. The first-visit tooltip is anchored to this card (`tooltipKey="upload-area"`, line 1159), and tests find the file input by `data-upload-input`, which has to stay in place.
3. **Widen the rail to 320px.** The 16px line still wraps (it needs 248px and would get 186px), and the 40px comes out of the stage, against the G4 preview-width target. I would not do this.

**Recommendation:** Option 1 now. Option 2 if you want the rail space back after loading.

**Your decision:** Is the shorter wording acceptable (it drops "click to upload" and relies on the Browse Files button)? Should the upload card shrink after a file is loaded?

---

## G5a: the "Sample dataset unavailable" message runs two sentences together

**What exists today**

- `handleSampleDataset` (`DataUploadSection.tsx` line 696) shows, on a refused load, the title "Sample dataset unavailable", the message `${detail} Upload a CSV instead.` (line 733) and an action button "Upload a CSV" (line 735).
- The server's detail texts for this route (`react-dashboard/backend/api/routes/data.py`) are "Invalid dataset name." (line 1011), "Sample dataset '<name>' not found" (line 1014) and "Error reading sample dataset: <error>" (line 1028). The last 2 have no full stop.
- Reproduced in the browser by choosing `walmart_sales.csv`: "Sample dataset 'walmart_sales' not found Upload a CSV instead."
- This is the only place in `react-dashboard/frontend/src` that joins a server detail to a sentence this way (searched). No test pins the wording.
- After the scheduled G2 fix every listed example loads, so the "not found" case needs a stale page or a missing file. The "Error reading" case stays reachable.

**Options**

1. **Drop the appended sentence.** The message is the server's detail (or the fallback text) and the button already says "Upload a CSV". It is the smallest change and removes a repeat.
2. **Keep the sentence and join it properly:** add a full stop when the detail does not end with one. The wording stays as it is.
3. **Stop showing the server's detail** and always use the client's own sentence, `"<name>" could not be loaded (HTTP <status>).` The wording is uniform, but the "Error reading sample dataset" reason, which is the useful part when a file is damaged, is lost.

**Recommendation:** Option 1.

**Your decision:** Option 1, 2 or 3?
