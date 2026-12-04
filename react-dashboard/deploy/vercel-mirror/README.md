# Vercel mirror of the dashboard Space

A Vercel project that forwards every request to the private Hugging Face Space
`helwyr55/py-tidymodels-dashboard`, so the dashboard is also reachable on Vercel.
It runs the same deploy as the Space and shares its runs, uploads and results.
Nothing is built or copied here: `api/proxy.js` forwards each request, adding the
token the private Space needs.

## Settings

| Setting | Value |
|---|---|
| Root directory | `react-dashboard/deploy/vercel-mirror` |
| `HF_TOKEN` (environment variable, all environments) | A Hugging Face **read** token for the account that owns the Space. Add it in the Vercel project's settings and redeploy; never commit it. |
| `HF_SPACE_URL` (optional) | Defaults to `https://helwyr55-py-tidymodels-dashboard.hf.space` |
| Deployment Protection | Vercel Authentication on all deployments, so only signed-in team members can open the mirror. Without it, anyone with the URL could use the Space through your token. |

`ignoreCommand` skips a build unless this directory changed, so pushes elsewhere
in the repository do not redeploy it. A new Space deploy needs no Vercel deploy.

## Limits

- **Request and response bodies over 4.5 MB fail** with `413 FUNCTION_PAYLOAD_TOO_LARGE`. Upload a large CSV on the Space itself.
- **A single request is cut off after 300 s** (`maxDuration`). The dashboard polls for long runs and backtests, but a long Feature Selection `POST /run` can exceed it; run that on the Space.
- The Space's own cookies pass through. Vercel's `_vercel_jwt` sign-in cookie and the browser's `Authorization` header are not forwarded.

## Tests

`node --test` (Node 22+) runs `proxy.test.js` against a local stand-in for the Space.
