```json
{
  "files_touched": [
    ".claude/checkpoints/ipad-apple-redesign-20261101/agent-a.md",
    "react-dashboard/docs/ipad-apple-redesign/00-design-system.md",
    "react-dashboard/docs/ipad-apple-redesign/01-shell-chrome.md",
    "react-dashboard/docs/ipad-apple-redesign/01-shell-mocks.md"
  ],
  "status": "done",
  "l3_objective": "Write an implementation-ready iPad 12.9 Safari design system and shell/chrome redesign (portrait and landscape, light and dark) scored against apple-design, docs only, with shell-only P0/P1/P2 for Agent D.",
  "unresolved": []
}
```

## Files created

- `react-dashboard/docs/ipad-apple-redesign/00-design-system.md` — type, color, five-step glass hierarchy, interruptible springs, spacing, iPad orientation breakpoints, light/dark token map onto `index.css` and `theme/`.
- `react-dashboard/docs/ipad-apple-redesign/01-shell-chrome.md` — inventory plus findings and redesign specs for every owned shell surface.
- `react-dashboard/docs/ipad-apple-redesign/01-shell-mocks.md` — narrative wireframes for portrait and landscape, light and dark.
- This checkpoint.

No UI code, no `py_*` edits, no Space redeploy.

## Key decisions

- Normative bar is the WWDC fluid-interface apple-design skill (not in this repo; fetched from the public skill). Emerald stays the single accent. System UI is the chrome face; Space Grotesk stays on the wordmark only.
- Gesture chrome uses framer springs (sheet damping 0.8 / response 0.3s; default UI critically damped). GSAP stays on non-gesture reveals. Nav drawer and filter drawer gain 1:1 drag, release velocity, and rubber-band. Page tabs drop `mode="wait"`.
- iPad 12.9 uses orientation breakpoints. Both full-screen orientations keep a labeled rail. The 64px `md` icon rail is not the 12.9 layout. Sidebar material is heavier than the header. Content scrolls under floating chrome.

## Blockers

None.

## Summary

Design-system and shell specs are written for iPad 12.9 Safari in both orientations and both themes. Every owned surface has a finding and a redesign. Gesture chrome moves to interruptible springs with drag and velocity handoff. Tokens name concrete CSS variables against `index.css`. Later implementation must pass `npm run lint` and `npm run build` in `react-dashboard/frontend`. No UI code in this change.
