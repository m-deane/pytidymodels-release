"""Browser check for Dash theme presets (not collected by pytest).

Fits two real models on scikit-learn's diabetes data, serves the dashboard with
``theme_system="presets"``, switches each preset and reads computed CSS plus the
live Plotly layout. Screenshots go to ``.claude_plans/dash_theme_presets/``.

    python tests/test_visualize/test_dash/e2e_theme_presets.py <chromium-binary>
"""

import json
import sys
import threading
import time
import warnings
from pathlib import Path

import pandas as pd
from sklearn.datasets import load_diabetes

from py_parsnip import linear_reg, rand_forest
from py_visualize.dash import create_dashboard
from py_visualize.dash import theme_presets as tp

OUT = Path(__file__).resolve().parents[3] / ".claude_plans" / "dash_theme_presets"
PORT = 8061
TABS = {
    "tab-details": "Model Details",
    "tab-comparison": "Model Comparison",
    "tab-data-explorer": "Data Explorer",
}


def build_app():
    warnings.filterwarnings("ignore")
    frame = load_diabetes(as_frame=True).frame
    frame["date"] = pd.date_range("2020-01-01", periods=len(frame), freq="D")
    train, test = frame.iloc[:350], frame.iloc[350:]
    formula = "target ~ age + bmi + bp + s1 + s2 + s3 + s4 + s5 + s6"
    outs, coefs, stats = [], [], []
    for name, spec in [
        ("linear", linear_reg()),
        ("forest", rand_forest(trees=50).set_mode("regression")),
    ]:
        fit = spec.fit(train, formula).evaluate(test)
        o, c, s = fit.extract_outputs()
        assert len(o) == len(frame), (len(o), len(frame))
        o["date"] = frame["date"].to_numpy()
        for df in (o, c, s):
            df.drop(columns=["model_group_name"], errors="ignore", inplace=True)
            df["model"] = name
        outs.append(o), coefs.append(c), stats.append(s)
    return create_dashboard(
        pd.concat(outs, ignore_index=True),
        pd.concat(coefs, ignore_index=True),
        pd.concat(stats, ignore_index=True),
        theme_system="presets",
    )


def main(chromium_binary):
    from playwright.sync_api import sync_playwright

    OUT.mkdir(parents=True, exist_ok=True)
    app = build_app()
    threading.Thread(
        target=lambda: app.run(port=PORT, debug=False, use_reloader=False), daemon=True
    ).start()
    time.sleep(3)

    report = {}
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=chromium_binary, args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": 1500, "height": 950})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(f"http://127.0.0.1:{PORT}", wait_until="networkidle")
        page.wait_for_selector("#preset-select")
        for tab_id, tab_label in TABS.items():
            page.get_by_role("tab", name=tab_label).click()
            page.wait_for_timeout(1500)
            for preset_id in tp.DASHBOARD_PRESETS:
                page.select_option("#preset-select", preset_id)
                page.wait_for_timeout(2500)
                tokens = tp.DASHBOARD_PRESETS[preset_id]["tokens"]
                state = page.evaluate("""() => {
                        const cs = (sel, prop) => { const e = document.querySelector(sel);
                            return e ? getComputedStyle(e)[prop] : null; };
                        const g = document.querySelector('.js-plotly-plot:not(.dash-hidden)');
                        return {
                          attr: document.documentElement.getAttribute('data-theme-preset'),
                          body_bg: cs('body', 'backgroundColor'),
                          header_bg: cs('.header-banner', 'backgroundColor'),
                          badge_display: cs('#preset-pending-badge', 'display'),
                          plot_paper: g && g.layout ? g.layout.paper_bgcolor : null,
                          plot_grid: g && g.layout && g.layout.xaxis ? g.layout.xaxis.gridcolor : null,
                        };
                    }""")
                page.screenshot(path=str(OUT / f"{tab_id}__{preset_id}.png"))
                report[f"{tab_id}/{preset_id}"] = {
                    "expected": {k: tokens[k] for k in ("background", "header_bg", "chart_grid")},
                    "actual": state,
                }
        browser.close()
    report["page_errors"] = errors
    (OUT / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
