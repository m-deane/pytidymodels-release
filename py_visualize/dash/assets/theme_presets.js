/* ========================================
   Dashboard theme presets (dark / light / bp)
   Namespace: window.dash_clientside.theme_presets

   Separate from theme_switcher.js (legacy emerald_dark/light), which is left
   untouched. Nothing here runs unless a callback calls apply_preset, which
   only exists in create_dashboard(theme_system="presets"). All colours arrive
   in `payload` from py_visualize/dash/theme_presets.py; none live in this file.
   ======================================== */

(function () {
    let activeLayout = null;
    let observer = null;
    let timer = null;

    function relayoutGraphs() {
        if (!activeLayout || typeof Plotly === 'undefined') return;
        document.querySelectorAll('.js-plotly-plot').forEach(function (graph) {
            if (!graph || !graph.layout) return;
            const update = {
                'paper_bgcolor': activeLayout.paper_bgcolor,
                'plot_bgcolor': activeLayout.plot_bgcolor,
                'font.color': activeLayout.font.color,
                'xaxis.gridcolor': activeLayout.xaxis.gridcolor,
                'yaxis.gridcolor': activeLayout.yaxis.gridcolor,
                'xaxis.linecolor': activeLayout.xaxis.linecolor,
                'yaxis.linecolor': activeLayout.yaxis.linecolor,
                'xaxis.tickcolor': activeLayout.xaxis.tickcolor,
                'yaxis.tickcolor': activeLayout.yaxis.tickcolor,
                'xaxis.tickfont.color': activeLayout.xaxis.tickfont.color,
                'yaxis.tickfont.color': activeLayout.yaxis.tickfont.color,
                'legend.bgcolor': activeLayout.legend.bgcolor,
                'legend.bordercolor': activeLayout.legend.bordercolor,
                'legend.font.color': activeLayout.legend.font.color,
                'hoverlabel.bgcolor': activeLayout.hoverlabel.bgcolor,
                'hoverlabel.bordercolor': activeLayout.hoverlabel.bordercolor,
                'hoverlabel.font.color': activeLayout.hoverlabel.font.color
            };
            try {
                Plotly.relayout(graph, update);
            } catch (e) {
                console.debug('Preset relayout skipped:', e);
            }
        });
    }

    function scheduleRelayout() {
        if (timer) clearTimeout(timer);
        timer = setTimeout(relayoutGraphs, 150);
    }

    function startObserver() {
        if (observer || typeof MutationObserver === 'undefined') return;
        // Server callbacks re-render figures with the legacy two-mode colours;
        // re-apply the preset whenever graphs are added or replaced.
        observer = new MutationObserver(function (mutations) {
            for (const m of mutations) {
                if (m.addedNodes && m.addedNodes.length) {
                    scheduleRelayout();
                    return;
                }
            }
        });
        observer.observe(document.body, { childList: true, subtree: true });
    }

    window.dash_clientside = Object.assign({}, window.dash_clientside, {
        theme_presets: {
            /**
             * Apply a preset to <html>/<body> and every live Plotly graph.
             *
             * @param {string} preset_id - 'dark' | 'light' | 'bp'
             * @param {Object} payload - from get_client_preset_payload()
             * @returns {Array} [preset_id, legacy_theme, pending_badge_style]
             */
            apply_preset: function (preset_id, payload) {
                if (!payload) return window.dash_clientside.no_update;
                const id = payload[preset_id] ? preset_id : 'dark';
                const preset = payload[id];
                const root = document.documentElement;

                root.setAttribute('data-theme-preset', id);
                if (preset.mode === 'light') {
                    root.setAttribute('data-theme', 'light');
                    root.classList.remove('dark');
                    document.body.setAttribute('data-theme', 'light');
                } else {
                    root.removeAttribute('data-theme');
                    root.classList.add('dark');
                    document.body.removeAttribute('data-theme');
                }

                activeLayout = preset.layout;
                startObserver();
                scheduleRelayout();

                const badge_style = preset.pending_confirmation ? {} : { display: 'none' };
                return [id, preset.legacy_theme, badge_style];
            }
        }
    });
})();
