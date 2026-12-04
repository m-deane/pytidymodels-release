/* ========================================
   Theme Switcher Clientside Callback
   Emerald Light/Dark Theme Support
   ======================================== */

window.dash_clientside = Object.assign({}, window.dash_clientside, {
    clientside: {
        /**
         * Switch theme by updating body data-theme attribute
         * CSS handles the actual theme styling via body[data-theme="light"]
         *
         * @param {string} theme_name - Theme name ('emerald_dark' or 'light')
         * @returns {string} - Returns theme name for chaining
         */
        switch_theme: function(theme_name) {
            // Determine theme
            const current_theme = theme_name || 'emerald_dark';
            const is_light = current_theme === 'light';

            // Smooth transition effect
            document.body.style.transition = 'background-color 300ms ease-in-out, color 300ms ease-in-out';

            // Update body data-theme attribute (CSS handles the rest)
            if (is_light) {
                document.body.setAttribute('data-theme', 'light');
            } else {
                document.body.removeAttribute('data-theme');
            }

            // Store preference in localStorage
            localStorage.setItem('dashboard_theme', current_theme);

            // Update Plotly graph backgrounds if any exist
            setTimeout(() => {
                const graphs = document.querySelectorAll('.js-plotly-plot');
                graphs.forEach(graph => {
                    // Check if the graph has a Plotly instance
                    if (graph && graph.layout) {
                        // Theme-specific colors - softer backgrounds for light theme
                        const bg_color = is_light ? '#f8fafc' : '#1e293b';
                        const paper_color = is_light ? '#f1f5f9' : '#0f172a';
                        const grid_color = is_light ? '#cbd5e1' : '#334155';
                        const text_color = is_light ? '#1e293b' : '#e2e8f0';
                        const border_color = is_light ? 'rgba(203, 213, 225, 0.6)' : 'rgba(51, 65, 85, 0.5)';
                        const legend_bg = is_light ? 'rgba(241, 245, 249, 0.95)' : 'rgba(15, 23, 42, 0.95)';

                        const update = {
                            'paper_bgcolor': paper_color,
                            'plot_bgcolor': bg_color,
                            'font.color': text_color,
                            'xaxis.gridcolor': grid_color,
                            'yaxis.gridcolor': grid_color,
                            'xaxis.tickcolor': text_color,
                            'yaxis.tickcolor': text_color,
                            'xaxis.linecolor': grid_color,
                            'yaxis.linecolor': grid_color,
                            'xaxis.tickfont.color': text_color,
                            'yaxis.tickfont.color': text_color,
                            // Update legend styling
                            'legend.bgcolor': legend_bg,
                            'legend.bordercolor': border_color,
                            'legend.font.color': text_color,
                            // Update hoverlabel
                            'hoverlabel.bgcolor': legend_bg,
                            'hoverlabel.font.color': text_color,
                            'hoverlabel.bordercolor': is_light ? '#10b981' : '#10b981'
                        };

                        try {
                            Plotly.relayout(graph, update);
                        } catch (e) {
                            // Graph might not be ready yet
                            console.debug('Graph relayout skipped:', e);
                        }
                    }
                });
            }, 350);

            // Remove transition after completion
            setTimeout(() => {
                document.body.style.transition = '';
            }, 400);

            return current_theme;
        },

        /**
         * Initialize theme on page load
         * Checks localStorage for saved preference
         *
         * @returns {boolean} - Toggle state (true for dark, false for light)
         */
        initialize_theme: function() {
            const saved_theme = localStorage.getItem('dashboard_theme') || 'emerald_dark';

            // Set initial theme
            window.dash_clientside.clientside.switch_theme(saved_theme);

            // Return toggle state (true for dark mode)
            return saved_theme === 'emerald_dark';
        }
    }
});

/**
 * Auto-initialize theme on page load
 * This ensures the correct theme is applied immediately
 */
document.addEventListener('DOMContentLoaded', function() {
    const saved_theme = localStorage.getItem('dashboard_theme') || 'emerald_dark';

    // Apply theme immediately
    if (saved_theme === 'light') {
        document.body.setAttribute('data-theme', 'light');
    }

    // Also call the switch_theme function for Plotly updates
    if (window.dash_clientside && window.dash_clientside.clientside) {
        setTimeout(() => {
            window.dash_clientside.clientside.switch_theme(saved_theme);
        }, 500);
    }

    // Sync the toggle switch state
    setTimeout(() => {
        const toggle = document.getElementById('theme-toggle');
        if (toggle) {
            // The toggle's checked state should be true for dark mode
            toggle.checked = saved_theme === 'emerald_dark';
        }
    }, 100);
});
