/**
 * ChartDownloadButton Component
 * Small download icon button for per-chart export.
 * Uses Plotly's built-in toImage for client-side PNG/SVG export.
 */

import { useState, useRef, useEffect } from 'react';
import { Download, Image, FileCode, Loader2 } from 'lucide-react';

interface ChartDownloadButtonProps {
  /** The Plotly chart div ID to export from */
  plotlyDivId?: string;
  /** Filename prefix for the downloaded file */
  filename?: string;
  /** Size override */
  size?: 'sm' | 'md';
}

export function ChartDownloadButton({
  plotlyDivId,
  filename = 'chart',
  size = 'sm',
}: ChartDownloadButtonProps) {
  const [isOpen, setIsOpen] = useState(false);
  const [exporting, setExporting] = useState(false);
  const menuRef = useRef<HTMLDivElement>(null);

  // Close on outside click
  useEffect(() => {
    function handleClickOutside(event: MouseEvent) {
      if (menuRef.current && !menuRef.current.contains(event.target as Node)) {
        setIsOpen(false);
      }
    }
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, []);

  const handleDownload = async (format: 'png' | 'svg') => {
    setExporting(true);
    setIsOpen(false);

    try {
      // Try to find the Plotly div - either by ID or by finding the closest .js-plotly-plot
      let plotlyDiv: HTMLElement | null = null;

      if (plotlyDivId) {
        plotlyDiv = document.getElementById(plotlyDivId);
      }

      // Fallback: look for closest Plotly chart in parent hierarchy
      if (!plotlyDiv && menuRef.current) {
        const container = menuRef.current.closest('.chart-container, [data-chart]');
        if (container) {
          plotlyDiv = container.querySelector('.js-plotly-plot') as HTMLElement;
        }
      }

      if (!plotlyDiv) {
        // Last resort: find any Plotly plot on the page
        plotlyDiv = document.querySelector('.js-plotly-plot') as HTMLElement;
      }

      type PlotlyDownload = {
        downloadImage: (
          div: HTMLElement,
          opts: { format: string; filename: string; width: number; height: number },
        ) => Promise<void>;
      };
      if (!plotlyDiv || !(window as unknown as { Plotly?: PlotlyDownload }).Plotly) {
        throw new Error('Plotly chart not found');
      }

      const Plotly = (window as unknown as { Plotly: PlotlyDownload }).Plotly;

      await Plotly.downloadImage(plotlyDiv, {
        format,
        filename,
        width: 1200,
        height: 600,
      });
    } catch {
      // If client-side export fails, show a helpful message
      console.warn('Client-side chart export failed. Plotly chart may not be accessible.');
    } finally {
      setExporting(false);
    }
  };

  const iconSize = size === 'sm' ? 'w-3.5 h-3.5' : 'w-4 h-4';
  const btnPadding = size === 'sm' ? 'p-1.5' : 'p-2';

  return (
    <div className="relative" ref={menuRef}>
      <button
        onClick={() => setIsOpen(!isOpen)}
        disabled={exporting}
        className={`${btnPadding} rounded-md
          text-[var(--text-muted)] hover:text-[var(--text-primary)]
          hover:bg-[var(--bg-hover)]
          disabled:opacity-50 transition-colors`}
        title="Download chart"
        aria-label="Download chart"
      >
        {exporting ? (
          <Loader2 className={`${iconSize} animate-spin`} />
        ) : (
          <Download className={iconSize} />
        )}
      </button>

      {isOpen && (
        <div
          className="absolute right-0 top-full mt-1 w-36 z-[var(--z-dropdown)]
            bg-[var(--bg-secondary)] border border-[var(--border-primary)]
            rounded-lg shadow-lg overflow-hidden"
        >
          <button
            onClick={() => handleDownload('png')}
            className="w-full flex items-center gap-2 px-3 py-2
              text-left text-xs text-[var(--text-primary)]
              hover:bg-[var(--bg-hover)] transition-colors"
          >
            <Image className="w-3.5 h-3.5 text-[var(--info)]" />
            Download PNG
          </button>
          <button
            onClick={() => handleDownload('svg')}
            className="w-full flex items-center gap-2 px-3 py-2
              text-left text-xs text-[var(--text-primary)]
              hover:bg-[var(--bg-hover)] transition-colors"
          >
            <FileCode className="w-3.5 h-3.5 text-[var(--series-4)]" />
            Download SVG
          </button>
        </div>
      )}
    </div>
  );
}
