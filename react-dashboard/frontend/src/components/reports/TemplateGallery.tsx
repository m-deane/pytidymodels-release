/**
 * TemplateGallery
 * Visual card-based gallery for selecting report templates.
 * Replaces the simple dropdown with a visual preview of each template.
 */

import { clsx } from 'clsx';
import {
  Briefcase,
  BarChart3,
  TrendingUp,
  ClipboardList,
  Zap,
  File,
  Check,
  Database,
  Layers,
  Filter,
  FolderTree,
  Activity,
  Target,
} from 'lucide-react';
import {
  TEMPLATE_GALLERY,
  type TemplateName,
  type TemplateInfo,
} from '../../store/reportTileStore';

const ICON_MAP: Record<string, typeof Briefcase> = {
  briefcase: Briefcase,
  'bar-chart': BarChart3,
  'trending-up': TrendingUp,
  clipboard: ClipboardList,
  zap: Zap,
  file: File,
  database: Database,
  layers: Layers,
  filter: Filter,
  'folder-tree': FolderTree,
  activity: Activity,
  target: Target,
};

interface TemplateCardProps {
  template: TemplateInfo;
  isActive: boolean;
  onSelect: (name: TemplateName) => void;
}

function TemplateCard({ template, isActive, onSelect }: TemplateCardProps) {
  const Icon = ICON_MAP[template.icon] || File;

  return (
    <button
      onClick={() => onSelect(template.name)}
      className={clsx(
        'relative flex flex-col items-center p-4 rounded-xl border-2 transition-colors text-center',
        'hover:shadow-md hover:border-[color-mix(in_srgb,var(--accent-text)_50%,transparent)]',
        isActive
          ? 'border-[var(--accent-text)] bg-[color-mix(in_srgb,var(--accent-text)_10%,transparent)] shadow-sm'
          : 'border-[var(--border-primary)] bg-[var(--bg-secondary)]'
      )}
    >
      {isActive && (
        <div className="absolute top-2 right-2 w-5 h-5 rounded-full bg-[var(--primary)] flex items-center justify-center">
          <Check className="w-3 h-3 text-[var(--on-primary)]" />
        </div>
      )}
      <div
        className={clsx(
          'w-10 h-10 rounded-lg flex items-center justify-center mb-2',
          isActive ? 'bg-[color-mix(in_srgb,var(--accent-text)_20%,transparent)]' : 'bg-[var(--bg-hover)]'
        )}
      >
        <Icon
          className={clsx(
            'w-5 h-5',
            isActive ? 'text-[var(--accent-text)]' : 'text-[var(--text-muted)]'
          )}
        />
      </div>
      <h4 className="text-sm font-semibold text-[var(--text-primary)] mb-1">
        {template.label}
      </h4>
      <p className="text-xs text-[var(--text-muted)] leading-relaxed">
        {template.description}
      </p>
      <span className="text-xs text-[var(--text-muted)] mt-2 uppercase tracking-wider">
        {template.tileCount === 0 ? 'Empty' : `${template.tileCount} tiles`}
      </span>
    </button>
  );
}

interface TemplateGalleryProps {
  activeTemplate: TemplateName;
  onSelect: (name: TemplateName) => void;
}

export function TemplateGallery({ activeTemplate, onSelect }: TemplateGalleryProps) {
  return (
    <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
      {TEMPLATE_GALLERY.map((template) => (
        <TemplateCard
          key={template.name}
          template={template}
          isActive={activeTemplate === template.name}
          onSelect={onSelect}
        />
      ))}
    </div>
  );
}
