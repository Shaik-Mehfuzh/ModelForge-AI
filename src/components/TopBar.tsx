import { Menu, Moon, Sun, Upload } from 'lucide-react';
import { DatasetSummary, NavSection } from '../types/automl';

const SECTION_TITLES: Record<NavSection, string> = {
  overview: 'Overview',
  datasets: 'Dataset Explorer',
  eda: 'Automated EDA',
  preprocessing: 'Data Preprocessing',
  training: 'Model Training',
  comparison: 'Model Comparison',
  explainability: 'Explainable AI',
  predictions: 'Predictions',
  registry: 'Model Registry',
  reports: 'Reports',
  settings: 'Settings',
};

interface TopBarProps {
  activeSection: NavSection;
  datasets: DatasetSummary[];
  activeDatasetId: string;
  onSelectDataset: (id: string) => void;
  darkMode: boolean;
  onToggleDarkMode: () => void;
  onOpenMobileNav: () => void;
  onTriggerUpload: () => void;
}

export function TopBar({
  activeSection,
  datasets,
  activeDatasetId,
  onSelectDataset,
  darkMode,
  onToggleDarkMode,
  onOpenMobileNav,
  onTriggerUpload,
}: TopBarProps) {
  return (
    <header className="sticky top-0 z-30 h-16 bg-white/95 dark:bg-slate-900/95 backdrop-blur-sm border-b border-slate-200 dark:border-slate-800 px-4 sm:px-6 flex items-center justify-between gap-4">
      <div className="flex items-center gap-3 min-w-0">
        <button
          type="button"
          onClick={onOpenMobileNav}
          aria-label="Open navigation menu"
          className="lg:hidden p-2 rounded-lg text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800"
        >
          <Menu className="w-5 h-5" />
        </button>

        <div className="flex items-center gap-2 text-sm min-w-0">
          <span className="text-slate-400 dark:text-slate-500 hidden sm:inline whitespace-nowrap">
            Workspace
          </span>
          <span className="text-slate-300 dark:text-slate-600 hidden sm:inline" aria-hidden="true">
            /
          </span>
          <h1 className="font-display font-semibold text-slate-900 dark:text-white truncate">
            {SECTION_TITLES[activeSection]}
          </h1>
        </div>
      </div>

      <div className="flex items-center gap-2.5 shrink-0">
        {datasets.length > 0 && (
          <div className="hidden md:flex items-center gap-2">
            <label
              htmlFor="global-dataset-select"
              className="text-xs text-slate-500 dark:text-slate-400 whitespace-nowrap"
            >
              Dataset:
            </label>
            <select
              id="global-dataset-select"
              value={activeDatasetId}
              onChange={(e) => onSelectDataset(e.target.value)}
              className="h-9 max-w-[220px] rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-2.5 text-xs font-medium text-slate-800 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-blue-600"
            >
              {datasets.map((ds) => (
                <option key={ds.id} value={ds.id}>
                  {ds.name} ({ds.rows}×{ds.columns})
                </option>
              ))}
            </select>
          </div>
        )}

        <button
          type="button"
          onClick={onToggleDarkMode}
          aria-label={darkMode ? 'Switch to light mode' : 'Switch to dark mode'}
          className="h-9 w-9 inline-flex items-center justify-center rounded-lg border border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800 transition-colors"
        >
          {darkMode ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
        </button>

        <button
          type="button"
          onClick={onTriggerUpload}
          className="h-9 px-3.5 inline-flex items-center gap-2 rounded-lg bg-blue-600 hover:bg-blue-700 text-white text-xs font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer"
        >
          <Upload className="w-3.5 h-3.5" />
          <span>Upload CSV</span>
        </button>
      </div>
    </header>
  );
}
