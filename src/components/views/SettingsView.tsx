import { useState } from 'react';
import { AppSettings } from '../../types/automl';
import { api } from '../../lib/api';

interface SettingsViewProps {
  settings: AppSettings;
  darkMode: boolean;
  onToggleDarkMode: () => void;
  onSettingsSaved: (next: AppSettings) => void;
}

export function SettingsView({
  settings,
  darkMode,
  onToggleDarkMode,
  onSettingsSaved,
}: SettingsViewProps) {
  const [form, setForm] = useState<AppSettings>(settings);
  const [saving, setSaving] = useState(false);
  const [savedMsg, setSavedMsg] = useState('');

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    setSavedMsg('');
    try {
      const res = await api.updateSettings(form);
      onSettingsSaved(res.settings);
      setSavedMsg('Workspace defaults saved to SQLite.');
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="max-w-3xl space-y-6">
      <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-6">
        <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
          AutoML Engineering Defaults
        </h2>
        <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
          Configure reproducible random seeds, cross-validation parameters, and MLflow experiment naming.
        </p>

        <form onSubmit={handleSave} className="mt-5 space-y-4">
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div>
              <label className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1.5">
                Reproducible Random Seed
              </label>
              <input
                type="number"
                value={form.defaultSeed}
                onChange={(e) =>
                  setForm({ ...form, defaultSeed: Number(e.target.value) || 42 })
                }
                className="w-full h-9 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-3 text-xs font-mono text-slate-900 dark:text-white"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1.5">
                Default Cross-Validation Folds
              </label>
              <input
                type="number"
                min={2}
                max={10}
                value={form.defaultCvFolds}
                onChange={(e) =>
                  setForm({ ...form, defaultCvFolds: Number(e.target.value) || 5 })
                }
                className="w-full h-9 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-3 text-xs font-mono text-slate-900 dark:text-white"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1.5">
                Default Test Split Ratio
              </label>
              <input
                type="number"
                min={0.1}
                max={0.4}
                step={0.05}
                value={form.defaultTestSize}
                onChange={(e) =>
                  setForm({ ...form, defaultTestSize: Number(e.target.value) || 0.2 })
                }
                className="w-full h-9 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-3 text-xs font-mono text-slate-900 dark:text-white"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1.5">
                Default Optuna Trials
              </label>
              <input
                type="number"
                min={4}
                max={30}
                value={form.defaultOptunaTrials}
                onChange={(e) =>
                  setForm({ ...form, defaultOptunaTrials: Number(e.target.value) || 12 })
                }
                className="w-full h-9 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-3 text-xs font-mono text-slate-900 dark:text-white"
              />
            </div>
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1.5">
              MLflow Experiment Namespace
            </label>
            <input
              type="text"
              value={form.mlflowExperimentName}
              onChange={(e) =>
                setForm({ ...form, mlflowExperimentName: e.target.value })
              }
              className="w-full h-9 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-3 text-xs font-mono text-slate-900 dark:text-white"
            />
          </div>

          <div className="pt-2 flex items-center justify-between">
            <span className="text-xs text-emerald-600 dark:text-emerald-400">
              {savedMsg}
            </span>
            <button
              type="submit"
              disabled={saving}
              className="h-9 px-4 rounded-lg bg-blue-600 hover:bg-blue-700 text-white text-xs font-medium cursor-pointer"
            >
              {saving ? 'Saving...' : 'Save Settings'}
            </button>
          </div>
        </form>
      </section>

      <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-6 flex items-center justify-between">
        <div>
          <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-white">
            Interface Theme
          </h3>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
            Switch between crisp light workspace and low-glare dark mode.
          </p>
        </div>
        <button
          type="button"
          onClick={onToggleDarkMode}
          className="h-9 px-4 rounded-lg border border-slate-200 dark:border-slate-700 hover:bg-slate-50 dark:hover:bg-slate-800 text-xs font-medium text-slate-800 dark:text-slate-100 cursor-pointer"
        >
          {darkMode ? 'Switch to Light Mode' : 'Switch to Dark Mode'}
        </button>
      </section>
    </div>
  );
}
