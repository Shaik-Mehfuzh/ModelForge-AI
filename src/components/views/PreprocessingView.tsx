import { useState } from 'react';
import { Play, ShieldCheck } from 'lucide-react';
import { DatasetDetail, NavSection, PreprocessingConfig } from '../../types/automl';
import { api } from '../../lib/api';

interface PreprocessingViewProps {
  dataset: DatasetDetail | null;
  config: PreprocessingConfig;
  onChangeConfig: (next: PreprocessingConfig) => void;
  onNavigate: (section: NavSection) => void;
}

export function PreprocessingView({
  dataset,
  config,
  onChangeConfig,
  onNavigate,
}: PreprocessingViewProps) {
  const [preview, setPreview] = useState<{
    originalRows: number;
    trainRows: number;
    testRows: number;
    droppedMissingTargets: number;
    droppedDuplicates: number;
    inputFeatureCount: number;
    transformedFeatureCount: number;
    transformedFeatureNames: string[];
    classLabels: string[];
    sampleTransformedRows: number[][];
  } | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  if (!dataset) {
    return (
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-10 text-center text-sm text-slate-500">
        Select or upload a dataset first to configure preprocessing pipelines.
      </div>
    );
  }

  const toggleFeature = (col: string) => {
    const exists = config.selectedFeatures.includes(col);
    const next = exists
      ? config.selectedFeatures.filter((f) => f !== col)
      : [...config.selectedFeatures, col];
    onChangeConfig({ ...config, selectedFeatures: next });
  };

  const handlePreview = async () => {
    setLoading(true);
    setError('');
    try {
      const res = await api.previewPipeline(dataset.id, config);
      setPreview(res.summary);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Preview failed.');
    } finally {
      setLoading(false);
    }
  };

  const handleTargetChange = async (newTarget: string) => {
    const nextFeatures = config.selectedFeatures.filter((f) => f !== newTarget);
    try {
      const res = await api.inferTask(dataset.id, newTarget);
      onChangeConfig({
        ...config,
        targetColumn: newTarget,
        taskType: res.taskType,
        selectedFeatures: nextFeatures,
      });
    } catch {
      onChangeConfig({
        ...config,
        targetColumn: newTarget,
        selectedFeatures: nextFeatures,
      });
    }
  };

  return (
    <div className="space-y-6">
      {/* Leakage Prevention Notice */}
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-5 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div className="flex items-start gap-3">
          <ShieldCheck className="w-5 h-5 text-emerald-600 dark:text-emerald-400 shrink-0 mt-0.5" />
          <div>
            <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-white">
              Leakage-Free Pipeline Architecture
            </h2>
            <p className="text-xs text-slate-600 dark:text-slate-400 mt-0.5">
              Imputers, encoders, scalers, and feature selectors are fitted strictly on training splits and inside each CV fold — never on test data.
            </p>
          </div>
        </div>
        <button
          type="button"
          onClick={handlePreview}
          disabled={loading || config.selectedFeatures.length === 0}
          className="h-9 px-4 inline-flex items-center gap-2 rounded-lg bg-blue-600 hover:bg-blue-700 disabled:opacity-50 text-white text-xs font-medium whitespace-nowrap cursor-pointer"
        >
          <Play className="w-3.5 h-3.5" />
          <span>{loading ? 'Running Pipeline...' : 'Test Pipeline Fit'}</span>
        </button>
      </div>

      {error && (
        <div className="rounded-lg border border-rose-200 dark:border-rose-900 bg-rose-50 dark:bg-rose-950/30 px-4 py-3 text-xs text-rose-700 dark:text-rose-300">
          {error}
        </div>
      )}

      {/* Configuration Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <section className="lg:col-span-7 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-6 space-y-5">
          <h3 className="font-display text-base font-semibold text-slate-900 dark:text-white">
            Pipeline Transformations
          </h3>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div>
              <label className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1.5">
                Target Column
              </label>
              <select
                value={config.targetColumn}
                onChange={(e) => handleTargetChange(e.target.value)}
                className="w-full h-9 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-3 text-xs text-slate-900 dark:text-white"
              >
                {dataset.columnProfiles.map((c) => (
                  <option key={c.name} value={c.name}>
                    {c.name} ({c.inferredType})
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1.5">
                Problem Type
              </label>
              <select
                value={config.taskType}
                onChange={(e) =>
                  onChangeConfig({
                    ...config,
                    taskType: e.target.value as 'classification' | 'regression',
                  })
                }
                className="w-full h-9 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-3 text-xs text-slate-900 dark:text-white"
              >
                <option value="classification">Classification</option>
                <option value="regression">Regression</option>
              </select>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1.5">
                Numerical Imputation
              </label>
              <select
                value={config.numericalImputation}
                onChange={(e) =>
                  onChangeConfig({
                    ...config,
                    numericalImputation: e.target.value as 'mean' | 'median',
                  })
                }
                className="w-full h-9 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-3 text-xs text-slate-900 dark:text-white"
              >
                <option value="median">Median (Robust to outliers)</option>
                <option value="mean">Mean</option>
              </select>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1.5">
                Categorical Imputation
              </label>
              <select
                value={config.categoricalImputation}
                onChange={(e) =>
                  onChangeConfig({
                    ...config,
                    categoricalImputation: e.target.value as 'most_frequent' | 'constant',
                  })
                }
                className="w-full h-9 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-3 text-xs text-slate-900 dark:text-white"
              >
                <option value="most_frequent">Most Frequent (Mode)</option>
                <option value="constant">Constant (&quot;Missing&quot;)</option>
              </select>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1.5">
                Categorical Encoding
              </label>
              <select
                value={config.encoding}
                onChange={(e) =>
                  onChangeConfig({
                    ...config,
                    encoding: e.target.value as 'onehot' | 'ordinal',
                  })
                }
                className="w-full h-9 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-3 text-xs text-slate-900 dark:text-white"
              >
                <option value="onehot">One-Hot Encoding</option>
                <option value="ordinal">Ordinal Encoding</option>
              </select>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1.5">
                Numerical Scaling
              </label>
              <select
                value={config.scaling}
                onChange={(e) =>
                  onChangeConfig({
                    ...config,
                    scaling: e.target.value as 'standard' | 'minmax' | 'robust' | 'none',
                  })
                }
                className="w-full h-9 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-3 text-xs text-slate-900 dark:text-white"
              >
                <option value="standard">StandardScaler (Z-Score)</option>
                <option value="robust">RobustScaler (Median / IQR)</option>
                <option value="minmax">MinMaxScaler [0, 1]</option>
                <option value="none">None</option>
              </select>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1.5">
                Feature Selection
              </label>
              <select
                value={config.featureSelection}
                onChange={(e) =>
                  onChangeConfig({
                    ...config,
                    featureSelection: e.target.value as
                      | 'all'
                      | 'variance_threshold'
                      | 'top_k_f_score',
                  })
                }
                className="w-full h-9 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-3 text-xs text-slate-900 dark:text-white"
              >
                <option value="all">Keep all selected features</option>
                <option value="variance_threshold">Drop near-zero variance</option>
                <option value="top_k_f_score">Top-K by target correlation</option>
              </select>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1.5">
                Test Split Ratio ({Math.round(config.testSize * 100)}%)
              </label>
              <input
                type="range"
                min={0.1}
                max={0.35}
                step={0.05}
                value={config.testSize}
                onChange={(e) =>
                  onChangeConfig({ ...config, testSize: Number(e.target.value) })
                }
                className="w-full accent-blue-600"
              />
            </div>
          </div>

          <div className="flex flex-wrap gap-5 pt-2">
            <label className="inline-flex items-center gap-2 text-xs text-slate-700 dark:text-slate-300 cursor-pointer">
              <input
                type="checkbox"
                checked={config.dropDuplicates}
                onChange={(e) =>
                  onChangeConfig({ ...config, dropDuplicates: e.target.checked })
                }
                className="rounded border-slate-300 accent-blue-600"
              />
              <span>Remove duplicate rows</span>
            </label>

            <label className="inline-flex items-center gap-2 text-xs text-slate-700 dark:text-slate-300 cursor-pointer">
              <input
                type="checkbox"
                checked={config.stratified}
                onChange={(e) =>
                  onChangeConfig({ ...config, stratified: e.target.checked })
                }
                className="rounded border-slate-300 accent-blue-600"
              />
              <span>Stratified train/test split</span>
            </label>

            <label className="inline-flex items-center gap-2 text-xs text-slate-700 dark:text-slate-300 cursor-pointer">
              <input
                type="checkbox"
                checked={config.handleImbalance}
                onChange={(e) =>
                  onChangeConfig({ ...config, handleImbalance: e.target.checked })
                }
                className="rounded border-slate-300 accent-blue-600"
              />
              <span>Balanced class weights</span>
            </label>
          </div>
        </section>

        {/* Feature Inclusion Checklist */}
        <section className="lg:col-span-5 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-6">
          <div className="flex items-center justify-between mb-3">
            <h3 className="font-display text-base font-semibold text-slate-900 dark:text-white">
              Input Feature Selection
            </h3>
            <span className="text-xs font-mono tabular-nums text-slate-500 dark:text-slate-400">
              {config.selectedFeatures.length} selected
            </span>
          </div>

          <div className="space-y-2 max-h-[320px] overflow-y-auto pr-1">
            {dataset.columnProfiles
              .filter((c) => c.name !== config.targetColumn)
              .map((col) => {
                const checked = config.selectedFeatures.includes(col.name);
                return (
                  <label
                    key={col.name}
                    className="flex items-center justify-between gap-3 px-3 py-2 rounded-lg border border-slate-200 dark:border-slate-800 hover:bg-slate-50 dark:hover:bg-slate-800/40 cursor-pointer text-xs"
                  >
                    <div className="flex items-center gap-2.5 min-w-0">
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() => toggleFeature(col.name)}
                        className="rounded border-slate-300 accent-blue-600"
                      />
                      <span className="font-medium text-slate-900 dark:text-white truncate">
                        {col.name}
                      </span>
                    </div>
                    <span className="text-slate-500 dark:text-slate-400 shrink-0">
                      {col.inferredType}
                      {col.isIdLike ? ' · ID' : ''}
                    </span>
                  </label>
                );
              })}
          </div>

          <div className="mt-5 pt-4 border-t border-slate-200 dark:border-slate-800 flex justify-end">
            <button
              type="button"
              onClick={() => onNavigate('training')}
              className="h-9 px-4 rounded-lg bg-violet-700 hover:bg-violet-800 text-white text-xs font-medium cursor-pointer"
            >
              Proceed to Model Training
            </button>
          </div>
        </section>
      </div>

      {/* Pipeline Dry-Run Output */}
      {preview && (
        <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-6 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h3 className="font-display text-base font-semibold text-slate-900 dark:text-white">
              Fitted Training Matrix Preview
            </h3>
            <div className="text-xs font-mono tabular-nums text-slate-600 dark:text-slate-300">
              Train: {preview.trainRows} rows · Test: {preview.testRows} rows · Duplicates dropped: {preview.droppedDuplicates} · Features: {preview.transformedFeatureCount}
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-800 bg-slate-50/80 dark:bg-slate-950/40 text-slate-500 dark:text-slate-400">
                  {preview.transformedFeatureNames.map((fn) => (
                    <th key={fn} className="py-2 px-3 whitespace-nowrap font-mono">
                      {fn}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
                {preview.sampleTransformedRows.map((row, rIdx) => (
                  <tr key={rIdx}>
                    {row.map((val, cIdx) => (
                      <td key={cIdx} className="py-2 px-3 font-mono tabular-nums text-slate-700 dark:text-slate-200">
                        {val.toFixed(3)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}
