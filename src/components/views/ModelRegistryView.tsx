import { Download, Trash2 } from 'lucide-react';
import {
  ClassificationMetrics,
  NavSection,
  RegressionMetrics,
  TrainedModelSummary,
} from '../../types/automl';

interface ModelRegistryViewProps {
  models: TrainedModelSummary[];
  onSelectModel: (id: string) => void;
  onDeleteModel: (id: string) => Promise<void>;
  onNavigate: (section: NavSection) => void;
}

export function ModelRegistryView({
  models,
  onSelectModel,
  onDeleteModel,
  onNavigate,
}: ModelRegistryViewProps) {
  const formatPrimaryMetric = (m: TrainedModelSummary) => {
    if (m.taskType === 'classification') {
      const cm = m.metrics as ClassificationMetrics;
      return `F1 ${cm.f1Score.toFixed(3)} · AUC ${cm.rocAuc !== null ? cm.rocAuc.toFixed(3) : 'N/A'}`;
    }
    const rm = m.metrics as RegressionMetrics;
    return `R² ${rm.r2.toFixed(3)} · RMSE ${rm.rmse.toFixed(2)}`;
  };

  return (
    <div className="space-y-6">
      <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between">
          <div>
            <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
              Registered Models &amp; MLflow Experiment Runs
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
              Versioned model artifacts persisted in SQLite with hyperparameters, metrics, and portable joblib-schema exports.
            </p>
          </div>
          <span className="text-xs font-mono tabular-nums text-slate-500 dark:text-slate-400">
            {models.length} artifacts
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 dark:border-slate-800 bg-slate-50/80 dark:bg-slate-950/40 text-slate-500 dark:text-slate-400">
                <th className="py-3 px-5">Model / Version</th>
                <th className="py-3 px-4">Dataset / Target</th>
                <th className="py-3 px-4">MLflow Run ID</th>
                <th className="py-3 px-4">Evaluation</th>
                <th className="py-3 px-4">Hyperparameters</th>
                <th className="py-3 px-5 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
              {models.map((m) => (
                <tr key={m.id} className="hover:bg-slate-50 dark:hover:bg-slate-800/40">
                  <td className="py-3 px-5">
                    <div className="font-medium text-sm text-slate-900 dark:text-white">
                      {m.algorithmName}
                    </div>
                    <div className="text-slate-500 dark:text-slate-400 font-mono">
                      {m.version} · {m.taskType}
                    </div>
                  </td>
                  <td className="py-3 px-4">
                    <div className="text-slate-800 dark:text-slate-200">{m.datasetName}</div>
                    <div className="text-slate-500 dark:text-slate-400">
                      Target: {m.targetColumn} ({m.trainRows}/{m.testRows} split)
                    </div>
                  </td>
                  <td className="py-3 px-4 font-mono text-slate-600 dark:text-slate-400">
                    {m.mlflowRunId}
                  </td>
                  <td className="py-3 px-4 font-mono tabular-nums text-blue-600 dark:text-blue-400 font-medium">
                    {formatPrimaryMetric(m)}
                  </td>
                  <td className="py-3 px-4 font-mono text-[11px] text-slate-600 dark:text-slate-400 max-w-[220px] truncate">
                    {JSON.stringify(m.hyperparameters)}
                  </td>
                  <td className="py-3 px-5 text-right whitespace-nowrap">
                    <div className="inline-flex items-center gap-3">
                      <button
                        type="button"
                        onClick={() => {
                          onSelectModel(m.id);
                          onNavigate('predictions');
                        }}
                        className="font-medium text-blue-600 dark:text-blue-400 hover:underline cursor-pointer"
                      >
                        Predict
                      </button>
                      <a
                        href={`/api/models/${m.id}/export`}
                        download
                        className="inline-flex items-center gap-1 font-medium text-violet-700 dark:text-violet-400 hover:underline"
                      >
                        <Download className="w-3.5 h-3.5" />
                        <span>Export</span>
                      </a>
                      <button
                        type="button"
                        onClick={() => onDeleteModel(m.id)}
                        aria-label={`Delete model ${m.algorithmName}`}
                        className="text-slate-400 hover:text-rose-600 dark:hover:text-rose-400 cursor-pointer"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
              {models.length === 0 && (
                <tr>
                  <td colSpan={6} className="py-10 text-center text-slate-500 dark:text-slate-400">
                    No trained models registered yet.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
