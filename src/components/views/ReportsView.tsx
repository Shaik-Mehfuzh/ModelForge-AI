import { useEffect, useState } from 'react';
import { Download } from 'lucide-react';
import { TrainedModelSummary } from '../../types/automl';
import { api } from '../../lib/api';

interface ReportsViewProps {
  models: TrainedModelSummary[];
  selectedModelId: string;
  onSelectModel: (id: string) => void;
}

export function ReportsView({
  models,
  selectedModelId,
  onSelectModel,
}: ReportsViewProps) {
  const model = models.find((m) => m.id === selectedModelId) ?? models[0] ?? null;
  const [markdown, setMarkdown] = useState('');
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!model) return;
    let cancelled = false;
    setLoading(true);
    api
      .getModelReport(model.id)
      .then((res) => {
        if (!cancelled) setMarkdown(res.markdown);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [model?.id]);

  if (!model) {
    return (
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-10 text-center text-sm text-slate-500">
        Train at least one model to generate downloadable AutoML audit reports.
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-5 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
            Automated AutoML Audit Reports
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
            Comprehensive evaluation covering dataset quality, EDA, model leaderboard, SHAP drivers, and engineering recommendations.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <select
            value={model.id}
            onChange={(e) => onSelectModel(e.target.value)}
            className="h-9 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-3 text-xs text-slate-900 dark:text-white"
          >
            {models.map((m) => (
              <option key={m.id} value={m.id}>
                {m.algorithmName} · {m.datasetName} ({m.version})
              </option>
            ))}
          </select>

          <a
            href={`/api/models/${model.id}/report?format=html`}
            download
            className="h-9 px-3.5 inline-flex items-center gap-1.5 rounded-lg bg-blue-600 hover:bg-blue-700 text-white text-xs font-medium whitespace-nowrap"
          >
            <Download className="w-3.5 h-3.5" />
            <span>Download HTML</span>
          </a>

          <a
            href={`/api/models/${model.id}/report?format=md`}
            download
            className="h-9 px-3.5 inline-flex items-center gap-1.5 rounded-lg border border-slate-200 dark:border-slate-700 hover:bg-slate-50 dark:hover:bg-slate-800 text-xs font-medium text-slate-800 dark:text-slate-100 whitespace-nowrap"
          >
            <Download className="w-3.5 h-3.5" />
            <span>Download Markdown</span>
          </a>
        </div>
      </div>

      <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-6">
        {loading ? (
          <div className="h-64 animate-pulse bg-slate-100 dark:bg-slate-800 rounded-lg" />
        ) : (
          <pre className="whitespace-pre-wrap font-mono text-xs leading-relaxed text-slate-800 dark:text-slate-200 overflow-x-auto">
            {markdown}
          </pre>
        )}
      </section>
    </div>
  );
}
