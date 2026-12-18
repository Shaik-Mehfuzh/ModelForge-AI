import { useRef, useState } from 'react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from 'recharts';
import { ArrowRight, Upload, FileSpreadsheet } from 'lucide-react';
import {
  ClassificationMetrics,
  NavSection,
  OverviewPayload,
  RegressionMetrics,
} from '../../types/automl';

interface OverviewViewProps {
  overview: OverviewPayload | null;
  onNavigate: (section: NavSection) => void;
  onUploadFile: (file: File) => Promise<void>;
  onLoadSample: (key: string) => Promise<void>;
  onSelectExperiment: (experimentId: string) => void;
}

export function OverviewView({
  overview,
  onNavigate,
  onUploadFile,
  onLoadSample,
  onSelectExperiment,
}: OverviewViewProps) {
  const fileRef = useRef<HTMLInputElement>(null);
  const [uploading, setUploading] = useState(false);

  const stats = overview?.stats;
  const bestModel = stats?.bestModel;
  const latestExp = overview?.recentExperiments[0];

  const bestMetricText = (() => {
    if (!bestModel) return '—';
    if (bestModel.taskType === 'classification') {
      const m = bestModel.metrics as ClassificationMetrics;
      return `${(m.f1Score * 100).toFixed(1)}% F1`;
    }
    const m = bestModel.metrics as RegressionMetrics;
    return `${m.r2.toFixed(3)} R²`;
  })();

  const comparisonChartData =
    latestExp?.models.map((m) => ({
      name: m.algorithmName.replace(' Regressor', '').replace(' (Tuned)', '*'),
      cvScore: Number((m.cvMeanScore * 100).toFixed(1)),
      composite: Number((m.compositeRankScore * 100).toFixed(1)),
    })) ?? [];

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploading(true);
    try {
      await onUploadFile(file);
    } finally {
      setUploading(false);
      e.target.value = '';
    }
  };

  return (
    <div className="space-y-6">
      {/* KPI Strip */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-5">
          <div className="text-xs font-medium text-slate-500 dark:text-slate-400">
            Total Datasets
          </div>
          <div className="mt-2 font-display text-2xl font-bold text-slate-900 dark:text-white tabular-nums">
            {stats?.totalDatasets ?? 0}
          </div>
          <div className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            Validated CSV schemas stored
          </div>
        </div>

        <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-5">
          <div className="text-xs font-medium text-slate-500 dark:text-slate-400">
            Models Trained
          </div>
          <div className="mt-2 font-display text-2xl font-bold text-slate-900 dark:text-white tabular-nums">
            {stats?.modelsTrained ?? 0}
          </div>
          <div className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            Across {stats?.totalExperiments ?? 0} experiments
          </div>
        </div>

        <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-5">
          <div className="text-xs font-medium text-slate-500 dark:text-slate-400">
            Best Model Performance
          </div>
          <div className="mt-2 font-display text-2xl font-bold text-blue-600 dark:text-blue-400 tabular-nums">
            {bestMetricText}
          </div>
          <div className="mt-1 text-xs text-slate-500 dark:text-slate-400 truncate">
            {bestModel ? `${bestModel.algorithmName} · ${bestModel.datasetName}` : 'No models trained yet'}
          </div>
        </div>

        <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-5">
          <div className="text-xs font-medium text-slate-500 dark:text-slate-400">
            Predictions Served
          </div>
          <div className="mt-2 font-display text-2xl font-bold text-violet-700 dark:text-violet-400 tabular-nums">
            {stats?.totalPredictions ?? 0}
          </div>
          <div className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            Single &amp; batch CSV inferences
          </div>
        </div>
      </div>

      {/* Main Split: Dataset Upload + Recent Model Comparison */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        <section className="lg:col-span-5 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-6 flex flex-col justify-between">
          <div>
            <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
              Quick Dataset Ingestion
            </h2>
            <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
              Upload a CSV dataset for automated schema profiling, missing-value detection, and EDA.
            </p>

            <input
              ref={fileRef}
              type="file"
              accept=".csv"
              onChange={handleFileChange}
              className="hidden"
            />
            <button
              type="button"
              disabled={uploading}
              onClick={() => fileRef.current?.click()}
              className="mt-4 w-full border border-dashed border-slate-300 dark:border-slate-700 hover:border-blue-500 dark:hover:border-blue-500 rounded-xl py-7 px-4 flex flex-col items-center justify-center text-center transition-colors cursor-pointer bg-slate-50/70 dark:bg-slate-950/40"
            >
              <Upload className="w-6 h-6 text-blue-600 dark:text-blue-400 mb-2" />
              <span className="text-sm font-medium text-slate-900 dark:text-white">
                {uploading ? 'Profiling CSV dataset...' : 'Select a CSV file from your computer'}
              </span>
              <span className="mt-1 text-xs text-slate-500 dark:text-slate-400">
                Supports numerical, categorical, and boolean columns up to 15 MB
              </span>
            </button>
          </div>

          <div className="mt-6 pt-5 border-t border-slate-200 dark:border-slate-800">
            <div className="text-xs font-medium text-slate-500 dark:text-slate-400 mb-2.5">
              Or load a benchmark dataset
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
              {overview?.sampleCatalog.map((sample) => (
                <button
                  key={sample.key}
                  type="button"
                  onClick={() => onLoadSample(sample.key)}
                  className="flex items-center justify-between gap-2 px-3 py-2 rounded-lg border border-slate-200 dark:border-slate-700 hover:border-blue-500 dark:hover:border-blue-500 text-left text-xs transition-colors cursor-pointer"
                >
                  <span className="font-medium text-slate-800 dark:text-slate-200 truncate">
                    {sample.name}
                  </span>
                  <span className="text-slate-400 dark:text-slate-500 shrink-0 capitalize">
                    {sample.taskHint === 'classification' ? 'Clf' : 'Reg'}
                  </span>
                </button>
              ))}
            </div>
          </div>
        </section>

        <section className="lg:col-span-7 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-6 flex flex-col">
          <div className="flex items-center justify-between gap-4 mb-4">
            <div>
              <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
                Recent Model Comparison
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
                {latestExp
                  ? `${latestExp.name} · ${latestExp.taskType} · Target: ${latestExp.targetColumn}`
                  : 'Train models to inspect cross-validated vs. composite test scores'}
              </p>
            </div>
            {latestExp && (
              <button
                type="button"
                onClick={() => {
                  onSelectExperiment(latestExp.id);
                  onNavigate('comparison');
                }}
                className="inline-flex items-center gap-1.5 text-xs font-medium text-blue-600 dark:text-blue-400 hover:underline whitespace-nowrap cursor-pointer"
              >
                <span>View leaderboard</span>
                <ArrowRight className="w-3.5 h-3.5" />
              </button>
            )}
          </div>

          {comparisonChartData.length > 0 ? (
            <div className="flex-1 min-h-[260px]">
              <ResponsiveContainer width="100%" height={260}>
                <BarChart data={comparisonChartData} margin={{ top: 10, right: 12, left: -12, bottom: 5 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                  <XAxis dataKey="name" tick={{ fontSize: 11, fill: '#64748b' }} />
                  <YAxis tick={{ fontSize: 11, fill: '#64748b' }} domain={[0, 100]} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0f172a',
                      border: 'none',
                      borderRadius: '8px',
                      color: '#f8fafc',
                      fontSize: '12px',
                    }}
                  />
                  <Bar dataKey="cvScore" name="CV Score (%)" fill="#2563EB" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="composite" name="Test Composite (%)" fill="#6D28D9" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="flex-1 flex flex-col items-center justify-center py-12 text-center">
              <FileSpreadsheet className="w-8 h-8 text-slate-300 dark:text-slate-600 mb-2" />
              <p className="text-sm text-slate-600 dark:text-slate-400">
                No experiments have been executed yet.
              </p>
              <button
                type="button"
                onClick={() => onNavigate('training')}
                className="mt-3 px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-700 text-white text-xs font-medium cursor-pointer"
              >
                Start Model Training
              </button>
            </div>
          )}
        </section>
      </div>

      {/* Recent Experiments Table */}
      <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between gap-4">
          <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
            Recent Experiments
          </h2>
          <button
            type="button"
            onClick={() => onNavigate('training')}
            className="text-xs font-medium text-blue-600 dark:text-blue-400 hover:underline whitespace-nowrap cursor-pointer"
          >
            New Experiment
          </button>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead>
              <tr className="border-b border-slate-200 dark:border-slate-800 bg-slate-50/80 dark:bg-slate-950/40 text-xs font-medium text-slate-500 dark:text-slate-400">
                <th className="py-3 px-6">Experiment</th>
                <th className="py-3 px-4">Dataset</th>
                <th className="py-3 px-4">Task / Target</th>
                <th className="py-3 px-4">Best Model</th>
                <th className="py-3 px-4 text-right">Primary Score</th>
                <th className="py-3 px-4 text-right">Models</th>
                <th className="py-3 px-6 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
              {(overview?.recentExperiments ?? []).map((exp) => (
                <tr
                  key={exp.id}
                  className="hover:bg-slate-50 dark:hover:bg-slate-800/40 transition-colors"
                >
                  <td className="py-3 px-6 font-medium text-slate-900 dark:text-white">
                    {exp.name}
                  </td>
                  <td className="py-3 px-4 text-slate-600 dark:text-slate-300">
                    {exp.datasetName}
                  </td>
                  <td className="py-3 px-4 text-slate-600 dark:text-slate-300">
                    <span className="capitalize">{exp.taskType}</span> · {exp.targetColumn}
                  </td>
                  <td className="py-3 px-4 text-slate-800 dark:text-slate-200">
                    {exp.bestAlgorithmName}
                  </td>
                  <td className="py-3 px-4 text-right font-mono tabular-nums font-medium text-blue-600 dark:text-blue-400">
                    {exp.bestScoreValue.toFixed(4)}
                  </td>
                  <td className="py-3 px-4 text-right font-mono tabular-nums text-slate-600 dark:text-slate-400">
                    {exp.models.length}
                  </td>
                  <td className="py-3 px-6 text-right">
                    <button
                      type="button"
                      onClick={() => {
                        onSelectExperiment(exp.id);
                        onNavigate('comparison');
                      }}
                      className="text-xs font-medium text-blue-600 dark:text-blue-400 hover:underline cursor-pointer"
                    >
                      Inspect
                    </button>
                  </td>
                </tr>
              ))}
              {(!overview?.recentExperiments || overview.recentExperiments.length === 0) && (
                <tr>
                  <td colSpan={7} className="py-8 text-center text-sm text-slate-500 dark:text-slate-400">
                    No experiments recorded yet.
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
