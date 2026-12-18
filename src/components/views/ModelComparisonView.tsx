import { useState } from 'react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  LineChart,
  Line,
  Legend,
} from 'recharts';
import { Sparkles } from 'lucide-react';
import {
  ClassificationMetrics,
  ExperimentRecord,
  NavSection,
  RegressionMetrics,
} from '../../types/automl';
import { api } from '../../lib/api';

interface ModelComparisonViewProps {
  experiments: ExperimentRecord[];
  activeExperimentId: string;
  onSelectExperiment: (id: string) => void;
  onExperimentUpdated: (exp: ExperimentRecord) => void;
  onSelectModel: (modelId: string) => void;
  onNavigate: (section: NavSection) => void;
}

export function ModelComparisonView({
  experiments,
  activeExperimentId,
  onSelectExperiment,
  onExperimentUpdated,
  onSelectModel,
  onNavigate,
}: ModelComparisonViewProps) {
  const experiment =
    experiments.find((e) => e.id === activeExperimentId) ?? experiments[0] ?? null;

  const [tuneAlgoId, setTuneAlgoId] = useState('');
  const [nTrials, setNTrials] = useState(12);
  const [optimizing, setOptimizing] = useState(false);
  const [optError, setOptError] = useState('');

  if (!experiment) {
    return (
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-10 text-center text-sm text-slate-500">
        No experiments run yet. Train models first to compare performance metrics.
      </div>
    );
  }

  const effectiveTuneAlgo =
    tuneAlgoId && experiment.models.some((m) => m.algorithmId === tuneAlgoId)
      ? tuneAlgoId
      : experiment.models[0]?.algorithmId ?? '';

  const bestModel = experiment.models[0];
  const isClf = experiment.taskType === 'classification';

  const chartData = experiment.models.map((m) => {
    if (isClf) {
      const cm = m.metrics as ClassificationMetrics;
      return {
        name: m.algorithmName.replace(' (Tuned)', '*'),
        F1: Number((cm.f1Score * 100).toFixed(1)),
        Precision: Number((cm.precision * 100).toFixed(1)),
        Recall: Number((cm.recall * 100).toFixed(1)),
        ROC_AUC: cm.rocAuc !== null ? Number((cm.rocAuc * 100).toFixed(1)) : 0,
      };
    }
    const rm = m.metrics as RegressionMetrics;
    return {
      name: m.algorithmName.replace(' Regressor', '').replace(' (Tuned)', '*'),
      R2: Number((rm.r2 * 100).toFixed(1)),
      Composite: Number((rm.compositeScore * 100).toFixed(1)),
    };
  });

  const handleRunOptuna = async () => {
    if (!effectiveTuneAlgo) return;
    setOptimizing(true);
    setOptError('');
    try {
      const res = await api.optimizeExperiment(experiment.id, effectiveTuneAlgo, nTrials);
      onExperimentUpdated(res.experiment);
    } catch (e) {
      setOptError(e instanceof Error ? e.message : 'Optimization failed.');
    } finally {
      setOptimizing(false);
    }
  };

  const opt = experiment.optimizationResult;

  return (
    <div className="space-y-6">
      {/* Experiment Selector Bar */}
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-5 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
            {experiment.name}
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
            {experiment.datasetName} · <span className="capitalize">{experiment.taskType}</span> · Target: {experiment.targetColumn} · Ranked by multi-metric composite score
          </p>
        </div>

        <select
          value={experiment.id}
          onChange={(e) => onSelectExperiment(e.target.value)}
          className="h-9 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-3 text-xs text-slate-900 dark:text-white"
        >
          {experiments.map((exp) => (
            <option key={exp.id} value={exp.id}>
              {exp.name} ({exp.models.length} models)
            </option>
          ))}
        </select>
      </div>

      {/* Multi-Metric Ranking Table */}
      <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between">
          <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-white">
            Model Ranking Leaderboard
          </h3>
          <span className="text-xs text-slate-500 dark:text-slate-400">
            Best model: {bestModel?.algorithmName}
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 dark:border-slate-800 bg-slate-50/80 dark:bg-slate-950/40 text-slate-500 dark:text-slate-400">
                <th className="py-3 px-4">Rank</th>
                <th className="py-3 px-4">Algorithm</th>
                <th className="py-3 px-3 text-right">CV Mean</th>
                {isClf ? (
                  <>
                    <th className="py-3 px-3 text-right">F1-Score</th>
                    <th className="py-3 px-3 text-right">ROC-AUC</th>
                    <th className="py-3 px-3 text-right">Precision</th>
                    <th className="py-3 px-3 text-right">Recall</th>
                    <th className="py-3 px-3 text-right">Accuracy</th>
                  </>
                ) : (
                  <>
                    <th className="py-3 px-3 text-right">R²</th>
                    <th className="py-3 px-3 text-right">Adj. R²</th>
                    <th className="py-3 px-3 text-right">RMSE</th>
                    <th className="py-3 px-3 text-right">MAE</th>
                    <th className="py-3 px-3 text-right">MSE</th>
                  </>
                )}
                <th className="py-3 px-3 text-right">Composite</th>
                <th className="py-3 px-4 text-right">Inspect</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
              {experiment.models.map((m, idx) => (
                <tr
                  key={m.id}
                  className={
                    idx === 0
                      ? 'bg-blue-50/40 dark:bg-blue-950/20'
                      : 'hover:bg-slate-50 dark:hover:bg-slate-800/40'
                  }
                >
                  <td className="py-3 px-4 font-mono tabular-nums font-semibold text-slate-700 dark:text-slate-300">
                    #{idx + 1}
                  </td>
                  <td className="py-3 px-4">
                    <div className="font-medium text-slate-900 dark:text-white">
                      {m.algorithmName}
                    </div>
                    <div className="text-[11px] text-slate-500 dark:text-slate-400">
                      {m.version} · {m.trainingTimeMs} ms
                    </div>
                  </td>
                  <td className="py-3 px-3 text-right font-mono tabular-nums">
                    {m.cvMeanScore.toFixed(4)}
                  </td>
                  {isClf ? (
                    (() => {
                      const cm = m.metrics as ClassificationMetrics;
                      return (
                        <>
                          <td className="py-3 px-3 text-right font-mono tabular-nums font-semibold text-blue-600 dark:text-blue-400">
                            {cm.f1Score.toFixed(4)}
                          </td>
                          <td className="py-3 px-3 text-right font-mono tabular-nums">
                            {cm.rocAuc !== null ? cm.rocAuc.toFixed(4) : 'N/A'}
                          </td>
                          <td className="py-3 px-3 text-right font-mono tabular-nums">
                            {cm.precision.toFixed(4)}
                          </td>
                          <td className="py-3 px-3 text-right font-mono tabular-nums">
                            {cm.recall.toFixed(4)}
                          </td>
                          <td className="py-3 px-3 text-right font-mono tabular-nums">
                            {cm.accuracy.toFixed(4)}
                          </td>
                        </>
                      );
                    })()
                  ) : (
                    (() => {
                      const rm = m.metrics as RegressionMetrics;
                      return (
                        <>
                          <td className="py-3 px-3 text-right font-mono tabular-nums font-semibold text-blue-600 dark:text-blue-400">
                            {rm.r2.toFixed(4)}
                          </td>
                          <td className="py-3 px-3 text-right font-mono tabular-nums">
                            {rm.adjustedR2.toFixed(4)}
                          </td>
                          <td className="py-3 px-3 text-right font-mono tabular-nums">
                            {rm.rmse.toFixed(2)}
                          </td>
                          <td className="py-3 px-3 text-right font-mono tabular-nums">
                            {rm.mae.toFixed(2)}
                          </td>
                          <td className="py-3 px-3 text-right font-mono tabular-nums">
                            {rm.mse.toFixed(1)}
                          </td>
                        </>
                      );
                    })()
                  )}
                  <td className="py-3 px-3 text-right font-mono tabular-nums font-semibold text-violet-700 dark:text-violet-400">
                    {m.compositeRankScore.toFixed(4)}
                  </td>
                  <td className="py-3 px-4 text-right whitespace-nowrap">
                    <button
                      type="button"
                      onClick={() => {
                        onSelectModel(m.id);
                        onNavigate('explainability');
                      }}
                      className="text-blue-600 dark:text-blue-400 hover:underline font-medium mr-3 cursor-pointer"
                    >
                      SHAP
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        onSelectModel(m.id);
                        onNavigate('predictions');
                      }}
                      className="text-violet-700 dark:text-violet-400 hover:underline font-medium cursor-pointer"
                    >
                      Predict
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Visual Comparison + Confusion Matrix */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <section
          className={`${
            isClf ? 'lg:col-span-7' : 'lg:col-span-12'
          } bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-6`}
        >
          <h3 className="font-display text-base font-semibold text-slate-900 dark:text-white mb-4">
            Evaluation Metric Comparison (%)
          </h3>
          <ResponsiveContainer width="100%" height={270}>
            <BarChart data={chartData} margin={{ top: 8, right: 12, left: -12, bottom: 8 }}>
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
              <Legend wrapperStyle={{ fontSize: '12px' }} />
              {isClf ? (
                <>
                  <Bar dataKey="F1" fill="#2563EB" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="ROC_AUC" name="ROC-AUC" fill="#6D28D9" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="Precision" fill="#0EA5E9" radius={[4, 4, 0, 0]} />
                </>
              ) : (
                <>
                  <Bar dataKey="R2" name="R² (%)" fill="#2563EB" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="Composite" name="Composite (%)" fill="#6D28D9" radius={[4, 4, 0, 0]} />
                </>
              )}
            </BarChart>
          </ResponsiveContainer>
        </section>

        {isClf && bestModel && (
          <section className="lg:col-span-5 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-6">
            <h3 className="font-display text-base font-semibold text-slate-900 dark:text-white">
              Confusion Matrix ({bestModel.algorithmName})
            </h3>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5 mb-4">
              Rows = actual class · Columns = predicted class
            </p>
            {(() => {
              const cm = (bestModel.metrics as ClassificationMetrics).confusionMatrix;
              const maxVal = Math.max(1, ...cm.matrix.flat());
              return (
                <div className="overflow-x-auto">
                  <table className="w-full border-collapse text-xs">
                    <thead>
                      <tr>
                        <th className="p-2 text-left text-slate-400">Actual \ Pred</th>
                        {cm.labels.map((lbl) => (
                          <th key={lbl} className="p-2 text-center font-medium text-slate-700 dark:text-slate-200">
                            {lbl}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {cm.matrix.map((row, rIdx) => (
                        <tr key={rIdx}>
                          <td className="p-2 font-medium text-slate-700 dark:text-slate-200">
                            {cm.labels[rIdx]}
                          </td>
                          {row.map((cell, cIdx) => {
                            const alpha = 0.08 + (cell / maxVal) * 0.65;
                            const bg =
                              rIdx === cIdx
                                ? `rgba(37, 99, 235, ${alpha})`
                                : `rgba(109, 40, 217, ${alpha * 0.7})`;
                            return (
                              <td
                                key={cIdx}
                                style={{ backgroundColor: bg }}
                                className="p-3 text-center font-mono tabular-nums font-semibold text-slate-900 dark:text-white border border-white dark:border-slate-900"
                              >
                                {cell}
                              </td>
                            );
                          })}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              );
            })()}
          </section>
        )}
      </div>

      {/* Optuna Hyperparameter Optimization Section */}
      <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-6 space-y-5">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div>
            <h3 className="font-display text-base font-semibold text-slate-900 dark:text-white flex items-center gap-2">
              <Sparkles className="w-4 h-4 text-violet-600 dark:text-violet-400" />
              Optuna Hyperparameter Optimization
            </h3>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
              TPE Bayesian-guided search over training cross-validation folds (held-out test set remains untouched during tuning).
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <select
              value={effectiveTuneAlgo}
              onChange={(e) => setTuneAlgoId(e.target.value)}
              className="h-9 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-3 text-xs text-slate-900 dark:text-white"
            >
              {experiment.models
                .filter((m) => !m.isOptimized)
                .map((m) => (
                  <option key={m.id} value={m.algorithmId}>
                    {m.algorithmName}
                  </option>
                ))}
            </select>

            <select
              value={nTrials}
              onChange={(e) => setNTrials(Number(e.target.value))}
              className="h-9 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-3 text-xs text-slate-900 dark:text-white"
            >
              {[8, 12, 16, 20, 25].map((t) => (
                <option key={t} value={t}>
                  {t} Trials
                </option>
              ))}
            </select>

            <button
              type="button"
              disabled={optimizing}
              onClick={handleRunOptuna}
              className="h-9 px-4 rounded-lg bg-violet-700 hover:bg-violet-800 disabled:opacity-50 text-white text-xs font-medium whitespace-nowrap cursor-pointer"
            >
              {optimizing ? 'Optimizing...' : 'Tune Selected Model'}
            </button>
          </div>
        </div>

        {optError && (
          <div className="text-xs text-rose-600 dark:text-rose-400">{optError}</div>
        )}

        {opt && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 pt-4 border-t border-slate-200 dark:border-slate-800">
            <div className="lg:col-span-5 space-y-4">
              <div className="grid grid-cols-2 gap-3">
                <div className="p-3.5 rounded-lg bg-slate-50 dark:bg-slate-950/50 border border-slate-200 dark:border-slate-800">
                  <div className="text-xs text-slate-500 dark:text-slate-400">Baseline CV Score</div>
                  <div className="mt-1 font-mono text-lg font-bold tabular-nums text-slate-800 dark:text-slate-200">
                    {opt.baselineCvScore.toFixed(4)}
                  </div>
                </div>
                <div className="p-3.5 rounded-lg bg-violet-50/60 dark:bg-violet-950/30 border border-violet-200 dark:border-violet-900">
                  <div className="text-xs text-violet-700 dark:text-violet-300">Tuned CV Score</div>
                  <div className="mt-1 font-mono text-lg font-bold tabular-nums text-violet-700 dark:text-violet-300">
                    {opt.optimizedCvScore.toFixed(4)}
                  </div>
                </div>
              </div>

              <div>
                <div className="text-xs font-medium text-slate-700 dark:text-slate-300 mb-2">
                  Best Hyperparameters ({opt.algorithmName})
                </div>
                <div className="rounded-lg border border-slate-200 dark:border-slate-800 divide-y divide-slate-200 dark:divide-slate-800 text-xs">
                  {Object.entries(opt.bestParams).map(([k, v]) => (
                    <div key={k} className="flex items-center justify-between px-3 py-2">
                      <span className="font-mono text-slate-600 dark:text-slate-400">{k}</span>
                      <span className="font-mono font-semibold text-slate-900 dark:text-white tabular-nums">
                        {String(v)}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            <div className="lg:col-span-7">
              <div className="text-xs font-medium text-slate-700 dark:text-slate-300 mb-2">
                Optimization Convergence ({opt.nTrials} Trials)
              </div>
              <ResponsiveContainer width="100%" height={220}>
                <LineChart data={opt.trials} margin={{ top: 8, right: 12, left: -12, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="trialNumber" tick={{ fontSize: 11, fill: '#64748b' }} />
                  <YAxis tick={{ fontSize: 11, fill: '#64748b' }} domain={['auto', 'auto']} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0f172a',
                      border: 'none',
                      borderRadius: '8px',
                      color: '#f8fafc',
                      fontSize: '12px',
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: '11px' }} />
                  <Line
                    type="monotone"
                    dataKey="cvScore"
                    name="Trial CV Score"
                    stroke="#94a3b8"
                    strokeWidth={1.5}
                    dot={{ r: 3 }}
                  />
                  <Line
                    type="monotone"
                    dataKey="bestSoFar"
                    name="Best Objective"
                    stroke="#6D28D9"
                    strokeWidth={2.5}
                    dot={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
