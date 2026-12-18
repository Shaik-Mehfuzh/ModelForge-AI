import { useState } from 'react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Cell,
  ReferenceLine,
} from 'recharts';
import { TrainedModelSummary } from '../../types/automl';

interface ExplainableAiViewProps {
  models: TrainedModelSummary[];
  selectedModelId: string;
  onSelectModel: (id: string) => void;
}

export function ExplainableAiView({
  models,
  selectedModelId,
  onSelectModel,
}: ExplainableAiViewProps) {
  const model = models.find((m) => m.id === selectedModelId) ?? models[0] ?? null;
  const [sampleIdx, setSampleIdx] = useState(0);

  if (!model) {
    return (
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-10 text-center text-sm text-slate-500">
        Train a model first to inspect SHAP feature importances and individual prediction breakdowns.
      </div>
    );
  }

  const topSummary = model.shapSummary.slice(0, 12);
  const sampleExp =
    model.sampleExplanations[sampleIdx] ?? model.sampleExplanations[0] ?? null;

  const waterfallData =
    sampleExp?.contributions.slice(0, 10).map((c) => ({
      feature: `${c.feature} (${c.inputValue})`,
      shapValue: c.shapValue,
    })) ?? [];

  return (
    <div className="space-y-6">
      {/* Header Selector */}
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-5 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
            SHAP Explainability Studio
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
            {model.algorithmName} ({model.version}) · {model.datasetName} · Target: {model.targetColumn}
          </p>
        </div>

        <select
          value={model.id}
          onChange={(e) => {
            onSelectModel(e.target.value);
            setSampleIdx(0);
          }}
          className="h-9 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-3 text-xs text-slate-900 dark:text-white"
        >
          {models.map((m) => (
            <option key={m.id} value={m.id}>
              {m.algorithmName} · {m.datasetName} ({m.version})
            </option>
          ))}
        </select>
      </div>

      {/* Global Feature Importance + Beeswarm Summary */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <section className="lg:col-span-6 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-6">
          <h3 className="font-display text-base font-semibold text-slate-900 dark:text-white mb-1">
            Global Feature Importance (Mean |SHAP|)
          </h3>
          <p className="text-xs text-slate-500 dark:text-slate-400 mb-4">
            Average magnitude of each transformed feature&apos;s impact on model output.
          </p>
          <ResponsiveContainer width="100%" height={290}>
            <BarChart
              data={topSummary}
              layout="vertical"
              margin={{ top: 4, right: 16, left: 28, bottom: 4 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" horizontal={false} />
              <XAxis type="number" tick={{ fontSize: 11, fill: '#64748b' }} />
              <YAxis
                type="category"
                dataKey="feature"
                width={125}
                tick={{ fontSize: 11, fill: '#64748b' }}
              />
              <Tooltip
                contentStyle={{
                  backgroundColor: '#0f172a',
                  border: 'none',
                  borderRadius: '8px',
                  color: '#f8fafc',
                  fontSize: '12px',
                }}
              />
              <Bar dataKey="meanAbsShap" name="Mean |SHAP|" fill="#2563EB" radius={[0, 4, 4, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </section>

        <section className="lg:col-span-6 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-6">
          <h3 className="font-display text-base font-semibold text-slate-900 dark:text-white mb-1">
            SHAP Summary Plot (Directional Impact)
          </h3>
          <p className="text-xs text-slate-500 dark:text-slate-400 mb-4">
            Horizontal spread shows SHAP impact across test samples (blue = low feature value, violet = high feature value).
          </p>

          <div className="space-y-3 max-h-[290px] overflow-y-auto pr-1">
            {(() => {
              const maxAbs = Math.max(
                0.01,
                ...topSummary.flatMap((s) => s.samples.map((p) => Math.abs(p.shapValue)))
              );
              return topSummary.slice(0, 9).map((feat) => (
                <div key={feat.feature} className="grid grid-cols-12 items-center gap-3 text-xs">
                  <div className="col-span-4 truncate font-medium text-slate-700 dark:text-slate-300" title={feat.feature}>
                    {feat.feature}
                  </div>
                  <div className="col-span-8 relative h-6 bg-slate-50 dark:bg-slate-950/60 rounded border border-slate-200 dark:border-slate-800">
                    <div className="absolute left-1/2 top-0 bottom-0 w-px bg-slate-300 dark:bg-slate-700" />
                    {feat.samples.map((pt, idx) => {
                      const leftPct = 50 + (pt.shapValue / maxAbs) * 44;
                      const isHigh = pt.normalizedValue >= 0.5;
                      return (
                        <span
                          key={idx}
                          title={`Value: ${pt.featureValue} | SHAP: ${pt.shapValue}`}
                          style={{
                            left: `${Math.max(4, Math.min(96, leftPct))}%`,
                            top: `${25 + ((idx * 17) % 50)}%`,
                          }}
                          className={`absolute -translate-x-1/2 -translate-y-1/2 w-2 h-2 rounded-full opacity-80 ${
                            isHigh ? 'bg-violet-600' : 'bg-blue-500'
                          }`}
                        />
                      );
                    })}
                  </div>
                </div>
              ));
            })()}
          </div>
        </section>
      </div>

      {/* Individual Prediction Explanation */}
      {sampleExp && (
        <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-6 space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div>
              <h3 className="font-display text-base font-semibold text-slate-900 dark:text-white">
                Individual Test Prediction Explanation
              </h3>
              <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5 font-mono tabular-nums">
                Baseline expectation: {sampleExp.baseValue.toFixed(4)} → Predicted output:{' '}
                {sampleExp.predictedLabel
                  ? `${sampleExp.predictedLabel} (${((sampleExp.probability ?? 0) * 100).toFixed(1)}% confidence)`
                  : sampleExp.predictedValue.toFixed(3)}
              </p>
            </div>

            <div className="flex items-center gap-2">
              <span className="text-xs text-slate-500 dark:text-slate-400">Sample Row:</span>
              <select
                value={sampleIdx}
                onChange={(e) => setSampleIdx(Number(e.target.value))}
                className="h-8 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-2.5 text-xs text-slate-900 dark:text-white"
              >
                {model.sampleExplanations.map((_, idx) => (
                  <option key={idx} value={idx}>
                    Held-out Sample #{idx + 1}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            <div className="lg:col-span-7">
              <ResponsiveContainer width="100%" height={260}>
                <BarChart
                  data={waterfallData}
                  layout="vertical"
                  margin={{ top: 4, right: 20, left: 40, bottom: 4 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" horizontal={false} />
                  <XAxis type="number" tick={{ fontSize: 11, fill: '#64748b' }} />
                  <YAxis
                    type="category"
                    dataKey="feature"
                    width={145}
                    tick={{ fontSize: 11, fill: '#64748b' }}
                  />
                  <ReferenceLine x={0} stroke="#94a3b8" />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0f172a',
                      border: 'none',
                      borderRadius: '8px',
                      color: '#f8fafc',
                      fontSize: '12px',
                    }}
                  />
                  <Bar dataKey="shapValue" name="SHAP Contribution" radius={[4, 4, 4, 4]}>
                    {waterfallData.map((entry, index) => (
                      <Cell
                        key={index}
                        fill={entry.shapValue >= 0 ? '#2563EB' : '#6D28D9'}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>

            <div className="lg:col-span-5 space-y-3">
              <h4 className="text-xs font-semibold text-slate-800 dark:text-slate-200">
                Plain-Language Decision Reasoning
              </h4>
              <ul className="space-y-2.5 text-xs text-slate-600 dark:text-slate-300">
                {sampleExp.narrative.map((line, i) => (
                  <li
                    key={i}
                    className="p-3 rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/40 leading-relaxed"
                  >
                    {line}
                  </li>
                ))}
              </ul>
            </div>
          </div>
        </section>
      )}
    </div>
  );
}
