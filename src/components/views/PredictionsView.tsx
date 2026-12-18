import { useEffect, useRef, useState } from 'react';
import { Download, Play, Upload } from 'lucide-react';
import {
  DatasetDetail,
  ShapExplanation,
  TrainedModelSummary,
} from '../../types/automl';
import { api } from '../../lib/api';

interface PredictionsViewProps {
  models: TrainedModelSummary[];
  selectedModelId: string;
  onSelectModel: (id: string) => void;
  onPredictionCompleted: () => void;
}

export function PredictionsView({
  models,
  selectedModelId,
  onSelectModel,
  onPredictionCompleted,
}: PredictionsViewProps) {
  const model = models.find((m) => m.id === selectedModelId) ?? models[0] ?? null;
  const [sourceDataset, setSourceDataset] = useState<DatasetDetail | null>(null);
  const [formValues, setFormValues] = useState<Record<string, string>>({});
  const [singleResult, setSingleResult] = useState<{
    taskType: 'classification' | 'regression';
    prediction: string | number;
    confidence: number | null;
    classProbabilities: { label: string; probability: number }[];
    explanation: ShapExplanation;
  } | null>(null);
  const [batchResult, setBatchResult] = useState<{
    rowCount: number;
    preview: Record<string, string | number | boolean | null>[];
    csv: string;
  } | null>(null);
  const [predicting, setPredicting] = useState(false);
  const [batchLoading, setBatchLoading] = useState(false);
  const [error, setError] = useState('');
  const batchFileRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!model) return;
    let cancelled = false;
    setSingleResult(null);
    setBatchResult(null);
    setError('');
    api
      .getDataset(model.datasetId)
      .then((res) => {
        if (cancelled) return;
        setSourceDataset(res.dataset);
        const initial: Record<string, string> = {};
        const firstRow = res.dataset.previewRows[0] ?? {};
        for (const col of model.rawFeatureColumns) {
          const val = firstRow[col];
          initial[col] = val !== null && val !== undefined ? String(val) : '';
        }
        setFormValues(initial);
      })
      .catch(() => {
        if (!cancelled) setSourceDataset(null);
      });
    return () => {
      cancelled = true;
    };
  }, [model?.id]);

  if (!model) {
    return (
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-10 text-center text-sm text-slate-500">
        Train a model first to run single or batch CSV predictions.
      </div>
    );
  }

  const handlePredictSingle = async (e: React.FormEvent) => {
    e.preventDefault();
    setPredicting(true);
    setError('');
    try {
      const payload: Record<string, string | number | boolean | null> = {};
      for (const col of model.rawFeatureColumns) {
        const raw = (formValues[col] ?? '').trim();
        if (raw === '') payload[col] = null;
        else if (/^-?\d+(\.\d+)?$/.test(raw)) payload[col] = Number(raw);
        else payload[col] = raw;
      }
      const res = await api.predictSingle(model.id, payload);
      setSingleResult(res);
      onPredictionCompleted();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Prediction failed.');
    } finally {
      setPredicting(false);
    }
  };

  const handleBatchUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setBatchLoading(true);
    setError('');
    try {
      const res = await api.predictBatchFile(model.id, file);
      setBatchResult(res);
      onPredictionCompleted();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Batch prediction failed.');
    } finally {
      setBatchLoading(false);
      e.target.value = '';
    }
  };

  const handleDownloadBatchCsv = () => {
    if (!batchResult) return;
    const blob = new Blob([batchResult.csv], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `predictions_${model.algorithmId}_${model.version}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const profileMap = new Map(
    (sourceDataset?.columnProfiles ?? []).map((p) => [p.name, p])
  );

  return (
    <div className="space-y-6">
      {/* Model Selector */}
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-5 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
            Inference &amp; Prediction Workspace
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
            Active model: {model.algorithmName} ({model.version}) · Target: {model.targetColumn}
          </p>
        </div>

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
      </div>

      {error && (
        <div className="rounded-lg border border-rose-200 dark:border-rose-900 bg-rose-50 dark:bg-rose-950/30 px-4 py-2.5 text-xs text-rose-700 dark:text-rose-300">
          {error}
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Single Prediction Form */}
        <section className="lg:col-span-6 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-6">
          <h3 className="font-display text-base font-semibold text-slate-900 dark:text-white mb-1">
            Single Record Inference
          </h3>
          <p className="text-xs text-slate-500 dark:text-slate-400 mb-4">
            Raw inputs pass through the saved preprocessing pipeline automatically.
          </p>

          <form onSubmit={handlePredictSingle} className="space-y-4">
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 max-h-[340px] overflow-y-auto pr-1">
              {model.rawFeatureColumns.map((col) => {
                const prof = profileMap.get(col);
                const isCat =
                  prof &&
                  prof.inferredType !== 'numerical' &&
                  (prof.topValues?.length ?? 0) > 0;
                return (
                  <div key={col}>
                    <label className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1 truncate">
                      {col}
                    </label>
                    {isCat ? (
                      <select
                        value={formValues[col] ?? ''}
                        onChange={(e) =>
                          setFormValues((prev) => ({ ...prev, [col]: e.target.value }))
                        }
                        className="w-full h-9 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-2.5 text-xs text-slate-900 dark:text-white"
                      >
                        {prof.topValues!.map((tv) => (
                          <option key={tv.value} value={tv.value}>
                            {tv.value}
                          </option>
                        ))}
                      </select>
                    ) : (
                      <input
                        type="text"
                        value={formValues[col] ?? ''}
                        onChange={(e) =>
                          setFormValues((prev) => ({ ...prev, [col]: e.target.value }))
                        }
                        placeholder={prof?.median !== undefined ? String(prof.median) : 'Value'}
                        className="w-full h-9 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-3 text-xs font-mono text-slate-900 dark:text-white"
                      />
                    )}
                  </div>
                );
              })}
            </div>

            <button
              type="submit"
              disabled={predicting}
              className="h-9 px-4 inline-flex items-center gap-2 rounded-lg bg-blue-600 hover:bg-blue-700 text-white text-xs font-medium cursor-pointer"
            >
              <Play className="w-3.5 h-3.5" />
              <span>{predicting ? 'Predicting...' : 'Generate Prediction'}</span>
            </button>
          </form>
        </section>

        {/* Single Result + Instant SHAP */}
        <section className="lg:col-span-6 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-6">
          <h3 className="font-display text-base font-semibold text-slate-900 dark:text-white mb-4">
            Prediction Output &amp; Reasoning
          </h3>

          {singleResult ? (
            <div className="space-y-5">
              <div className="p-4 rounded-xl bg-slate-50 dark:bg-slate-950/50 border border-slate-200 dark:border-slate-800 flex items-center justify-between gap-4">
                <div>
                  <div className="text-xs text-slate-500 dark:text-slate-400">
                    Predicted {model.targetColumn}
                  </div>
                  <div className="mt-1 font-display text-2xl font-bold text-blue-600 dark:text-blue-400 font-mono tabular-nums">
                    {String(singleResult.prediction)}
                  </div>
                </div>
                {singleResult.confidence !== null && (
                  <div className="text-right">
                    <div className="text-xs text-slate-500 dark:text-slate-400">
                      Confidence
                    </div>
                    <div className="mt-1 font-mono text-xl font-bold text-violet-700 dark:text-violet-400 tabular-nums">
                      {(singleResult.confidence * 100).toFixed(1)}%
                    </div>
                  </div>
                )}
              </div>

              {singleResult.classProbabilities.length > 0 && (
                <div className="space-y-2">
                  <div className="text-xs font-medium text-slate-700 dark:text-slate-300">
                    Class Probability Breakdown
                  </div>
                  {singleResult.classProbabilities.map((cp) => (
                    <div key={cp.label} className="space-y-1 text-xs">
                      <div className="flex justify-between font-mono tabular-nums">
                        <span>{cp.label}</span>
                        <span>{(cp.probability * 100).toFixed(1)}%</span>
                      </div>
                      <div className="h-2 rounded-full bg-slate-100 dark:bg-slate-800 overflow-hidden">
                        <div
                          className="h-full bg-blue-600 rounded-full"
                          style={{ width: `${Math.round(cp.probability * 100)}%` }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              )}

              <div className="space-y-2 pt-2 border-t border-slate-200 dark:border-slate-800">
                <div className="text-xs font-medium text-slate-700 dark:text-slate-300">
                  Top Feature Contributions (SHAP)
                </div>
                <ul className="space-y-1.5 text-xs text-slate-600 dark:text-slate-300">
                  {singleResult.explanation.narrative.map((line, i) => (
                    <li key={i} className="leading-relaxed">
                      · {line}
                    </li>
                  ))}
                </ul>
              </div>
            </div>
          ) : (
            <div className="py-16 text-center text-xs text-slate-500 dark:text-slate-400">
              Submit feature values on the left to compute a prediction and SHAP attribution.
            </div>
          )}
        </section>
      </div>

      {/* Batch CSV Prediction */}
      <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h3 className="font-display text-base font-semibold text-slate-900 dark:text-white">
              Batch CSV Inference
            </h3>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
              Upload a CSV containing columns ({model.rawFeatureColumns.join(', ')}) to score multiple records and download results.
            </p>
          </div>

          <div className="flex items-center gap-3">
            <input
              ref={batchFileRef}
              type="file"
              accept=".csv"
              onChange={handleBatchUpload}
              className="hidden"
            />
            <button
              type="button"
              disabled={batchLoading}
              onClick={() => batchFileRef.current?.click()}
              className="h-9 px-4 inline-flex items-center gap-2 rounded-lg bg-violet-700 hover:bg-violet-800 text-white text-xs font-medium cursor-pointer"
            >
              <Upload className="w-3.5 h-3.5" />
              <span>{batchLoading ? 'Scoring CSV...' : 'Upload Batch CSV'}</span>
            </button>
            {batchResult && (
              <button
                type="button"
                onClick={handleDownloadBatchCsv}
                className="h-9 px-4 inline-flex items-center gap-2 rounded-lg border border-slate-200 dark:border-slate-700 hover:bg-slate-50 dark:hover:bg-slate-800 text-xs font-medium text-slate-800 dark:text-slate-100 cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" />
                <span>Download CSV ({batchResult.rowCount} rows)</span>
              </button>
            )}
          </div>
        </div>

        {batchResult && batchResult.preview.length > 0 && (
          <div className="overflow-x-auto border border-slate-200 dark:border-slate-800 rounded-lg">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/40 text-slate-500">
                  {Object.keys(batchResult.preview[0]).map((col) => (
                    <th key={col} className="py-2 px-3 whitespace-nowrap">
                      {col}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
                {batchResult.preview.slice(0, 15).map((row, idx) => (
                  <tr key={idx}>
                    {Object.entries(row).map(([k, v]) => (
                      <td
                        key={k}
                        className={`py-2 px-3 whitespace-nowrap font-mono tabular-nums ${
                          k.startsWith('predicted_') || k.startsWith('prediction_')
                            ? 'font-semibold text-blue-600 dark:text-blue-400'
                            : 'text-slate-700 dark:text-slate-300'
                        }`}
                      >
                        {v === null || v === undefined ? '' : String(v)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
