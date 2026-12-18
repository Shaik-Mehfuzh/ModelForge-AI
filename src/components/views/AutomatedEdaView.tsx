import { useEffect, useState } from 'react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  ScatterChart,
  Scatter,
  ZAxis,
} from 'recharts';
import { DatasetDetail, EdaReport } from '../../types/automl';
import { api } from '../../lib/api';

interface AutomatedEdaViewProps {
  dataset: DatasetDetail | null;
}

export function AutomatedEdaView({ dataset }: AutomatedEdaViewProps) {
  const [eda, setEda] = useState<EdaReport | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [selectedHistCol, setSelectedHistCol] = useState('');
  const [selectedTargetCol, setSelectedTargetCol] = useState('');
  const [selectedScatterIdx, setSelectedScatterIdx] = useState(0);

  useEffect(() => {
    if (!dataset) return;
    let cancelled = false;
    setLoading(true);
    setError('');
    api
      .getEda(dataset.id)
      .then((res) => {
        if (cancelled) return;
        setEda(res.eda);
        setSelectedHistCol(res.eda.histograms[0]?.column ?? '');
        const keys = Object.keys(res.eda.targetDistributions);
        setSelectedTargetCol(keys[keys.length - 1] ?? '');
        setSelectedScatterIdx(0);
      })
      .catch((e) => {
        if (!cancelled) setError(e instanceof Error ? e.message : 'Failed to load EDA.');
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [dataset?.id]);

  if (!dataset) {
    return (
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-10 text-center text-sm text-slate-500">
        Select or upload a dataset first to generate automated exploratory data analysis.
      </div>
    );
  }

  if (loading) {
    return (
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {[1, 2, 3, 4].map((k) => (
          <div
            key={k}
            className="h-72 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 animate-pulse p-6"
          />
        ))}
      </div>
    );
  }

  if (error || !eda) {
    return (
      <div className="bg-white dark:bg-slate-900 border border-rose-200 dark:border-rose-900 rounded-xl p-6 text-sm text-rose-600 dark:text-rose-400">
        {error || 'No EDA report available.'}
      </div>
    );
  }

  const activeHistogram =
    eda.histograms.find((h) => h.column === selectedHistCol) ?? eda.histograms[0];
  const targetDist = eda.targetDistributions[selectedTargetCol];
  const activeScatter = eda.scatterPairs[selectedScatterIdx];

  const corrColor = (val: number) => {
    const abs = Math.min(1, Math.abs(val));
    if (val >= 0) {
      return `rgba(37, 99, 235, ${0.1 + abs * 0.78})`;
    }
    return `rgba(109, 40, 217, ${0.1 + abs * 0.78})`;
  };

  return (
    <div className="space-y-6">
      {/* Numerical Summary Statistics */}
      <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between">
          <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
            Numerical Summary Statistics
          </h2>
          <span className="text-xs text-slate-500 dark:text-slate-400">
            {eda.numericalStats.length} numerical features
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 dark:border-slate-800 bg-slate-50/80 dark:bg-slate-950/40 text-slate-500 dark:text-slate-400">
                <th className="py-2.5 px-4">Feature</th>
                <th className="py-2.5 px-3 text-right">Mean</th>
                <th className="py-2.5 px-3 text-right">Std Dev</th>
                <th className="py-2.5 px-3 text-right">Min</th>
                <th className="py-2.5 px-3 text-right">25%</th>
                <th className="py-2.5 px-3 text-right">Median</th>
                <th className="py-2.5 px-3 text-right">75%</th>
                <th className="py-2.5 px-3 text-right">Max</th>
                <th className="py-2.5 px-4 text-right">Skew</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
              {eda.numericalStats.map((col) => (
                <tr key={col.name} className="hover:bg-slate-50 dark:hover:bg-slate-800/40">
                  <td className="py-2.5 px-4 font-medium text-slate-900 dark:text-white">
                    {col.name}
                  </td>
                  <td className="py-2.5 px-3 text-right font-mono tabular-nums">{col.mean?.toFixed(2)}</td>
                  <td className="py-2.5 px-3 text-right font-mono tabular-nums">{col.std?.toFixed(2)}</td>
                  <td className="py-2.5 px-3 text-right font-mono tabular-nums">{col.min?.toFixed(2)}</td>
                  <td className="py-2.5 px-3 text-right font-mono tabular-nums">{col.q25?.toFixed(2)}</td>
                  <td className="py-2.5 px-3 text-right font-mono tabular-nums">{col.median?.toFixed(2)}</td>
                  <td className="py-2.5 px-3 text-right font-mono tabular-nums">{col.q75?.toFixed(2)}</td>
                  <td className="py-2.5 px-3 text-right font-mono tabular-nums">{col.max?.toFixed(2)}</td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums">{col.skewness?.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Interactive Feature Distribution + Target Distribution */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-6">
          <div className="flex items-center justify-between gap-3 mb-4">
            <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
              Feature Histogram
            </h2>
            <select
              value={selectedHistCol}
              onChange={(e) => setSelectedHistCol(e.target.value)}
              className="h-8 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-2.5 text-xs text-slate-800 dark:text-slate-100"
            >
              {eda.histograms.map((h) => (
                <option key={h.column} value={h.column}>
                  {h.column}
                </option>
              ))}
            </select>
          </div>
          {activeHistogram && activeHistogram.bins.length > 0 ? (
            <ResponsiveContainer width="100%" height={250}>
              <BarChart data={activeHistogram.bins} margin={{ top: 8, right: 8, left: -16, bottom: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                <XAxis
                  dataKey="label"
                  tick={{ fontSize: 10, fill: '#64748b' }}
                  angle={-25}
                  textAnchor="end"
                  height={48}
                />
                <YAxis tick={{ fontSize: 11, fill: '#64748b' }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0f172a',
                    border: 'none',
                    borderRadius: '8px',
                    color: '#f8fafc',
                    fontSize: '12px',
                  }}
                />
                <Bar dataKey="count" name="Frequency" fill="#2563EB" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          ) : (
            <p className="text-sm text-slate-500 py-12 text-center">No numerical histogram available.</p>
          )}
        </section>

        <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-6">
          <div className="flex items-center justify-between gap-3 mb-4">
            <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
              Target / Column Distribution
            </h2>
            <select
              value={selectedTargetCol}
              onChange={(e) => setSelectedTargetCol(e.target.value)}
              className="h-8 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-2.5 text-xs text-slate-800 dark:text-slate-100"
            >
              {Object.keys(eda.targetDistributions).map((col) => (
                <option key={col} value={col}>
                  {col}
                </option>
              ))}
            </select>
          </div>
          {targetDist?.classes ? (
            <ResponsiveContainer width="100%" height={250}>
              <BarChart data={targetDist.classes} margin={{ top: 8, right: 8, left: -16, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                <XAxis dataKey="label" tick={{ fontSize: 11, fill: '#64748b' }} />
                <YAxis tick={{ fontSize: 11, fill: '#64748b' }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0f172a',
                    border: 'none',
                    borderRadius: '8px',
                    color: '#f8fafc',
                    fontSize: '12px',
                  }}
                />
                <Bar dataKey="count" name="Rows" fill="#6D28D9" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          ) : targetDist?.bins ? (
            <ResponsiveContainer width="100%" height={250}>
              <BarChart data={targetDist.bins} margin={{ top: 8, right: 8, left: -16, bottom: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                <XAxis
                  dataKey="label"
                  tick={{ fontSize: 10, fill: '#64748b' }}
                  angle={-25}
                  textAnchor="end"
                  height={48}
                />
                <YAxis tick={{ fontSize: 11, fill: '#64748b' }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0f172a',
                    border: 'none',
                    borderRadius: '8px',
                    color: '#f8fafc',
                    fontSize: '12px',
                  }}
                />
                <Bar dataKey="count" name="Rows" fill="#6D28D9" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          ) : null}
        </section>
      </div>

      {/* Correlation Heatmap & Scatter Plot */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-6">
          <div className="flex items-center justify-between mb-4">
            <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
              Pearson Correlation Heatmap
            </h2>
            <span className="text-xs text-slate-500 dark:text-slate-400">
              Blue = positive · Violet = negative
            </span>
          </div>
          {eda.correlationMatrix.columns.length > 0 ? (
            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-xs">
                <thead>
                  <tr>
                    <th className="p-1.5 text-left text-slate-500 font-medium"></th>
                    {eda.correlationMatrix.columns.map((c) => (
                      <th
                        key={c}
                        className="p-1.5 text-center font-medium text-slate-600 dark:text-slate-300 truncate max-w-[80px]"
                        title={c}
                      >
                        {c.slice(0, 9)}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {eda.correlationMatrix.columns.map((rowCol, i) => (
                    <tr key={rowCol}>
                      <td className="p-1.5 font-medium text-slate-700 dark:text-slate-300 whitespace-nowrap">
                        {rowCol.slice(0, 12)}
                      </td>
                      {eda.correlationMatrix.values[i].map((val, j) => (
                        <td
                          key={j}
                          style={{ backgroundColor: corrColor(val) }}
                          className="p-2 text-center font-mono tabular-nums text-slate-900 dark:text-white border border-white/40 dark:border-slate-900/40"
                        >
                          {val.toFixed(2)}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="text-sm text-slate-500 py-8 text-center">Not enough numerical columns.</p>
          )}
        </section>

        <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-6">
          <div className="flex items-center justify-between gap-3 mb-4">
            <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
              Feature Scatter Plot
            </h2>
            {eda.scatterPairs.length > 0 && (
              <select
                value={selectedScatterIdx}
                onChange={(e) => setSelectedScatterIdx(Number(e.target.value))}
                className="h-8 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-2.5 text-xs text-slate-800 dark:text-slate-100"
              >
                {eda.scatterPairs.map((pair, idx) => (
                  <option key={idx} value={idx}>
                    {pair.xCol} vs {pair.yCol} (r = {pair.correlation})
                  </option>
                ))}
              </select>
            )}
          </div>
          {activeScatter ? (
            <ResponsiveContainer width="100%" height={260}>
              <ScatterChart margin={{ top: 10, right: 12, left: -12, bottom: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  type="number"
                  dataKey="x"
                  name={activeScatter.xCol}
                  tick={{ fontSize: 11, fill: '#64748b' }}
                />
                <YAxis
                  type="number"
                  dataKey="y"
                  name={activeScatter.yCol}
                  tick={{ fontSize: 11, fill: '#64748b' }}
                />
                <ZAxis range={[36, 36]} />
                <Tooltip
                  cursor={{ strokeDasharray: '3 3' }}
                  contentStyle={{
                    backgroundColor: '#0f172a',
                    border: 'none',
                    borderRadius: '8px',
                    color: '#f8fafc',
                    fontSize: '12px',
                  }}
                />
                <Scatter
                  name={`${activeScatter.xCol} vs ${activeScatter.yCol}`}
                  data={activeScatter.points}
                  fill="#2563EB"
                  fillOpacity={0.7}
                />
              </ScatterChart>
            </ResponsiveContainer>
          ) : (
            <p className="text-sm text-slate-500 py-12 text-center">No numeric scatter pairs available.</p>
          )}
        </section>
      </div>

      {/* Box Plot Quartiles & Missing Values */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-6">
          <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white mb-4">
            Box Plot Quartile &amp; Outlier Ranges
          </h2>
          <div className="space-y-4">
            {eda.boxPlots.map((bp) => {
              const span = bp.max - bp.min || 1;
              const q25Pct = ((bp.q25 - bp.min) / span) * 100;
              const q75Pct = ((bp.q75 - bp.min) / span) * 100;
              const medPct = ((bp.median - bp.min) / span) * 100;
              return (
                <div key={bp.column} className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-slate-800 dark:text-slate-200">
                      {bp.column}
                    </span>
                    <span className="font-mono tabular-nums text-slate-500 dark:text-slate-400">
                      Q1 {bp.q25} · Med {bp.median} · Q3 {bp.q75} · Outliers: {bp.outliers.length}
                    </span>
                  </div>
                  <div className="relative h-5 bg-slate-100 dark:bg-slate-800 rounded-md overflow-hidden">
                    <div
                      className="absolute top-2.5 h-0.5 bg-slate-400 dark:bg-slate-500 left-2 right-2"
                    />
                    <div
                      className="absolute top-1 bottom-1 bg-blue-500/30 border border-blue-600 rounded-xs"
                      style={{
                        left: `${Math.max(1, q25Pct)}%`,
                        width: `${Math.max(2, q75Pct - q25Pct)}%`,
                      }}
                    />
                    <div
                      className="absolute top-0.5 bottom-0.5 w-0.5 bg-violet-700 dark:bg-violet-400"
                      style={{ left: `${medPct}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </section>

        <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-6">
          <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white mb-4">
            Missing Value Profile by Column
          </h2>
          <ResponsiveContainer width="100%" height={240}>
            <BarChart
              data={eda.missingByColumn}
              layout="vertical"
              margin={{ top: 4, right: 16, left: 20, bottom: 4 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" horizontal={false} />
              <XAxis type="number" tick={{ fontSize: 11, fill: '#64748b' }} unit="%" />
              <YAxis
                type="category"
                dataKey="column"
                width={105}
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
              <Bar dataKey="missingPct" name="Missing %" fill="#D97706" radius={[0, 4, 4, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </section>
      </div>
    </div>
  );
}
