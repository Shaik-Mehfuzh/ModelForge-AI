import { useRef, useState } from 'react';
import { Trash2, Upload, AlertTriangle, CheckCircle2 } from 'lucide-react';
import {
  DatasetDetail,
  DatasetSummary,
  NavSection,
  SampleDatasetCatalogItem,
} from '../../types/automl';

interface DatasetExplorerViewProps {
  datasets: DatasetSummary[];
  activeDataset: DatasetDetail | null;
  sampleCatalog: SampleDatasetCatalogItem[];
  onSelectDataset: (id: string) => void;
  onUploadFile: (file: File, customName?: string) => Promise<void>;
  onLoadSample: (key: string) => Promise<void>;
  onDeleteDataset: (id: string) => Promise<void>;
  onNavigate: (section: NavSection) => void;
}

export function DatasetExplorerView({
  datasets,
  activeDataset,
  sampleCatalog,
  onSelectDataset,
  onUploadFile,
  onLoadSample,
  onDeleteDataset,
  onNavigate,
}: DatasetExplorerViewProps) {
  const fileRef = useRef<HTMLInputElement>(null);
  const [customName, setCustomName] = useState('');
  const [busy, setBusy] = useState(false);

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setBusy(true);
    try {
      await onUploadFile(file, customName.trim() || undefined);
      setCustomName('');
    } finally {
      setBusy(false);
      e.target.value = '';
    }
  };

  const formatBytes = (bytes: number) => {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  };

  return (
    <div className="space-y-6">
      {/* Upload & Catalog Bar */}
      <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-6">
        <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4">
          <div className="space-y-1">
            <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
              Upload CSV Dataset or Select Sample
            </h2>
            <p className="text-sm text-slate-600 dark:text-slate-400">
              Automatic schema inference, missingness audit, duplicate detection, and IQR outlier scanning.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <input
              type="text"
              value={customName}
              onChange={(e) => setCustomName(e.target.value)}
              placeholder="Optional dataset label"
              className="h-9 px-3 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 text-xs text-slate-900 dark:text-white focus:outline-none focus:ring-2 focus:ring-blue-600"
            />
            <input
              ref={fileRef}
              type="file"
              accept=".csv"
              onChange={handleUpload}
              className="hidden"
            />
            <button
              type="button"
              disabled={busy}
              onClick={() => fileRef.current?.click()}
              className="h-9 px-4 inline-flex items-center gap-2 rounded-lg bg-blue-600 hover:bg-blue-700 text-white text-xs font-medium transition-colors whitespace-nowrap cursor-pointer"
            >
              <Upload className="w-3.5 h-3.5" />
              <span>{busy ? 'Uploading...' : 'Upload CSV File'}</span>
            </button>
          </div>
        </div>

        <div className="mt-5 pt-4 border-t border-slate-200 dark:border-slate-800 flex flex-wrap items-center gap-2">
          <span className="text-xs font-medium text-slate-500 dark:text-slate-400 mr-1">
            Benchmark datasets:
          </span>
          {sampleCatalog.map((s) => (
            <button
              key={s.key}
              type="button"
              onClick={() => onLoadSample(s.key)}
              className="px-3 py-1.5 rounded-lg border border-slate-200 dark:border-slate-700 hover:border-blue-500 text-xs font-medium text-slate-700 dark:text-slate-200 transition-colors cursor-pointer"
            >
              + {s.name}
            </button>
          ))}
        </div>
      </section>

      {/* Stored Datasets Switcher */}
      <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between">
          <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-white">
            Stored Datasets ({datasets.length})
          </h2>
          {activeDataset && (
            <div className="flex items-center gap-3">
              <button
                type="button"
                onClick={() => onNavigate('eda')}
                className="text-xs font-medium text-blue-600 dark:text-blue-400 hover:underline cursor-pointer"
              >
                Open Automated EDA
              </button>
              <button
                type="button"
                onClick={() => onNavigate('training')}
                className="text-xs font-medium text-violet-700 dark:text-violet-400 hover:underline cursor-pointer"
              >
                Train Models
              </button>
            </div>
          )}
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead>
              <tr className="border-b border-slate-200 dark:border-slate-800 bg-slate-50/80 dark:bg-slate-950/40 text-xs font-medium text-slate-500 dark:text-slate-400">
                <th className="py-2.5 px-6">Dataset Name</th>
                <th className="py-2.5 px-4 text-right">Rows</th>
                <th className="py-2.5 px-4 text-right">Cols</th>
                <th className="py-2.5 px-4 text-right">Missing</th>
                <th className="py-2.5 px-4 text-right">Duplicates</th>
                <th className="py-2.5 px-4 text-right">Memory</th>
                <th className="py-2.5 px-4 text-right">Quality</th>
                <th className="py-2.5 px-6 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
              {datasets.map((ds) => {
                const isSelected = activeDataset?.id === ds.id;
                return (
                  <tr
                    key={ds.id}
                    className={
                      isSelected
                        ? 'bg-blue-50/60 dark:bg-blue-950/30'
                        : 'hover:bg-slate-50 dark:hover:bg-slate-800/40'
                    }
                  >
                    <td className="py-2.5 px-6">
                      <button
                        type="button"
                        onClick={() => onSelectDataset(ds.id)}
                        className="font-medium text-slate-900 dark:text-white hover:text-blue-600 dark:hover:text-blue-400 text-left cursor-pointer"
                      >
                        {ds.name}
                      </button>
                      <div className="text-xs text-slate-500 dark:text-slate-400">
                        {ds.filename}
                      </div>
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-700 dark:text-slate-300">
                      {ds.rows}
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-700 dark:text-slate-300">
                      {ds.columns}
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-700 dark:text-slate-300">
                      {ds.missingPct}%
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-700 dark:text-slate-300">
                      {ds.duplicateRows}
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-700 dark:text-slate-300">
                      {formatBytes(ds.memoryBytes)}
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums font-semibold text-slate-900 dark:text-white">
                      {ds.qualityScore}/100
                    </td>
                    <td className="py-2.5 px-6 text-right">
                      <div className="inline-flex items-center gap-3">
                        <button
                          type="button"
                          onClick={() => onSelectDataset(ds.id)}
                          className="text-xs font-medium text-blue-600 dark:text-blue-400 hover:underline cursor-pointer"
                        >
                          {isSelected ? 'Active' : 'Inspect'}
                        </button>
                        <button
                          type="button"
                          onClick={() => onDeleteDataset(ds.id)}
                          aria-label={`Delete ${ds.name}`}
                          className="text-slate-400 hover:text-rose-600 dark:hover:text-rose-400 cursor-pointer"
                        >
                          <Trash2 className="w-4 h-4" />
                        </button>
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {activeDataset && (
        <>
          {/* Data Quality Report */}
          <section className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            <div className="lg:col-span-5 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-6">
              <div className="flex items-center justify-between">
                <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
                  Data Quality Audit
                </h2>
                <span className="font-mono text-lg font-bold text-blue-600 dark:text-blue-400 tabular-nums">
                  {activeDataset.qualityReport.overallScore} / 100
                </span>
              </div>

              <dl className="mt-4 grid grid-cols-2 gap-4 text-sm">
                <div>
                  <dt className="text-xs text-slate-500 dark:text-slate-400">Numerical Columns</dt>
                  <dd className="font-mono font-semibold text-slate-900 dark:text-white tabular-nums">
                    {activeDataset.qualityReport.numericalColumns}
                  </dd>
                </div>
                <div>
                  <dt className="text-xs text-slate-500 dark:text-slate-400">Categorical Columns</dt>
                  <dd className="font-mono font-semibold text-slate-900 dark:text-white tabular-nums">
                    {activeDataset.qualityReport.categoricalColumns}
                  </dd>
                </div>
                <div>
                  <dt className="text-xs text-slate-500 dark:text-slate-400">Missing Cells</dt>
                  <dd className="font-mono font-semibold text-slate-900 dark:text-white tabular-nums">
                    {activeDataset.qualityReport.missingCells} ({activeDataset.qualityReport.missingPct}%)
                  </dd>
                </div>
                <div>
                  <dt className="text-xs text-slate-500 dark:text-slate-400">IQR Outliers</dt>
                  <dd className="font-mono font-semibold text-slate-900 dark:text-white tabular-nums">
                    {activeDataset.qualityReport.totalOutliers}
                  </dd>
                </div>
              </dl>

              <div className="mt-5 pt-4 border-t border-slate-200 dark:border-slate-800 space-y-2">
                {activeDataset.qualityReport.warnings.map((w, i) => (
                  <div key={i} className="flex items-start gap-2 text-xs text-amber-700 dark:text-amber-400">
                    <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
                    <span>{w}</span>
                  </div>
                ))}
                {activeDataset.qualityReport.recommendations.map((r, i) => (
                  <div key={i} className="flex items-start gap-2 text-xs text-emerald-700 dark:text-emerald-400">
                    <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5" />
                    <span>{r}</span>
                  </div>
                ))}
              </div>
            </div>

            {/* Column Profiles */}
            <div className="lg:col-span-7 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl overflow-hidden">
              <div className="px-6 py-4 border-b border-slate-200 dark:border-slate-800">
                <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
                  Column Schema &amp; Outlier Profile
                </h2>
              </div>
              <div className="overflow-x-auto max-h-[340px]">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 dark:border-slate-800 bg-slate-50/80 dark:bg-slate-950/40 text-slate-500 dark:text-slate-400">
                      <th className="py-2.5 px-4">Column</th>
                      <th className="py-2.5 px-3">Type</th>
                      <th className="py-2.5 px-3 text-right">Unique</th>
                      <th className="py-2.5 px-3 text-right">Missing</th>
                      <th className="py-2.5 px-3 text-right">Outliers</th>
                      <th className="py-2.5 px-4">Notes</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
                    {activeDataset.columnProfiles.map((col) => (
                      <tr key={col.name}>
                        <td className="py-2 px-4 font-medium text-slate-900 dark:text-white">
                          {col.name}
                        </td>
                        <td className="py-2 px-3 capitalize text-slate-600 dark:text-slate-300">
                          {col.inferredType}
                        </td>
                        <td className="py-2 px-3 text-right font-mono tabular-nums text-slate-700 dark:text-slate-300">
                          {col.uniqueCount}
                        </td>
                        <td className="py-2 px-3 text-right font-mono tabular-nums text-slate-700 dark:text-slate-300">
                          {col.missingCount} ({col.missingPct}%)
                        </td>
                        <td className="py-2 px-3 text-right font-mono tabular-nums text-slate-700 dark:text-slate-300">
                          {col.outlierCount}
                        </td>
                        <td className="py-2 px-4 text-slate-500 dark:text-slate-400">
                          {col.warning || (col.suitableAsFeature ? 'Ready' : 'Excluded')}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </section>

          {/* First 20 Records Preview */}
          <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl overflow-hidden">
            <div className="px-6 py-4 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between">
              <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
                Data Preview (First {activeDataset.previewRows.length} Records)
              </h2>
              <span className="text-xs text-slate-500 dark:text-slate-400 font-mono tabular-nums">
                {activeDataset.rows} total rows · {activeDataset.columns} columns
              </span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 dark:border-slate-800 bg-slate-50/80 dark:bg-slate-950/40 text-slate-500 dark:text-slate-400">
                    <th className="py-2.5 px-3 font-mono">#</th>
                    {activeDataset.columnProfiles.map((col) => (
                      <th key={col.name} className="py-2.5 px-3 whitespace-nowrap">
                        {col.name}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
                  {activeDataset.previewRows.map((row, idx) => (
                    <tr key={idx} className="hover:bg-slate-50 dark:hover:bg-slate-800/40">
                      <td className="py-2 px-3 font-mono tabular-nums text-slate-400">
                        {idx + 1}
                      </td>
                      {activeDataset.columnProfiles.map((col) => {
                        const val = row[col.name];
                        return (
                          <td
                            key={col.name}
                            className={`py-2 px-3 whitespace-nowrap font-mono tabular-nums ${
                              val === null || val === undefined
                                ? 'text-amber-600 dark:text-amber-400 italic'
                                : 'text-slate-700 dark:text-slate-200'
                            }`}
                          >
                            {val === null || val === undefined ? 'NULL' : String(val)}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </div>
  );
}
