import { useState } from 'react';
import { Play, Sparkles, Sliders } from 'lucide-react';
import {
  AlgorithmDefinition,
  DatasetDetail,
  ExperimentRecord,
  NavSection,
  PreprocessingConfig,
} from '../../types/automl';
import { api } from '../../lib/api';

interface ModelTrainingViewProps {
  dataset: DatasetDetail | null;
  algorithms: AlgorithmDefinition[];
  config: PreprocessingConfig;
  onChangeConfig: (next: PreprocessingConfig) => void;
  onExperimentCreated: (exp: ExperimentRecord) => void;
  onNavigate: (section: NavSection) => void;
}

export function ModelTrainingView({
  dataset,
  algorithms,
  config,
  onChangeConfig,
  onExperimentCreated,
  onNavigate,
}: ModelTrainingViewProps) {
  const [experimentName, setExperimentName] = useState('');
  const [selectionMode, setSelectionMode] = useState<'auto' | 'manual'>('auto');
  const [manualAlgos, setManualAlgos] = useState<string[]>([]);
  const [runOptuna, setRunOptuna] = useState(true);
  const [optunaTrials, setOptunaTrials] = useState(12);
  const [training, setTraining] = useState(false);
  const [error, setError] = useState('');

  if (!dataset) {
    return (
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-10 text-center text-sm text-slate-500">
        Upload or select a dataset first to train machine learning models.
      </div>
    );
  }

  const taskAlgos = algorithms.filter((a) => a.taskType === config.taskType);

  const handleTargetChange = async (target: string) => {
    const nextFeatures = dataset.columnProfiles
      .filter((c) => c.name !== target && c.suitableAsFeature)
      .map((c) => c.name);
    try {
      const res = await api.inferTask(dataset.id, target);
      onChangeConfig({
        ...config,
        targetColumn: target,
        taskType: res.taskType,
        selectedFeatures: nextFeatures,
      });
    } catch {
      onChangeConfig({
        ...config,
        targetColumn: target,
        selectedFeatures: nextFeatures,
      });
    }
  };

  const toggleAlgo = (id: string) => {
    setManualAlgos((prev) =>
      prev.includes(id) ? prev.filter((a) => a !== id) : [...prev, id]
    );
  };

  const handleTrain = async () => {
    setTraining(true);
    setError('');
    try {
      const chosen =
        selectionMode === 'auto'
          ? taskAlgos.map((a) => a.id)
          : manualAlgos.filter((id) => taskAlgos.some((a) => a.id === id));

      if (chosen.length === 0) {
        throw new Error('Select at least one algorithm or switch to Auto-Select.');
      }

      const res = await api.trainExperiment({
        datasetId: dataset.id,
        config,
        selectedAlgorithms: chosen,
        experimentName: experimentName.trim() || undefined,
        runOptuna,
        optunaTrials,
      });
      onExperimentCreated(res.experiment);
      onNavigate('comparison');
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Training failed.');
    } finally {
      setTraining(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left: Target & Validation Setup */}
        <section className="lg:col-span-5 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-6 space-y-5">
          <div>
            <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
              Experiment Configuration
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
              Dataset: {dataset.name} · {dataset.rows} rows · {config.selectedFeatures.length} features
            </p>
          </div>

          <div className="space-y-4">
            <div>
              <label className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1.5">
                Experiment Name
              </label>
              <input
                type="text"
                value={experimentName}
                onChange={(e) => setExperimentName(e.target.value)}
                placeholder={`${dataset.name} AutoML Run`}
                className="w-full h-9 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-3 text-xs text-slate-900 dark:text-white focus:outline-none focus:ring-2 focus:ring-blue-600"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1.5">
                Target Variable
              </label>
              <select
                value={config.targetColumn}
                onChange={(e) => handleTargetChange(e.target.value)}
                className="w-full h-9 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-3 text-xs text-slate-900 dark:text-white"
              >
                {dataset.columnProfiles.map((c) => (
                  <option key={c.name} value={c.name}>
                    {c.name} ({c.inferredType} · {c.uniqueCount} unique)
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1.5">
                Confirmed Problem Type
              </label>
              <div className="grid grid-cols-2 gap-2 p-1 rounded-lg bg-slate-100 dark:bg-slate-800">
                <button
                  type="button"
                  onClick={() => onChangeConfig({ ...config, taskType: 'classification' })}
                  className={`py-1.5 rounded-md text-xs font-medium transition-colors cursor-pointer ${
                    config.taskType === 'classification'
                      ? 'bg-white dark:bg-slate-900 text-slate-900 dark:text-white shadow-xs'
                      : 'text-slate-600 dark:text-slate-400'
                  }`}
                >
                  Classification
                </button>
                <button
                  type="button"
                  onClick={() => onChangeConfig({ ...config, taskType: 'regression' })}
                  className={`py-1.5 rounded-md text-xs font-medium transition-colors cursor-pointer ${
                    config.taskType === 'regression'
                      ? 'bg-white dark:bg-slate-900 text-slate-900 dark:text-white shadow-xs'
                      : 'text-slate-600 dark:text-slate-400'
                  }`}
                >
                  Regression
                </button>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1.5">
                  CV Folds
                </label>
                <select
                  value={config.cvFolds}
                  onChange={(e) =>
                    onChangeConfig({ ...config, cvFolds: Number(e.target.value) })
                  }
                  className="w-full h-9 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-3 text-xs text-slate-900 dark:text-white"
                >
                  {[3, 5, 7, 10].map((k) => (
                    <option key={k} value={k}>
                      {k}-Fold {config.stratified && config.taskType === 'classification' ? 'Stratified' : ''}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1.5">
                  Random Seed
                </label>
                <input
                  type="number"
                  value={config.randomSeed}
                  onChange={(e) =>
                    onChangeConfig({ ...config, randomSeed: Number(e.target.value) || 42 })
                  }
                  className="w-full h-9 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 px-3 text-xs font-mono text-slate-900 dark:text-white"
                />
              </div>
            </div>

            {/* Optuna HPO Switch */}
            <div className="pt-3 border-t border-slate-200 dark:border-slate-800 space-y-3">
              <label className="flex items-center justify-between gap-3 cursor-pointer">
                <span className="flex items-center gap-2 text-xs font-medium text-slate-800 dark:text-slate-200">
                  <Sparkles className="w-4 h-4 text-violet-600 dark:text-violet-400" />
                  Run Optuna Hyperparameter Tuning on Top Model
                </span>
                <input
                  type="checkbox"
                  checked={runOptuna}
                  onChange={(e) => setRunOptuna(e.target.checked)}
                  className="rounded border-slate-300 accent-violet-700"
                />
              </label>

              {runOptuna && (
                <div>
                  <div className="flex items-center justify-between text-xs text-slate-500 dark:text-slate-400 mb-1">
                    <span>Optimization Trials (TPE Search)</span>
                    <span className="font-mono tabular-nums">{optunaTrials} trials</span>
                  </div>
                  <input
                    type="range"
                    min={5}
                    max={25}
                    value={optunaTrials}
                    onChange={(e) => setOptunaTrials(Number(e.target.value))}
                    className="w-full accent-violet-700"
                  />
                </div>
              )}
            </div>
          </div>
        </section>

        {/* Right: Algorithm Selection */}
        <section className="lg:col-span-7 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-6 flex flex-col justify-between">
          <div>
            <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
              <div>
                <h2 className="font-display text-base font-semibold text-slate-900 dark:text-white">
                  Candidate Algorithms ({config.taskType})
                </h2>
                <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
                  Evaluate all {taskAlgos.length} models automatically or pick specific estimators.
                </p>
              </div>

              <div className="flex items-center gap-1 p-1 rounded-lg bg-slate-100 dark:bg-slate-800">
                <button
                  type="button"
                  onClick={() => setSelectionMode('auto')}
                  className={`px-3 py-1 rounded-md text-xs font-medium cursor-pointer ${
                    selectionMode === 'auto'
                      ? 'bg-white dark:bg-slate-900 text-slate-900 dark:text-white shadow-xs'
                      : 'text-slate-600 dark:text-slate-400'
                  }`}
                >
                  Auto-Select All
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setSelectionMode('manual');
                    if (manualAlgos.length === 0) {
                      setManualAlgos(taskAlgos.slice(0, 3).map((a) => a.id));
                    }
                  }}
                  className={`px-3 py-1 rounded-md text-xs font-medium cursor-pointer ${
                    selectionMode === 'manual'
                      ? 'bg-white dark:bg-slate-900 text-slate-900 dark:text-white shadow-xs'
                      : 'text-slate-600 dark:text-slate-400'
                  }`}
                >
                  Manual Select
                </button>
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              {taskAlgos.map((algo) => {
                const selected =
                  selectionMode === 'auto' || manualAlgos.includes(algo.id);
                return (
                  <button
                    key={algo.id}
                    type="button"
                    disabled={selectionMode === 'auto'}
                    onClick={() => toggleAlgo(algo.id)}
                    className={`text-left p-4 rounded-xl border transition-colors ${
                      selected
                        ? 'border-blue-500 bg-blue-50/50 dark:bg-blue-950/30 dark:border-blue-500/70'
                        : 'border-slate-200 dark:border-slate-800 hover:border-slate-300 dark:hover:border-slate-700'
                    } ${selectionMode === 'manual' ? 'cursor-pointer' : 'cursor-default'}`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-medium text-sm text-slate-900 dark:text-white">
                        {algo.name}
                      </span>
                      <span className="text-xs text-slate-500 dark:text-slate-400">
                        {algo.family}
                      </span>
                    </div>
                    <p className="mt-1.5 text-xs text-slate-600 dark:text-slate-400 leading-relaxed">
                      {algo.description}
                    </p>
                  </button>
                );
              })}
            </div>
          </div>

          {error && (
            <div className="mt-4 rounded-lg border border-rose-200 dark:border-rose-900 bg-rose-50 dark:bg-rose-950/30 px-4 py-2.5 text-xs text-rose-700 dark:text-rose-300">
              {error}
            </div>
          )}

          <div className="mt-6 pt-5 border-t border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-3">
            <button
              type="button"
              onClick={() => onNavigate('preprocessing')}
              className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-600 dark:text-slate-300 hover:text-slate-900 dark:hover:text-white cursor-pointer"
            >
              <Sliders className="w-3.5 h-3.5" />
              <span>Adjust Preprocessing Pipeline</span>
            </button>

            <button
              type="button"
              disabled={training}
              onClick={handleTrain}
              className="h-10 px-5 inline-flex items-center gap-2 rounded-lg bg-blue-600 hover:bg-blue-700 disabled:opacity-60 text-white text-sm font-medium transition-colors cursor-pointer"
            >
              <Play className="w-4 h-4" />
              <span>
                {training
                  ? 'Training & Cross-Validating...'
                  : 'Run AutoML Training'}
              </span>
            </button>
          </div>
        </section>
      </div>
    </div>
  );
}
