import { useCallback, useEffect, useRef, useState } from 'react';
import { Sidebar } from './components/Sidebar';
import { TopBar } from './components/TopBar';
import { OverviewView } from './components/views/OverviewView';
import { DatasetExplorerView } from './components/views/DatasetExplorerView';
import { AutomatedEdaView } from './components/views/AutomatedEdaView';
import { PreprocessingView } from './components/views/PreprocessingView';
import { ModelTrainingView } from './components/views/ModelTrainingView';
import { ModelComparisonView } from './components/views/ModelComparisonView';
import { ExplainableAiView } from './components/views/ExplainableAiView';
import { PredictionsView } from './components/views/PredictionsView';
import { ModelRegistryView } from './components/views/ModelRegistryView';
import { ReportsView } from './components/views/ReportsView';
import { SettingsView } from './components/views/SettingsView';
import { api } from './lib/api';
import {
  AppSettings,
  DatasetDetail,
  ExperimentRecord,
  NavSection,
  OverviewPayload,
  PreprocessingConfig,
  TrainedModelSummary,
} from './types/automl';

function buildDefaultConfig(dataset: DatasetDetail, settings: AppSettings): PreprocessingConfig {
  const profiles = dataset.columnProfiles;
  const targetCol = profiles[profiles.length - 1]?.name ?? '';
  const targetProf = profiles.find((p) => p.name === targetCol);
  const isLikelyClass =
    targetProf &&
    (targetProf.inferredType !== 'numerical' ||
      (targetProf.uniqueCount <= 12 &&
        Number.isInteger(targetProf.min ?? 0) &&
        Number.isInteger(targetProf.max ?? 0)));

  return {
    targetColumn: targetCol,
    taskType: isLikelyClass ? 'classification' : 'regression',
    selectedFeatures: profiles
      .filter((c) => c.name !== targetCol && c.suitableAsFeature)
      .map((c) => c.name),
    dropDuplicates: true,
    numericalImputation: 'median',
    categoricalImputation: 'most_frequent',
    encoding: 'onehot',
    scaling: 'standard',
    featureSelection: 'all',
    topKFeatures: 8,
    testSize: settings.defaultTestSize,
    cvFolds: settings.defaultCvFolds,
    stratified: true,
    handleImbalance: true,
    randomSeed: settings.defaultSeed,
  };
}

export default function App() {
  const [activeSection, setActiveSection] = useState<NavSection>('overview');
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [darkMode, setDarkMode] = useState<boolean>(() => {
    return typeof window !== 'undefined' && localStorage.getItem('mf_theme') === 'dark';
  });

  const [overview, setOverview] = useState<OverviewPayload | null>(null);
  const [activeDatasetId, setActiveDatasetId] = useState('');
  const [activeDataset, setActiveDataset] = useState<DatasetDetail | null>(null);
  const [experiments, setExperiments] = useState<ExperimentRecord[]>([]);
  const [activeExperimentId, setActiveExperimentId] = useState('');
  const [models, setModels] = useState<TrainedModelSummary[]>([]);
  const [selectedModelId, setSelectedModelId] = useState('');
  const [pipelineConfig, setPipelineConfig] = useState<PreprocessingConfig | null>(null);
  const [toast, setToast] = useState<{ type: 'ok' | 'err'; text: string } | null>(null);

  const globalUploadRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    const root = document.documentElement;
    if (darkMode) root.classList.add('dark');
    else root.classList.remove('dark');
    localStorage.setItem('mf_theme', darkMode ? 'dark' : 'light');
  }, [darkMode]);

  const showToast = useCallback((type: 'ok' | 'err', text: string) => {
    setToast({ type, text });
    setTimeout(() => setToast(null), 4500);
  }, []);

  const refreshWorkspace = useCallback(async (preferDatasetId?: string) => {
    const [ov, expsRes, modelsRes] = await Promise.all([
      api.getOverview(),
      api.listExperiments(),
      api.listModels(),
    ]);
    setOverview(ov);
    setExperiments(expsRes.experiments);
    setModels(modelsRes.models);

    const dsId = preferDatasetId || activeDatasetId || ov.datasets[0]?.id || '';
    if (dsId) {
      setActiveDatasetId(dsId);
      const dsRes = await api.getDataset(dsId);
      setActiveDataset(dsRes.dataset);
      setPipelineConfig((prev) =>
        prev && preferDatasetId === undefined && activeDataset?.id === dsId
          ? prev
          : buildDefaultConfig(dsRes.dataset, ov.settings)
      );
    } else {
      setActiveDataset(null);
    }

    if (expsRes.experiments.length > 0 && !activeExperimentId) {
      setActiveExperimentId(expsRes.experiments[0].id);
    }
    if (modelsRes.models.length > 0 && !selectedModelId) {
      setSelectedModelId(modelsRes.models[0].id);
    }
  }, [activeDatasetId, activeDataset?.id, activeExperimentId, selectedModelId]);

  useEffect(() => {
    refreshWorkspace().catch((err) => {
      showToast('err', err instanceof Error ? err.message : 'Failed to initialize workspace');
    });
  }, []);

  const handleSelectDataset = async (id: string) => {
    setActiveDatasetId(id);
    try {
      const dsRes = await api.getDataset(id);
      setActiveDataset(dsRes.dataset);
      if (overview?.settings) {
        setPipelineConfig(buildDefaultConfig(dsRes.dataset, overview.settings));
      }
    } catch (err) {
      showToast('err', err instanceof Error ? err.message : 'Could not load dataset');
    }
  };

  const handleUploadFile = async (file: File, customName?: string) => {
    try {
      const res = await api.uploadDatasetFile(file, customName);
      await refreshWorkspace(res.dataset.id);
      setActiveSection('datasets');
      showToast('ok', `Uploaded "${res.dataset.name}" (${res.dataset.rows} rows).`);
    } catch (err) {
      showToast('err', err instanceof Error ? err.message : 'Upload failed.');
    }
  };

  const handleLoadSample = async (key: string) => {
    try {
      const res = await api.loadSampleDataset(key);
      await refreshWorkspace(res.dataset.id);
      setActiveSection('datasets');
      showToast('ok', `Loaded "${res.dataset.name}".`);
    } catch (err) {
      showToast('err', err instanceof Error ? err.message : 'Failed to load sample.');
    }
  };

  const handleDeleteDataset = async (id: string) => {
    try {
      await api.deleteDataset(id);
      setActiveDatasetId('');
      await refreshWorkspace();
      showToast('ok', 'Dataset removed.');
    } catch (err) {
      showToast('err', err instanceof Error ? err.message : 'Delete failed.');
    }
  };

  const handleDeleteModel = async (id: string) => {
    try {
      await api.deleteModel(id);
      await refreshWorkspace();
      showToast('ok', 'Model removed from registry.');
    } catch (err) {
      showToast('err', err instanceof Error ? err.message : 'Delete failed.');
    }
  };

  const handleExperimentCreated = async (exp: ExperimentRecord) => {
    setActiveExperimentId(exp.id);
    setSelectedModelId(exp.bestModelId);
    await refreshWorkspace(exp.datasetId);
    showToast('ok', `Completed "${exp.name}" — best: ${exp.bestAlgorithmName}.`);
  };

  const handleExperimentUpdated = async (exp: ExperimentRecord) => {
    setActiveExperimentId(exp.id);
    setSelectedModelId(exp.bestModelId);
    await refreshWorkspace(exp.datasetId);
    showToast('ok', `Optuna optimization finished — new best: ${exp.bestAlgorithmName}.`);
  };

  const defaultSettings: AppSettings = overview?.settings ?? {
    defaultSeed: 42,
    defaultCvFolds: 5,
    defaultTestSize: 0.2,
    defaultOptunaTrials: 12,
    mlflowExperimentName: 'modelforge-automl',
  };

  const effectiveConfig: PreprocessingConfig =
    pipelineConfig ??
    (activeDataset
      ? buildDefaultConfig(activeDataset, defaultSettings)
      : {
          targetColumn: '',
          taskType: 'classification',
          selectedFeatures: [],
          dropDuplicates: true,
          numericalImputation: 'median',
          categoricalImputation: 'most_frequent',
          encoding: 'onehot',
          scaling: 'standard',
          featureSelection: 'all',
          topKFeatures: 8,
          testSize: 0.2,
          cvFolds: 5,
          stratified: true,
          handleImbalance: true,
          randomSeed: 42,
        });

  return (
    <div className="min-h-screen flex bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100">
      <Sidebar
        activeSection={activeSection}
        onSelectSection={setActiveSection}
        mobileOpen={mobileNavOpen}
        onCloseMobile={() => setMobileNavOpen(false)}
      />

      <div className="flex-1 flex flex-col min-w-0">
        <input
          ref={globalUploadRef}
          type="file"
          accept=".csv"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) handleUploadFile(f);
            e.target.value = '';
          }}
          className="hidden"
        />

        <TopBar
          activeSection={activeSection}
          datasets={overview?.datasets ?? []}
          activeDatasetId={activeDatasetId}
          onSelectDataset={handleSelectDataset}
          darkMode={darkMode}
          onToggleDarkMode={() => setDarkMode((d) => !d)}
          onOpenMobileNav={() => setMobileNavOpen(true)}
          onTriggerUpload={() => globalUploadRef.current?.click()}
        />

        {toast && (
          <div className="px-4 sm:px-6 pt-4">
            <div
              role="status"
              className={`rounded-lg border px-4 py-2.5 text-xs font-medium ${
                toast.type === 'ok'
                  ? 'border-emerald-200 bg-emerald-50 text-emerald-800 dark:border-emerald-900 dark:bg-emerald-950/50 dark:text-emerald-300'
                  : 'border-rose-200 bg-rose-50 text-rose-800 dark:border-rose-900 dark:bg-rose-950/50 dark:text-rose-300'
              }`}
            >
              {toast.text}
            </div>
          </div>
        )}

        <main className="flex-1 p-4 sm:p-6 max-w-[1440px] w-full mx-auto">
          {activeSection === 'overview' && (
            <OverviewView
              overview={overview}
              onNavigate={setActiveSection}
              onUploadFile={(f) => handleUploadFile(f)}
              onLoadSample={handleLoadSample}
              onSelectExperiment={(id) => setActiveExperimentId(id)}
            />
          )}

          {activeSection === 'datasets' && (
            <DatasetExplorerView
              datasets={overview?.datasets ?? []}
              activeDataset={activeDataset}
              sampleCatalog={overview?.sampleCatalog ?? []}
              onSelectDataset={handleSelectDataset}
              onUploadFile={handleUploadFile}
              onLoadSample={handleLoadSample}
              onDeleteDataset={handleDeleteDataset}
              onNavigate={setActiveSection}
            />
          )}

          {activeSection === 'eda' && <AutomatedEdaView dataset={activeDataset} />}

          {activeSection === 'preprocessing' && (
            <PreprocessingView
              dataset={activeDataset}
              config={effectiveConfig}
              onChangeConfig={setPipelineConfig}
              onNavigate={setActiveSection}
            />
          )}

          {activeSection === 'training' && (
            <ModelTrainingView
              dataset={activeDataset}
              algorithms={overview?.algorithms ?? []}
              config={effectiveConfig}
              onChangeConfig={setPipelineConfig}
              onExperimentCreated={handleExperimentCreated}
              onNavigate={setActiveSection}
            />
          )}

          {activeSection === 'comparison' && (
            <ModelComparisonView
              experiments={experiments}
              activeExperimentId={activeExperimentId}
              onSelectExperiment={setActiveExperimentId}
              onExperimentUpdated={handleExperimentUpdated}
              onSelectModel={setSelectedModelId}
              onNavigate={setActiveSection}
            />
          )}

          {activeSection === 'explainability' && (
            <ExplainableAiView
              models={models}
              selectedModelId={selectedModelId}
              onSelectModel={setSelectedModelId}
            />
          )}

          {activeSection === 'predictions' && (
            <PredictionsView
              models={models}
              selectedModelId={selectedModelId}
              onSelectModel={setSelectedModelId}
              onPredictionCompleted={() => refreshWorkspace()}
            />
          )}

          {activeSection === 'registry' && (
            <ModelRegistryView
              models={models}
              onSelectModel={setSelectedModelId}
              onDeleteModel={handleDeleteModel}
              onNavigate={setActiveSection}
            />
          )}

          {activeSection === 'reports' && (
            <ReportsView
              models={models}
              selectedModelId={selectedModelId}
              onSelectModel={setSelectedModelId}
            />
          )}

          {activeSection === 'settings' && (
            <SettingsView
              settings={defaultSettings}
              darkMode={darkMode}
              onToggleDarkMode={() => setDarkMode((d) => !d)}
              onSettingsSaved={(next) =>
                setOverview((prev) => (prev ? { ...prev, settings: next } : prev))
              }
            />
          )}
        </main>
      </div>
    </div>
  );
}
