import {
  DatasetDetail,
  DatasetSummary,
  EdaReport,
  ExperimentRecord,
  OptimizationResult,
  OverviewPayload,
  PreprocessingConfig,
  ShapExplanation,
  TrainedModelSummary,
  AppSettings,
} from '../types/automl';

async function request<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(url, options);
  const text = await res.text();
  let data: unknown = null;
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    throw new Error(text || `Request failed with status ${res.status}`);
  }
  if (!res.ok) {
    const errObj = data as { error?: string };
    throw new Error(errObj?.error || `Request failed with status ${res.status}`);
  }
  return data as T;
}

export const api = {
  getOverview: () => request<OverviewPayload>('/api/overview'),
  listDatasets: () => request<{ datasets: DatasetSummary[] }>('/api/datasets'),
  getDataset: (id: string) => request<{ dataset: DatasetDetail }>(`/api/datasets/${id}`),
  deleteDataset: (id: string) =>
    request<{ deleted: boolean }>(`/api/datasets/${id}`, { method: 'DELETE' }),

  uploadDatasetFile: async (file: File, name?: string) => {
    const fd = new FormData();
    fd.append('file', file);
    if (name) fd.append('name', name);
    return request<{ dataset: DatasetDetail }>('/api/datasets/upload', {
      method: 'POST',
      body: fd,
    });
  },

  loadSampleDataset: (key: string) =>
    request<{ dataset: DatasetDetail }>(`/api/datasets/sample/${key}`, {
      method: 'POST',
    }),

  getEda: (datasetId: string) =>
    request<{ eda: EdaReport }>(`/api/datasets/${datasetId}/eda`),

  inferTask: (datasetId: string, target: string) =>
    request<{ target: string; taskType: 'classification' | 'regression' }>(
      `/api/datasets/${datasetId}/infer-task?target=${encodeURIComponent(target)}`
    ),

  previewPipeline: (datasetId: string, config: PreprocessingConfig) =>
    request<{
      summary: {
        originalRows: number;
        trainRows: number;
        testRows: number;
        droppedMissingTargets: number;
        droppedDuplicates: number;
        inputFeatureCount: number;
        transformedFeatureCount: number;
        transformedFeatureNames: string[];
        classLabels: string[];
        sampleTransformedRows: number[][];
      };
    }>('/api/pipelines/preview', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ datasetId, config }),
    }),

  listExperiments: () =>
    request<{ experiments: ExperimentRecord[] }>('/api/experiments'),

  trainExperiment: (payload: {
    datasetId: string;
    config: PreprocessingConfig;
    selectedAlgorithms: string[];
    experimentName?: string;
    runOptuna?: boolean;
    optunaTrials?: number;
  }) =>
    request<{ experiment: ExperimentRecord }>('/api/experiments/train', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  optimizeExperiment: (
    experimentId: string,
    algorithmId: string,
    nTrials: number
  ) =>
    request<{
      optimizationResult: OptimizationResult;
      tunedModel: TrainedModelSummary;
      experiment: ExperimentRecord;
    }>(`/api/experiments/${experimentId}/optimize`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ algorithmId, nTrials }),
    }),

  listModels: () => request<{ models: TrainedModelSummary[] }>('/api/models'),

  deleteModel: (modelId: string) =>
    request<{ deleted: boolean }>(`/api/models/${modelId}`, { method: 'DELETE' }),

  predictSingle: (
    modelId: string,
    input: Record<string, string | number | boolean | null>
  ) =>
    request<{
      taskType: 'classification' | 'regression';
      prediction: string | number;
      confidence: number | null;
      classProbabilities: { label: string; probability: number }[];
      explanation: ShapExplanation;
    }>(`/api/models/${modelId}/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ input }),
    }),

  predictBatchFile: async (modelId: string, file: File) => {
    const fd = new FormData();
    fd.append('file', file);
    return request<{
      rowCount: number;
      preview: Record<string, string | number | boolean | null>[];
      csv: string;
    }>(`/api/models/${modelId}/predict-batch`, {
      method: 'POST',
      body: fd,
    });
  },

  getModelReport: (modelId: string) =>
    request<{ markdown: string; html: string }>(`/api/models/${modelId}/report`),

  updateSettings: (settings: AppSettings) =>
    request<{ settings: AppSettings }>('/api/settings', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(settings),
    }),
};
