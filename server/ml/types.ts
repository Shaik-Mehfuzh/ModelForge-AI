export type TaskType = 'classification' | 'regression';

export type ColumnType = 'numerical' | 'categorical' | 'boolean';

export interface ColumnProfile {
  name: string;
  inferredType: ColumnType;
  missingCount: number;
  missingPct: number;
  uniqueCount: number;
  outlierCount: number;
  outlierPct: number;
  isConstant: boolean;
  isIdLike: boolean;
  suitableAsFeature: boolean;
  warning?: string;
  sampleValues: (string | number | boolean | null)[];
  // Numerical summary
  mean?: number;
  std?: number;
  min?: number;
  q25?: number;
  median?: number;
  q75?: number;
  max?: number;
  skewness?: number;
  // Categorical summary
  topValues?: { value: string; count: number; pct: number }[];
}

export interface DatasetQualityReport {
  overallScore: number;
  totalRows: number;
  totalColumns: number;
  numericalColumns: number;
  categoricalColumns: number;
  missingCells: number;
  missingPct: number;
  duplicateRows: number;
  totalOutliers: number;
  memoryBytes: number;
  warnings: string[];
  recommendations: string[];
}

export interface DatasetRecord {
  id: string;
  name: string;
  filename: string;
  createdAt: string;
  rows: number;
  columns: number;
  memoryBytes: number;
  columnProfiles: ColumnProfile[];
  qualityReport: DatasetQualityReport;
  previewRows: Record<string, string | number | boolean | null>[];
  rawCsv: string;
}

export interface DatasetSummary {
  id: string;
  name: string;
  filename: string;
  createdAt: string;
  rows: number;
  columns: number;
  memoryBytes: number;
  qualityScore: number;
  duplicateRows: number;
  missingPct: number;
  numericalColumns: number;
  categoricalColumns: number;
}

export interface EdaReport {
  datasetId: string;
  numericalStats: ColumnProfile[];
  categoricalStats: ColumnProfile[];
  correlationMatrix: {
    columns: string[];
    values: number[][];
  };
  histograms: {
    column: string;
    bins: { label: string; count: number; start: number; end: number }[];
  }[];
  boxPlots: {
    column: string;
    min: number;
    q25: number;
    median: number;
    q75: number;
    max: number;
    iqr: number;
    lowerFence: number;
    upperFence: number;
    outliers: number[];
  }[];
  missingByColumn: {
    column: string;
    missingCount: number;
    missingPct: number;
  }[];
  scatterPairs: {
    xCol: string;
    yCol: string;
    correlation: number;
    points: { x: number; y: number; label?: string }[];
  }[];
  targetDistributions: Record<
    string,
    {
      type: TaskType;
      classes?: { label: string; count: number; pct: number }[];
      bins?: { label: string; count: number }[];
    }
  >;
}

export type ImputationStrategy = 'mean' | 'median' | 'most_frequent' | 'drop_rows';
export type CategoricalEncoding = 'onehot' | 'ordinal';
export type NumericalScaling = 'standard' | 'minmax' | 'robust' | 'none';
export type FeatureSelectionMethod = 'all' | 'variance_threshold' | 'top_k_f_score';

export interface PreprocessingConfig {
  targetColumn: string;
  taskType: TaskType;
  selectedFeatures: string[];
  dropDuplicates: boolean;
  numericalImputation: 'mean' | 'median';
  categoricalImputation: 'most_frequent' | 'constant';
  encoding: CategoricalEncoding;
  scaling: NumericalScaling;
  featureSelection: FeatureSelectionMethod;
  topKFeatures: number;
  testSize: number;
  cvFolds: number;
  stratified: boolean;
  handleImbalance: boolean;
  randomSeed: number;
}

export type AlgorithmId =
  | 'logistic_regression'
  | 'decision_tree_clf'
  | 'random_forest_clf'
  | 'svm_clf'
  | 'knn_clf'
  | 'gradient_boosting_clf'
  | 'linear_regression'
  | 'ridge_regression'
  | 'lasso_regression'
  | 'decision_tree_reg'
  | 'random_forest_reg'
  | 'gradient_boosting_reg';

export interface ClassificationMetrics {
  accuracy: number;
  precision: number;
  recall: number;
  f1Score: number;
  rocAuc: number | null;
  confusionMatrix: {
    labels: string[];
    matrix: number[][];
  };
  compositeScore: number;
}

export interface RegressionMetrics {
  mae: number;
  mse: number;
  rmse: number;
  r2: number;
  adjustedR2: number;
  compositeScore: number;
}

export interface OptunaTrial {
  trialNumber: number;
  params: Record<string, number | string>;
  cvScore: number;
  bestSoFar: number;
  durationMs: number;
}

export interface OptimizationResult {
  algorithmId: AlgorithmId;
  algorithmName: string;
  metricName: string;
  nTrials: number;
  baselineCvScore: number;
  optimizedCvScore: number;
  baselineTestMetrics: ClassificationMetrics | RegressionMetrics;
  optimizedTestMetrics: ClassificationMetrics | RegressionMetrics;
  bestParams: Record<string, number | string>;
  trials: OptunaTrial[];
}

export interface ShapFeatureSummary {
  feature: string;
  rawFeature: string;
  meanAbsShap: number;
  correlationSign: 'positive' | 'negative' | 'mixed';
  samples: { featureValue: number; normalizedValue: number; shapValue: number }[];
}

export interface ShapExplanation {
  baseValue: number;
  predictedValue: number;
  predictedLabel?: string;
  probability?: number;
  contributions: {
    feature: string;
    rawFeature: string;
    inputValue: string | number;
    shapValue: number;
  }[];
  narrative: string[];
}

export interface TrainedModelSummary {
  id: string;
  experimentId: string;
  datasetId: string;
  datasetName: string;
  version: string;
  algorithmId: AlgorithmId;
  algorithmName: string;
  taskType: TaskType;
  targetColumn: string;
  rawFeatureColumns: string[];
  transformedFeatureNames: string[];
  hyperparameters: Record<string, number | string>;
  cvMeanScore: number;
  cvStdScore: number;
  metrics: ClassificationMetrics | RegressionMetrics;
  compositeRankScore: number;
  isBestInExperiment: boolean;
  isOptimized: boolean;
  trainingTimeMs: number;
  trainRows: number;
  testRows: number;
  mlflowRunId: string;
  createdAt: string;
  shapSummary: ShapFeatureSummary[];
  sampleExplanations: ShapExplanation[];
}

export interface ExperimentRecord {
  id: string;
  name: string;
  datasetId: string;
  datasetName: string;
  taskType: TaskType;
  targetColumn: string;
  config: PreprocessingConfig;
  bestModelId: string;
  bestAlgorithmName: string;
  bestScoreLabel: string;
  bestScoreValue: number;
  status: 'completed' | 'failed';
  createdAt: string;
  models: TrainedModelSummary[];
  optimizationResult?: OptimizationResult;
}
