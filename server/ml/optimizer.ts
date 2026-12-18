import {
  AlgorithmId,
  ColumnProfile,
  OptimizationResult,
  OptunaTrial,
  PreprocessingConfig,
} from './types.ts';
import {
  ALGORITHM_CATALOG,
  fitAlgorithm,
  predictClassifierProba,
  predictRegressor,
} from './algorithms.ts';
import {
  createKFoldIndices,
  createSeededRng,
  PreprocessorPipeline,
} from './preprocessing.ts';
import {
  computeClassificationMetrics,
  computeRegressionMetrics,
} from './metrics.ts';

interface ParamSpec {
  name: string;
  type: 'int' | 'float' | 'categorical';
  min?: number;
  max?: number;
  log?: boolean;
  choices?: (string | number)[];
}

const HYPERPARAMETER_SPACES: Partial<Record<AlgorithmId, ParamSpec[]>> = {
  logistic_regression: [
    { name: 'C', type: 'float', min: 0.05, max: 15, log: true },
    { name: 'maxIter', type: 'int', min: 200, max: 600 },
    { name: 'learningRate', type: 'float', min: 0.05, max: 0.35 },
  ],
  decision_tree_clf: [
    { name: 'maxDepth', type: 'int', min: 2, max: 12 },
    { name: 'minSamplesSplit', type: 'int', min: 2, max: 14 },
  ],
  random_forest_clf: [
    { name: 'nEstimators', type: 'int', min: 15, max: 65 },
    { name: 'maxDepth', type: 'int', min: 3, max: 12 },
    { name: 'minSamplesSplit', type: 'int', min: 2, max: 10 },
  ],
  svm_clf: [
    { name: 'C', type: 'float', min: 0.05, max: 12, log: true },
    { name: 'epochs', type: 'int', min: 150, max: 400 },
  ],
  knn_clf: [
    { name: 'nNeighbors', type: 'int', min: 3, max: 17 },
    { name: 'weights', type: 'categorical', choices: ['uniform', 'distance'] },
  ],
  gradient_boosting_clf: [
    { name: 'nEstimators', type: 'int', min: 20, max: 70 },
    { name: 'learningRate', type: 'float', min: 0.03, max: 0.25 },
    { name: 'maxDepth', type: 'int', min: 2, max: 5 },
  ],
  ridge_regression: [
    { name: 'alpha', type: 'float', min: 0.01, max: 40, log: true },
  ],
  lasso_regression: [
    { name: 'alpha', type: 'float', min: 0.005, max: 2.5, log: true },
    { name: 'maxIter', type: 'int', min: 250, max: 650 },
  ],
  decision_tree_reg: [
    { name: 'maxDepth', type: 'int', min: 2, max: 12 },
    { name: 'minSamplesSplit', type: 'int', min: 2, max: 14 },
  ],
  random_forest_reg: [
    { name: 'nEstimators', type: 'int', min: 15, max: 65 },
    { name: 'maxDepth', type: 'int', min: 3, max: 12 },
    { name: 'minSamplesSplit', type: 'int', min: 2, max: 10 },
  ],
  gradient_boosting_reg: [
    { name: 'nEstimators', type: 'int', min: 20, max: 75 },
    { name: 'learningRate', type: 'float', min: 0.03, max: 0.25 },
    { name: 'maxDepth', type: 'int', min: 2, max: 5 },
  ],
};

function sampleParam(spec: ParamSpec, rng: () => number): number | string {
  if (spec.type === 'categorical' && spec.choices) {
    return spec.choices[Math.floor(rng() * spec.choices.length)];
  }
  const min = spec.min ?? 0;
  const max = spec.max ?? 1;
  if (spec.log && min > 0) {
    const logVal = Math.log(min) + rng() * (Math.log(max) - Math.log(min));
    const val = Math.exp(logVal);
    return spec.type === 'int' ? Math.round(val) : Number(val.toFixed(4));
  }
  const raw = min + rng() * (max - min);
  return spec.type === 'int' ? Math.round(raw) : Number(raw.toFixed(4));
}

// Optuna-style TPE surrogate: after warmup trials, bias sampling around top-quartile parameter configurations
function sampleTpeInspired(
  specs: ParamSpec[],
  history: OptunaTrial[],
  rng: () => number
): Record<string, number | string> {
  const params: Record<string, number | string> = {};
  if (history.length < 4 || rng() < 0.25) {
    for (const s of specs) params[s.name] = sampleParam(s, rng);
    return params;
  }

  const sorted = [...history].sort((a, b) => b.cvScore - a.cvScore);
  const eliteCount = Math.max(1, Math.ceil(sorted.length * 0.25));
  const elites = sorted.slice(0, eliteCount);
  const anchor = elites[Math.floor(rng() * elites.length)];

  for (const s of specs) {
    if (s.type === 'categorical' && s.choices) {
      params[s.name] =
        rng() < 0.75 ? anchor.params[s.name] : s.choices[Math.floor(rng() * s.choices.length)];
    } else {
      const min = s.min ?? 0;
      const max = s.max ?? 1;
      const cur = Number(anchor.params[s.name]);
      const jitter = (rng() - 0.5) * 0.35 * (max - min);
      const val = Math.max(min, Math.min(max, cur + jitter));
      params[s.name] = s.type === 'int' ? Math.round(val) : Number(val.toFixed(4));
    }
  }
  return params;
}

export function evaluateCvScore(
  algorithmId: AlgorithmId,
  trainRows: Record<string, string | number | boolean | null>[],
  profiles: ColumnProfile[],
  config: PreprocessingConfig,
  params: Record<string, number | string>
): { mean: number; std: number } {
  const yLabels = trainRows.map((r) => String(r[config.targetColumn]));
  const folds = createKFoldIndices(
    trainRows.length,
    config.cvFolds,
    config.taskType,
    yLabels,
    config.stratified,
    config.randomSeed
  );

  const scores: number[] = [];
  for (let f = 0; f < folds.length; f++) {
    const foldTrain = folds[f].trainIdx.map((i) => trainRows[i]);
    const foldVal = folds[f].valIdx.map((i) => trainRows[i]);

    // Fit preprocessing strictly inside the fold to prevent any validation leakage!
    const foldPipe = new PreprocessorPipeline(config);
    const { X: Xtr, y: ytr, featureNames, classLabels } = foldPipe.fitTransform(foldTrain, profiles);
    const Xval = foldPipe.transform(foldVal);
    const yval = foldPipe.encodeTarget(foldVal);

    const artifact = fitAlgorithm(
      algorithmId,
      Xtr,
      ytr,
      Math.max(2, classLabels.length),
      params,
      config.handleImbalance,
      config.randomSeed + f
    );

    if (config.taskType === 'classification') {
      const { predictions, probabilities } = predictClassifierProba(artifact, Xval);
      const m = computeClassificationMetrics(yval, predictions, probabilities, classLabels);
      scores.push(m.compositeScore);
    } else {
      const preds = predictRegressor(artifact, Xval);
      const m = computeRegressionMetrics(yval, preds, featureNames.length);
      scores.push(m.compositeScore);
    }
  }

  const mean = scores.reduce((a, b) => a + b, 0) / Math.max(1, scores.length);
  const variance =
    scores.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(1, scores.length);
  return {
    mean: Number(mean.toFixed(4)),
    std: Number(Math.sqrt(variance).toFixed(4)),
  };
}

export function runOptunaOptimization(
  algorithmId: AlgorithmId,
  trainRows: Record<string, string | number | boolean | null>[],
  testRows: Record<string, string | number | boolean | null>[],
  profiles: ColumnProfile[],
  config: PreprocessingConfig,
  nTrials: number
): OptimizationResult {
  const def = ALGORITHM_CATALOG.find((a) => a.id === algorithmId);
  if (!def) throw new Error(`Unknown algorithm: ${algorithmId}`);

  const specs = HYPERPARAMETER_SPACES[algorithmId] ?? [];
  const rng = createSeededRng(config.randomSeed + 999);

  // Baseline evaluation (CV on trainRows + Test evaluation)
  const baselineCv = evaluateCvScore(algorithmId, trainRows, profiles, config, def.defaultParams);
  const basePipe = new PreprocessorPipeline(config);
  const { X: XtrBase, y: ytrBase, featureNames, classLabels } = basePipe.fitTransform(trainRows, profiles);
  const XteBase = basePipe.transform(testRows);
  const yteBase = basePipe.encodeTarget(testRows);
  const baseArtifact = fitAlgorithm(
    algorithmId,
    XtrBase,
    ytrBase,
    Math.max(2, classLabels.length),
    def.defaultParams,
    config.handleImbalance,
    config.randomSeed
  );

  const baselineTestMetrics =
    config.taskType === 'classification'
      ? (() => {
          const { predictions, probabilities } = predictClassifierProba(baseArtifact, XteBase);
          return computeClassificationMetrics(yteBase, predictions, probabilities, classLabels);
        })()
      : computeRegressionMetrics(yteBase, predictRegressor(baseArtifact, XteBase), featureNames.length);

  // Run Optuna trials strictly on trainRows CV (NEVER touching testRows!)
  const boundedTrials = Math.max(4, Math.min(30, nTrials));
  const trials: OptunaTrial[] = [];
  let bestScore = baselineCv.mean;
  let bestParams: Record<string, number | string> = { ...def.defaultParams };

  for (let t = 1; t <= boundedTrials; t++) {
    const start = Date.now();
    const candidateParams =
      specs.length > 0 ? sampleTpeInspired(specs, trials, rng) : { ...def.defaultParams };
    const cv = evaluateCvScore(algorithmId, trainRows, profiles, config, candidateParams);
    if (cv.mean > bestScore) {
      bestScore = cv.mean;
      bestParams = candidateParams;
    }
    trials.push({
      trialNumber: t,
      params: candidateParams,
      cvScore: cv.mean,
      bestSoFar: Number(bestScore.toFixed(4)),
      durationMs: Math.max(1, Date.now() - start),
    });
  }

  // Final evaluation of best hyperparameters on held-out testRows
  const optArtifact = fitAlgorithm(
    algorithmId,
    XtrBase,
    ytrBase,
    Math.max(2, classLabels.length),
    bestParams,
    config.handleImbalance,
    config.randomSeed
  );
  const optimizedTestMetrics =
    config.taskType === 'classification'
      ? (() => {
          const { predictions, probabilities } = predictClassifierProba(optArtifact, XteBase);
          return computeClassificationMetrics(yteBase, predictions, probabilities, classLabels);
        })()
      : computeRegressionMetrics(yteBase, predictRegressor(optArtifact, XteBase), featureNames.length);

  return {
    algorithmId,
    algorithmName: def.name,
    metricName: config.taskType === 'classification' ? 'Composite F1/AUC Score' : 'Composite R²/RMSE Score',
    nTrials: boundedTrials,
    baselineCvScore: baselineCv.mean,
    optimizedCvScore: Number(bestScore.toFixed(4)),
    baselineTestMetrics,
    optimizedTestMetrics,
    bestParams,
    trials,
  };
}
