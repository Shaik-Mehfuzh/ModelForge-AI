import crypto from 'node:crypto';
import {
  AlgorithmId,
  ClassificationMetrics,
  DatasetRecord,
  ExperimentRecord,
  OptimizationResult,
  PreprocessingConfig,
  RegressionMetrics,
  TrainedModelSummary,
} from './types.ts';
import { parseCsvRows } from './csv.ts';
import {
  cleanAndSplitRows,
  PreprocessorPipeline,
  SerializedPreprocessor,
} from './preprocessing.ts';
import {
  ALGORITHM_CATALOG,
  fitAlgorithm,
  FittedModelArtifact,
  predictClassifierProba,
  predictRegressor,
} from './algorithms.ts';
import {
  computeClassificationMetrics,
  computeRegressionMetrics,
} from './metrics.ts';
import { evaluateCvScore, runOptunaOptimization } from './optimizer.ts';
import { computeGlobalShapSummary, computeInstanceShap } from './explainability.ts';
import { db } from '../db/database.ts';

export interface StoredModelBundle {
  preprocessor: SerializedPreprocessor;
  model: FittedModelArtifact;
  backgroundX: number[][];
}

export function runAutoMlExperiment(
  dataset: DatasetRecord,
  config: PreprocessingConfig,
  selectedAlgorithms: AlgorithmId[],
  options: {
    experimentName?: string;
    runOptuna?: boolean;
    optunaTrials?: number;
  } = {}
): {
  experiment: ExperimentRecord;
  artifacts: Record<string, StoredModelBundle>;
} {
  const { rows } = parseCsvRows(dataset.rawCsv);
  const { trainRows, testRows } = cleanAndSplitRows(rows, config);

  // Filter valid algorithms matching taskType
  const allowedIds = ALGORITHM_CATALOG.filter((a) => a.taskType === config.taskType).map(
    (a) => a.id
  );
  const algoIds: AlgorithmId[] =
    selectedAlgorithms.length > 0
      ? selectedAlgorithms.filter((id) => allowedIds.includes(id))
      : allowedIds;

  if (algoIds.length === 0) {
    throw new Error(`No valid algorithms selected for ${config.taskType}.`);
  }

  // Fit leakage-free preprocessor strictly on trainRows
  const pipeline = new PreprocessorPipeline(config);
  const {
    X: XTrain,
    y: yTrain,
    featureNames,
    classLabels,
  } = pipeline.fitTransform(trainRows, dataset.columnProfiles);

  const XTest = pipeline.transform(testRows);
  const yTest = pipeline.encodeTarget(testRows);
  const numClasses = config.taskType === 'classification' ? Math.max(2, classLabels.length) : 1;

  const experimentId = `exp_${crypto.randomBytes(6).toString('hex')}`;
  const createdAt = new Date().toISOString();
  const artifacts: Record<string, StoredModelBundle> = {};
  const trainedModels: TrainedModelSummary[] = [];

  for (const algoId of algoIds) {
    const def = ALGORITHM_CATALOG.find((a) => a.id === algoId)!;
    const t0 = Date.now();

    const cv = evaluateCvScore(
      algoId,
      trainRows,
      dataset.columnProfiles,
      config,
      def.defaultParams
    );

    const fitted = fitAlgorithm(
      algoId,
      XTrain,
      yTrain,
      numClasses,
      def.defaultParams,
      config.handleImbalance,
      config.randomSeed
    );

    let metrics: ClassificationMetrics | RegressionMetrics;
    if (config.taskType === 'classification') {
      const { predictions, probabilities } = predictClassifierProba(fitted, XTest);
      metrics = computeClassificationMetrics(yTest, predictions, probabilities, classLabels);
    } else {
      const preds = predictRegressor(fitted, XTest);
      metrics = computeRegressionMetrics(yTest, preds, featureNames.length);
    }

    const { summary: shapSummary, sampleExplanations } = computeGlobalShapSummary(
      fitted,
      XTest,
      XTrain,
      featureNames,
      classLabels,
      testRows,
      config.randomSeed
    );

    const modelId = `mdl_${crypto.randomBytes(6).toString('hex')}`;
    const version = db.getNextModelVersion(algoId, dataset.id);
    const mlflowRunId = `mlflow_${crypto.randomBytes(8).toString('hex')}`;

    const summary: TrainedModelSummary = {
      id: modelId,
      experimentId,
      datasetId: dataset.id,
      datasetName: dataset.name,
      version,
      algorithmId: algoId,
      algorithmName: def.name,
      taskType: config.taskType,
      targetColumn: config.targetColumn,
      rawFeatureColumns: config.selectedFeatures,
      transformedFeatureNames: featureNames,
      hyperparameters: fitted.params,
      cvMeanScore: cv.mean,
      cvStdScore: cv.std,
      metrics,
      compositeRankScore: metrics.compositeScore,
      isBestInExperiment: false,
      isOptimized: false,
      trainingTimeMs: Math.max(2, Date.now() - t0),
      trainRows: trainRows.length,
      testRows: testRows.length,
      mlflowRunId,
      createdAt,
      shapSummary,
      sampleExplanations,
    };

    trainedModels.push(summary);
    artifacts[modelId] = {
      preprocessor: pipeline.toJSON(),
      model: fitted,
      backgroundX: XTrain.slice(0, 40),
    };
  }

  trainedModels.sort((a, b) => b.compositeRankScore - a.compositeRankScore);
  let optimizationResult: OptimizationResult | undefined;

  if (options.runOptuna && trainedModels.length > 0) {
    const topAlgo = trainedModels[0].algorithmId;
    const trials = options.optunaTrials ?? 10;
    optimizationResult = runOptunaOptimization(
      topAlgo,
      trainRows,
      testRows,
      dataset.columnProfiles,
      config,
      trials
    );

    const tunedModel = buildTunedModelFromOptuna(
      experimentId,
      dataset,
      config,
      optimizationResult,
      pipeline,
      XTrain,
      yTrain,
      XTest,
      yTest,
      testRows,
      numClasses,
      featureNames,
      classLabels
    );
    trainedModels.unshift(tunedModel.summary);
    artifacts[tunedModel.summary.id] = tunedModel.bundle;
    trainedModels.sort((a, b) => b.compositeRankScore - a.compositeRankScore);
  }

  if (trainedModels.length > 0) {
    trainedModels[0].isBestInExperiment = true;
  }

  const best = trainedModels[0];
  const bestScoreLabel =
    config.taskType === 'classification' ? 'Weighted F1 / Composite' : 'R² / Composite';
  const bestScoreValue =
    config.taskType === 'classification'
      ? (best.metrics as ClassificationMetrics).f1Score
      : (best.metrics as RegressionMetrics).r2;

  const experiment: ExperimentRecord = {
    id: experimentId,
    name:
      options.experimentName?.trim() ||
      `${dataset.name} (${config.targetColumn})`,
    datasetId: dataset.id,
    datasetName: dataset.name,
    taskType: config.taskType,
    targetColumn: config.targetColumn,
    config,
    bestModelId: best.id,
    bestAlgorithmName: best.algorithmName,
    bestScoreLabel,
    bestScoreValue,
    status: 'completed',
    createdAt,
    models: trainedModels,
    optimizationResult,
  };

  return { experiment, artifacts };
}

export function buildTunedModelFromOptuna(
  experimentId: string,
  dataset: DatasetRecord,
  config: PreprocessingConfig,
  opt: OptimizationResult,
  pipeline: PreprocessorPipeline,
  XTrain: number[][],
  yTrain: number[],
  XTest: number[][],
  yTest: number[],
  testRows: Record<string, string | number | boolean | null>[],
  numClasses: number,
  featureNames: string[],
  classLabels: string[]
): { summary: TrainedModelSummary; bundle: StoredModelBundle } {
  const t0 = Date.now();
  const fitted = fitAlgorithm(
    opt.algorithmId,
    XTrain,
    yTrain,
    numClasses,
    opt.bestParams,
    config.handleImbalance,
    config.randomSeed
  );

  const metrics =
    config.taskType === 'classification'
      ? (() => {
          const { predictions, probabilities } = predictClassifierProba(fitted, XTest);
          return computeClassificationMetrics(yTest, predictions, probabilities, classLabels);
        })()
      : computeRegressionMetrics(yTest, predictRegressor(fitted, XTest), featureNames.length);

  const { summary: shapSummary, sampleExplanations } = computeGlobalShapSummary(
    fitted,
    XTest,
    XTrain,
    featureNames,
    classLabels,
    testRows,
    config.randomSeed
  );

  const modelId = `mdl_${crypto.randomBytes(6).toString('hex')}`;
  const summary: TrainedModelSummary = {
    id: modelId,
    experimentId,
    datasetId: dataset.id,
    datasetName: dataset.name,
    version: db.getNextModelVersion(opt.algorithmId, dataset.id),
    algorithmId: opt.algorithmId,
    algorithmName: `${opt.algorithmName} (Tuned)`,
    taskType: config.taskType,
    targetColumn: config.targetColumn,
    rawFeatureColumns: config.selectedFeatures,
    transformedFeatureNames: featureNames,
    hyperparameters: opt.bestParams,
    cvMeanScore: opt.optimizedCvScore,
    cvStdScore: 0,
    metrics,
    compositeRankScore: metrics.compositeScore,
    isBestInExperiment: true,
    isOptimized: true,
    trainingTimeMs: Math.max(2, Date.now() - t0),
    trainRows: XTrain.length,
    testRows: XTest.length,
    mlflowRunId: `mlflow_${crypto.randomBytes(8).toString('hex')}`,
    createdAt: new Date().toISOString(),
    shapSummary,
    sampleExplanations,
  };

  return {
    summary,
    bundle: {
      preprocessor: pipeline.toJSON(),
      model: fitted,
      backgroundX: XTrain.slice(0, 40),
    },
  };
}

export function predictSingleRecord(
  bundle: StoredModelBundle,
  rawInput: Record<string, string | number | boolean | null>
) {
  const pipe = PreprocessorPipeline.fromJSON(bundle.preprocessor);
  const X = pipe.transform([rawInput]);
  const classLabels = pipe.getClassLabels();
  const featureNames = pipe.getFeatureNames();

  const explanation = computeInstanceShap(
    bundle.model,
    X[0],
    bundle.backgroundX,
    featureNames,
    classLabels,
    rawInput,
    bundle.preprocessor.config.randomSeed
  );

  if (bundle.model.taskType === 'classification') {
    const { predictions, probabilities } = predictClassifierProba(bundle.model, X);
    const predIdx = predictions[0] ?? 0;
    const probs = probabilities[0] ?? [];
    const label = classLabels[predIdx] ?? String(predIdx);
    const confidence = probs[predIdx] ?? 0;
    return {
      taskType: 'classification' as const,
      prediction: label,
      confidence,
      classProbabilities: classLabels.map((lbl, i) => ({
        label: lbl,
        probability: probs[i] ?? 0,
      })),
      explanation,
    };
  }

  const preds = predictRegressor(bundle.model, X);
  const val = Number((preds[0] ?? 0).toFixed(4));
  return {
    taskType: 'regression' as const,
    prediction: val,
    confidence: null,
    classProbabilities: [],
    explanation,
  };
}

export function predictBatchRecords(
  bundle: StoredModelBundle,
  rawRows: Record<string, string | number | boolean | null>[]
) {
  const pipe = PreprocessorPipeline.fromJSON(bundle.preprocessor);
  const X = pipe.transform(rawRows);
  const classLabels = pipe.getClassLabels();

  if (bundle.model.taskType === 'classification') {
    const { predictions, probabilities } = predictClassifierProba(bundle.model, X);
    return rawRows.map((row, idx) => {
      const cls = predictions[idx] ?? 0;
      const prob = probabilities[idx]?.[cls] ?? 0;
      return {
        ...row,
        predicted_target: classLabels[cls] ?? String(cls),
        prediction_confidence: Number(prob.toFixed(4)),
      };
    });
  }

  const preds = predictRegressor(bundle.model, X);
  return rawRows.map((row, idx) => ({
    ...row,
    predicted_target: Number((preds[idx] ?? 0).toFixed(4)),
  }));
}
