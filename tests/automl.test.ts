import test from 'node:test';
import assert from 'node:assert/strict';
import express from 'express';
import http from 'node:http';
import { profileDataset, parseCsvRows, SAMPLE_DATASETS } from '../server/ml/csv.ts';
import { generateEdaReport } from '../server/ml/eda.ts';
import { cleanAndSplitRows, PreprocessorPipeline } from '../server/ml/preprocessing.ts';
import { runAutoMlExperiment, predictSingleRecord, predictBatchRecords } from '../server/ml/trainer.ts';
import { runOptunaOptimization } from '../server/ml/optimizer.ts';
import { ClassificationMetrics, PreprocessingConfig, RegressionMetrics } from '../server/ml/types.ts';
import { createApiRouter } from '../server/routes/api.ts';

test('CSV validation rejects empty or single-column datasets', () => {
  assert.throws(() => parseCsvRows(''), /empty/i);
  assert.throws(() => parseCsvRows('col1\n1\n2\n3\n4\n5\n6\n7\n8\n9\n10'), /at least 2 columns/i);
  assert.throws(() => parseCsvRows('a,b\n1,2\n3,4'), /at least 10 rows/i);
});

test('Dataset profiler detects missing values, duplicates, and outliers', () => {
  const titanic = SAMPLE_DATASETS[0];
  const ds = profileDataset(titanic.name, titanic.filename, titanic.generateCsv());

  assert.equal(ds.rows, 242);
  assert.equal(ds.columns, 9);
  assert.equal(ds.previewRows.length, 20);
  assert.ok(ds.qualityReport.duplicateRows >= 2, 'Expected duplicate rows detected');
  assert.ok(ds.qualityReport.missingCells > 0, 'Expected missing cells detected');
  assert.ok(ds.qualityReport.totalOutliers >= 0);

  const passengerId = ds.columnProfiles.find((c) => c.name === 'PassengerId');
  assert.equal(passengerId?.isIdLike, true);
  assert.equal(passengerId?.suitableAsFeature, false);
});

test('Automated EDA generates correlation matrix, histograms, box plots, and target distributions', () => {
  const housing = SAMPLE_DATASETS[3];
  const ds = profileDataset(housing.name, housing.filename, housing.generateCsv());
  const eda = generateEdaReport(ds);

  assert.ok(eda.correlationMatrix.columns.length >= 4);
  assert.equal(
    eda.correlationMatrix.values.length,
    eda.correlationMatrix.columns.length
  );
  assert.ok(eda.histograms.length >= 4);
  assert.ok(eda.boxPlots.length >= 4);
  assert.ok(eda.scatterPairs.length >= 1);
  assert.equal(eda.targetDistributions['SalePriceUSD']?.type, 'regression');
});

test('Leakage-free PreprocessorPipeline fits strictly on training split and handles missing values', () => {
  const titanic = SAMPLE_DATASETS[0];
  const ds = profileDataset(titanic.name, titanic.filename, titanic.generateCsv());
  const { rows } = parseCsvRows(ds.rawCsv);

  const config: PreprocessingConfig = {
    targetColumn: 'Survived',
    taskType: 'classification',
    selectedFeatures: ['Pclass', 'Sex', 'Age', 'Fare', 'Embarked'],
    dropDuplicates: true,
    numericalImputation: 'median',
    categoricalImputation: 'most_frequent',
    encoding: 'onehot',
    scaling: 'standard',
    featureSelection: 'all',
    topKFeatures: 6,
    testSize: 0.2,
    cvFolds: 5,
    stratified: true,
    handleImbalance: true,
    randomSeed: 42,
  };

  const { trainRows, testRows, droppedDuplicates } = cleanAndSplitRows(rows, config);
  assert.ok(droppedDuplicates >= 2);
  assert.ok(trainRows.length > testRows.length);

  const pipe = new PreprocessorPipeline(config);
  const { X: Xtr, y: ytr, featureNames, classLabels } = pipe.fitTransform(
    trainRows,
    ds.columnProfiles
  );
  const Xte = pipe.transform(testRows);

  assert.equal(Xtr.length, trainRows.length);
  assert.equal(ytr.length, trainRows.length);
  assert.equal(Xte.length, testRows.length);
  assert.equal(Xtr[0].length, featureNames.length);
  assert.equal(Xte[0].length, featureNames.length);
  assert.deepEqual(classLabels, ['0', '1']);
  // Ensure no NaNs remain after imputation + scaling
  assert.ok(Xtr.flat().every((v) => Number.isFinite(v)));
  assert.ok(Xte.flat().every((v) => Number.isFinite(v)));
});

test('Classification workflow trains all 6 classifiers, ranks multi-metric, runs Optuna & SHAP, and predicts', () => {
  const titanic = SAMPLE_DATASETS[0];
  const ds = profileDataset(titanic.name, titanic.filename, titanic.generateCsv());
  const config: PreprocessingConfig = {
    targetColumn: 'Survived',
    taskType: 'classification',
    selectedFeatures: ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked'],
    dropDuplicates: true,
    numericalImputation: 'median',
    categoricalImputation: 'most_frequent',
    encoding: 'onehot',
    scaling: 'standard',
    featureSelection: 'all',
    topKFeatures: 8,
    testSize: 0.2,
    cvFolds: 3,
    stratified: true,
    handleImbalance: true,
    randomSeed: 42,
  };

  const { experiment, artifacts } = runAutoMlExperiment(
    ds,
    config,
    [
      'logistic_regression',
      'decision_tree_clf',
      'random_forest_clf',
      'svm_clf',
      'knn_clf',
      'gradient_boosting_clf',
    ],
    { runOptuna: true, optunaTrials: 6 }
  );

  assert.equal(experiment.taskType, 'classification');
  assert.ok(experiment.models.length === 7, '6 baseline + 1 Optuna tuned model');
  assert.ok(experiment.optimizationResult);
  assert.equal(experiment.optimizationResult?.trials.length, 6);

  const best = experiment.models[0];
  const cm = best.metrics as ClassificationMetrics;
  assert.ok(cm.accuracy > 0.5 && cm.accuracy <= 1);
  assert.ok(cm.f1Score > 0.4 && cm.f1Score <= 1);
  assert.ok(cm.rocAuc !== null && cm.rocAuc > 0.5);
  assert.ok(best.shapSummary.length > 0);
  assert.ok(best.sampleExplanations.length > 0);

  // Test single & batch predictions
  const bundle = artifacts[best.id];
  const single = predictSingleRecord(bundle, {
    Pclass: 1,
    Sex: 'female',
    Age: 28,
    SibSp: 0,
    Parch: 0,
    Fare: 120,
    Embarked: 'C',
  });
  assert.equal(single.taskType, 'classification');
  assert.ok(single.confidence !== null && single.confidence >= 0 && single.confidence <= 1);
  assert.ok(single.explanation.narrative.length > 0);

  const batch = predictBatchRecords(bundle, [
    { Pclass: 1, Sex: 'female', Age: 28, SibSp: 0, Parch: 0, Fare: 120, Embarked: 'C' },
    { Pclass: 3, Sex: 'male', Age: 42, SibSp: 0, Parch: 0, Fare: 8.5, Embarked: 'S' },
  ]);
  assert.equal(batch.length, 2);
  assert.ok('predicted_target' in batch[0]);
});

test('Regression workflow trains all 6 regressors, computes R2/RMSE/MAE, and runs Optuna tuning', () => {
  const housing = SAMPLE_DATASETS[3];
  const ds = profileDataset(housing.name, housing.filename, housing.generateCsv());
  const config: PreprocessingConfig = {
    targetColumn: 'SalePriceUSD',
    taskType: 'regression',
    selectedFeatures: [
      'SqFtLiving',
      'Bedrooms',
      'Bathrooms',
      'LotSizeSqFt',
      'YearBuilt',
      'Neighborhood',
      'GarageCars',
    ],
    dropDuplicates: true,
    numericalImputation: 'median',
    categoricalImputation: 'most_frequent',
    encoding: 'onehot',
    scaling: 'standard',
    featureSelection: 'all',
    topKFeatures: 8,
    testSize: 0.2,
    cvFolds: 3,
    stratified: false,
    handleImbalance: false,
    randomSeed: 42,
  };

  const { experiment, artifacts } = runAutoMlExperiment(
    ds,
    config,
    [
      'linear_regression',
      'ridge_regression',
      'lasso_regression',
      'decision_tree_reg',
      'random_forest_reg',
      'gradient_boosting_reg',
    ],
    { runOptuna: false }
  );

  assert.equal(experiment.taskType, 'regression');
  assert.equal(experiment.models.length, 6);
  const best = experiment.models[0];
  const rm = best.metrics as RegressionMetrics;
  assert.ok(rm.r2 > 0.75, `Expected strong R2 on housing prices, got ${rm.r2}`);
  assert.ok(rm.rmse > 0);
  assert.ok(rm.mae > 0);

  const bundle = artifacts[best.id];
  const pred = predictSingleRecord(bundle, {
    SqFtLiving: 2400,
    Bedrooms: 4,
    Bathrooms: 3,
    LotSizeSqFt: 6500,
    YearBuilt: 2012,
    Neighborhood: 'Waterfront',
    GarageCars: 2,
  });
  assert.equal(pred.taskType, 'regression');
  assert.ok(typeof pred.prediction === 'number' && pred.prediction > 200000);

  // Also test standalone Optuna call
  const { rows } = parseCsvRows(ds.rawCsv);
  const { trainRows, testRows } = cleanAndSplitRows(rows, config);
  const opt = runOptunaOptimization(
    'ridge_regression',
    trainRows,
    testRows,
    ds.columnProfiles,
    config,
    5
  );
  assert.equal(opt.trials.length, 5);
});

test('REST API endpoints handle uploads, predictions, and invalid inputs gracefully', async () => {
  const app = express();
  app.use(express.json());
  app.use('/api', createApiRouter());

  const server = http.createServer(app);
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const addr = server.address() as { port: number };
  const baseUrl = `http://127.0.0.1:${addr.port}`;

  try {
    const healthRes = await fetch(`${baseUrl}/api/health`);
    assert.equal(healthRes.status, 200);

    const badUpload = await fetch(`${baseUrl}/api/datasets/upload`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ csvText: '', filename: 'bad.csv' }),
    });
    assert.equal(badUpload.status, 400);

    const missingModel = await fetch(`${baseUrl}/api/models/nonexistent/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ input: {} }),
    });
    assert.equal(missingModel.status, 404);
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
});
