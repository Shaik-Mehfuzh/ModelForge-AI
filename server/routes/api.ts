import express from 'express';
import multer from 'multer';
import crypto from 'node:crypto';
import { db } from '../db/database.ts';
import { profileDataset, parseCsvRows, SAMPLE_DATASETS } from '../ml/csv.ts';
import { generateEdaReport } from '../ml/eda.ts';
import {
  ALGORITHM_CATALOG,
  fitAlgorithm,
  predictClassifierProba,
  predictRegressor,
} from '../ml/algorithms.ts';
import {
  cleanAndSplitRows,
  inferTaskType,
  PreprocessorPipeline,
} from '../ml/preprocessing.ts';
import {
  buildTunedModelFromOptuna,
  predictBatchRecords,
  predictSingleRecord,
  runAutoMlExperiment,
  StoredModelBundle,
} from '../ml/trainer.ts';
import { runOptunaOptimization } from '../ml/optimizer.ts';
import {
  buildHtmlReport,
  buildMarkdownReport,
  buildPortableArtifactBundle,
} from '../ml/report.ts';
import { AlgorithmId, PreprocessingConfig } from '../ml/types.ts';
import Papa from 'papaparse';

const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 15 * 1024 * 1024 },
});

export function createApiRouter() {
  const router = express.Router();

  // Health & Overview
  router.get('/health', (_req, res) => {
    res.json({ status: 'ok', engine: 'ModelForge AutoML Engine' });
  });

  router.get('/overview', (_req, res) => {
    const datasets = db.listDatasets();
    const experiments = db.listExperiments();
    const models = db.listModels();
    const settings = db.getSettings();
    const totalPredictions = db.getPredictionCount();

    const bestModel = models.length
      ? [...models].sort((a, b) => b.compositeRankScore - a.compositeRankScore)[0]
      : null;

    res.json({
      stats: {
        totalDatasets: datasets.length,
        totalExperiments: experiments.length,
        modelsTrained: models.length,
        totalPredictions,
        bestModel,
      },
      datasets,
      recentExperiments: experiments.slice(0, 6),
      sampleCatalog: SAMPLE_DATASETS.map((s) => ({
        key: s.key,
        name: s.name,
        filename: s.filename,
        taskHint: s.taskHint,
        defaultTarget: s.defaultTarget,
        description: s.description,
      })),
      algorithms: ALGORITHM_CATALOG,
      settings,
    });
  });

  // Datasets
  router.get('/datasets', (_req, res) => {
    res.json({ datasets: db.listDatasets() });
  });

  router.get('/datasets/:id', (req, res) => {
    const ds = db.getDataset(req.params.id);
    if (!ds) return res.status(404).json({ error: 'Dataset not found.' });
    const { rawCsv: _omit, ...safeDataset } = ds;
    res.json({ dataset: safeDataset });
  });

  router.post('/datasets/upload', upload.single('file'), (req, res) => {
    try {
      let csvText = '';
      let filename = 'uploaded_dataset.csv';
      let name = '';

      if (req.file) {
        csvText = req.file.buffer.toString('utf8');
        filename = req.file.originalname || filename;
        name = String(req.body?.name || filename.replace(/\.csv$/i, ''));
      } else if (req.body?.csvText) {
        csvText = String(req.body.csvText);
        filename = String(req.body.filename || filename);
        name = String(req.body.name || filename.replace(/\.csv$/i, ''));
      } else {
        return res.status(400).json({ error: 'No CSV file or content provided.' });
      }

      if (!filename.toLowerCase().endsWith('.csv') && !req.body?.csvText) {
        return res.status(400).json({ error: 'Only .csv files are supported.' });
      }

      const record = profileDataset(name.trim() || 'Uploaded Dataset', filename, csvText);
      db.saveDataset(record);
      const { rawCsv: _omit, ...safeDataset } = record;
      res.status(201).json({ dataset: safeDataset });
    } catch (err) {
      res.status(400).json({
        error: err instanceof Error ? err.message : 'Failed to parse and validate CSV.',
      });
    }
  });

  router.post('/datasets/sample/:key', (req, res) => {
    const spec = SAMPLE_DATASETS.find((s) => s.key === req.params.key);
    if (!spec) {
      return res.status(404).json({ error: `Sample dataset '${req.params.key}' not found.` });
    }
    const record = profileDataset(spec.name, spec.filename, spec.generateCsv());
    db.saveDataset(record);
    const { rawCsv: _omit, ...safeDataset } = record;
    res.status(201).json({ dataset: safeDataset });
  });

  router.delete('/datasets/:id', (req, res) => {
    const deleted = db.deleteDataset(req.params.id);
    if (!deleted) return res.status(404).json({ error: 'Dataset not found.' });
    res.json({ deleted: true });
  });

  // Automated EDA
  router.get('/datasets/:id/eda', (req, res) => {
    const ds = db.getDataset(req.params.id);
    if (!ds) return res.status(404).json({ error: 'Dataset not found.' });
    try {
      const eda = generateEdaReport(ds);
      res.json({ eda });
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Failed to generate EDA report.',
      });
    }
  });

  // Preprocessing Preview (Dry Run on Training Fold Only)
  router.post('/pipelines/preview', (req, res) => {
    try {
      const { datasetId, config } = req.body as {
        datasetId: string;
        config: PreprocessingConfig;
      };
      const ds = db.getDataset(datasetId);
      if (!ds) return res.status(404).json({ error: 'Dataset not found.' });

      const { rows } = parseCsvRows(ds.rawCsv);
      const { trainRows, testRows, droppedMissingTargets, droppedDuplicates } =
        cleanAndSplitRows(rows, config);

      const pipeline = new PreprocessorPipeline(config);
      const { X, featureNames, classLabels } = pipeline.fitTransform(
        trainRows,
        ds.columnProfiles
      );

      res.json({
        summary: {
          originalRows: rows.length,
          trainRows: trainRows.length,
          testRows: testRows.length,
          droppedMissingTargets,
          droppedDuplicates,
          inputFeatureCount: config.selectedFeatures.length,
          transformedFeatureCount: featureNames.length,
          transformedFeatureNames: featureNames,
          classLabels,
          sampleTransformedRows: X.slice(0, 6).map((r) =>
            r.map((v) => Number(v.toFixed(3)))
          ),
        },
      });
    } catch (err) {
      res.status(400).json({
        error: err instanceof Error ? err.message : 'Preprocessing preview failed.',
      });
    }
  });

  // Infer task type
  router.get('/datasets/:id/infer-task', (req, res) => {
    const ds = db.getDataset(req.params.id);
    if (!ds) return res.status(404).json({ error: 'Dataset not found.' });
    const target = String(req.query.target || '');
    const taskType = inferTaskType(ds.columnProfiles, target);
    res.json({ target, taskType });
  });

  // Experiments & Training
  router.get('/experiments', (_req, res) => {
    res.json({ experiments: db.listExperiments() });
  });

  router.post('/experiments/train', (req, res) => {
    try {
      const {
        datasetId,
        config,
        selectedAlgorithms,
        experimentName,
        runOptuna,
        optunaTrials,
      } = req.body as {
        datasetId: string;
        config: PreprocessingConfig;
        selectedAlgorithms: AlgorithmId[];
        experimentName?: string;
        runOptuna?: boolean;
        optunaTrials?: number;
      };

      const ds = db.getDataset(datasetId);
      if (!ds) return res.status(404).json({ error: 'Dataset not found.' });

      const { experiment, artifacts } = runAutoMlExperiment(
        ds,
        config,
        selectedAlgorithms,
        { experimentName, runOptuna, optunaTrials }
      );

      db.saveExperiment(experiment, artifacts);
      res.status(201).json({ experiment });
    } catch (err) {
      res.status(400).json({
        error: err instanceof Error ? err.message : 'Model training failed.',
      });
    }
  });

  // Standalone Optuna Hyperparameter Tuning on an existing Experiment
  router.post('/experiments/:id/optimize', (req, res) => {
    try {
      const exp = db.getExperiment(req.params.id);
      if (!exp) return res.status(404).json({ error: 'Experiment not found.' });
      const ds = db.getDataset(exp.datasetId);
      if (!ds) return res.status(404).json({ error: 'Source dataset not found.' });

      const { algorithmId, nTrials } = req.body as {
        algorithmId: AlgorithmId;
        nTrials?: number;
      };
      const { rows } = parseCsvRows(ds.rawCsv);
      const { trainRows, testRows } = cleanAndSplitRows(rows, exp.config);

      const optimizationResult = runOptunaOptimization(
        algorithmId,
        trainRows,
        testRows,
        ds.columnProfiles,
        exp.config,
        Number(nTrials ?? 12)
      );

      const pipeline = new PreprocessorPipeline(exp.config);
      const { X: XTrain, y: yTrain, featureNames, classLabels } = pipeline.fitTransform(
        trainRows,
        ds.columnProfiles
      );
      const XTest = pipeline.transform(testRows);
      const yTest = pipeline.encodeTarget(testRows);
      const numClasses =
        exp.taskType === 'classification' ? Math.max(2, classLabels.length) : 1;

      const tuned = buildTunedModelFromOptuna(
        exp.id,
        ds,
        exp.config,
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

      db.updateExperimentOptimization(
        exp.id,
        optimizationResult,
        tuned.summary,
        tuned.bundle
      );

      res.json({
        optimizationResult,
        tunedModel: tuned.summary,
        experiment: db.getExperiment(exp.id),
      });
    } catch (err) {
      res.status(400).json({
        error: err instanceof Error ? err.message : 'Hyperparameter tuning failed.',
      });
    }
  });

  // Models & Predictions
  router.get('/models', (_req, res) => {
    res.json({ models: db.listModels() });
  });

  router.delete('/models/:id', (req, res) => {
    const deleted = db.deleteModel(req.params.id);
    if (!deleted) return res.status(404).json({ error: 'Model not found.' });
    res.json({ deleted: true });
  });

  router.post('/models/:id/predict', (req, res) => {
    try {
      const record = db.getModelWithArtifact(req.params.id);
      if (!record) return res.status(404).json({ error: 'Model not found.' });

      const bundle = record.artifact as StoredModelBundle;
      const input = (req.body?.input ?? {}) as Record<
        string,
        string | number | boolean | null
      >;
      const result = predictSingleRecord(bundle, input);
      db.logPrediction(`pred_${crypto.randomBytes(5).toString('hex')}`, req.params.id, 'single', 1);
      res.json(result);
    } catch (err) {
      res.status(400).json({
        error: err instanceof Error ? err.message : 'Prediction failed.',
      });
    }
  });

  router.post('/models/:id/predict-batch', upload.single('file'), (req, res) => {
    try {
      const record = db.getModelWithArtifact(req.params.id);
      if (!record) return res.status(404).json({ error: 'Model not found.' });

      let csvText = '';
      if (req.file) csvText = req.file.buffer.toString('utf8');
      else if (req.body?.csvText) csvText = String(req.body.csvText);
      else return res.status(400).json({ error: 'Provide a CSV file for batch predictions.' });

      const parsed = Papa.parse<Record<string, string>>(csvText.trim(), {
        header: true,
        skipEmptyLines: 'greedy',
        transformHeader: (h) => h.trim(),
      });
      if (parsed.data.length === 0) {
        return res.status(400).json({ error: 'Batch CSV contains no data rows.' });
      }

      const cleanRows = parsed.data.map((r) => {
        const out: Record<string, string | number | boolean | null> = {};
        for (const [k, v] of Object.entries(r)) {
          if (v === '' || v === undefined || v === null) out[k] = null;
          else if (/^-?\d+(\.\d+)?$/.test(v.trim())) out[k] = Number(v.trim());
          else out[k] = v.trim();
        }
        return out;
      });

      const bundle = record.artifact as StoredModelBundle;
      const predictions = predictBatchRecords(bundle, cleanRows);
      const outputCsv = Papa.unparse(predictions as Record<string, unknown>[]);
      db.logPrediction(
        `pred_${crypto.randomBytes(5).toString('hex')}`,
        req.params.id,
        'batch',
        predictions.length
      );

      res.json({
        rowCount: predictions.length,
        preview: predictions.slice(0, 50),
        csv: outputCsv,
      });
    } catch (err) {
      res.status(400).json({
        error: err instanceof Error ? err.message : 'Batch prediction failed.',
      });
    }
  });

  // Model Export (Joblib-compatible portable bundle)
  router.get('/models/:id/export', (req, res) => {
    const record = db.getModelWithArtifact(req.params.id);
    if (!record) return res.status(404).json({ error: 'Model not found.' });

    const bundle = buildPortableArtifactBundle(
      record.summary,
      record.artifact as StoredModelBundle
    );
    const safeName = record.summary.algorithmId.replace(/[^a-z0-9_]/gi, '_');
    res.setHeader('Content-Type', 'application/json');
    res.setHeader(
      'Content-Disposition',
      `attachment; filename="modelforge_${safeName}_${record.summary.version}.joblib.json"`
    );
    res.send(JSON.stringify(bundle, null, 2));
  });

  // Automated Report Generation
  router.get('/models/:id/report', (req, res) => {
    const record = db.getModelWithArtifact(req.params.id);
    if (!record) return res.status(404).json({ error: 'Model not found.' });

    const ds = db.getDataset(record.summary.datasetId);
    const exp = db.getExperiment(record.summary.experimentId);
    if (!ds || !exp) {
      return res.status(404).json({ error: 'Associated dataset or experiment not found.' });
    }

    const format = String(req.query.format || 'json').toLowerCase();
    const markdown = buildMarkdownReport(ds, exp, record.summary);
    const html = buildHtmlReport(ds, exp, record.summary);

    if (format === 'html') {
      res.setHeader('Content-Type', 'text/html; charset=utf-8');
      res.setHeader(
        'Content-Disposition',
        `attachment; filename="modelforge_report_${record.summary.id}.html"`
      );
      return res.send(html);
    }

    if (format === 'md' || format === 'markdown') {
      res.setHeader('Content-Type', 'text/markdown; charset=utf-8');
      res.setHeader(
        'Content-Disposition',
        `attachment; filename="modelforge_report_${record.summary.id}.md"`
      );
      return res.send(markdown);
    }

    res.json({ markdown, html });
  });

  // Settings
  router.get('/settings', (_req, res) => {
    res.json({ settings: db.getSettings() });
  });

  router.put('/settings', (req, res) => {
    const current = db.getSettings();
    const next = {
      defaultSeed: Number(req.body?.defaultSeed ?? current.defaultSeed),
      defaultCvFolds: Math.max(2, Math.min(10, Number(req.body?.defaultCvFolds ?? current.defaultCvFolds))),
      defaultTestSize: Math.max(0.1, Math.min(0.4, Number(req.body?.defaultTestSize ?? current.defaultTestSize))),
      defaultOptunaTrials: Math.max(4, Math.min(30, Number(req.body?.defaultOptunaTrials ?? current.defaultOptunaTrials))),
      mlflowExperimentName: String(req.body?.mlflowExperimentName || current.mlflowExperimentName),
    };
    db.saveSettings(next);
    res.json({ settings: next });
  });

  return router;
}
