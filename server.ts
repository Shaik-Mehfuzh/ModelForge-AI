import express from 'express';
import path from 'node:path';
import fs from 'node:fs';
import { createServer as createViteServer } from 'vite';
import { createApiRouter } from './server/routes/api.ts';
import { db } from './server/db/database.ts';
import { profileDataset, SAMPLE_DATASETS } from './server/ml/csv.ts';
import { runAutoMlExperiment } from './server/ml/trainer.ts';

function seedInitialWorkspaceIfEmpty() {
  const existingDatasets = db.listDatasets();
  if (existingDatasets.length > 0) return;

  // Seed Titanic classification + Housing regression sample datasets & 1 initial AutoML benchmark
  const titanicSpec = SAMPLE_DATASETS[0];
  const housingSpec = SAMPLE_DATASETS[3];

  const titanicDs = profileDataset(
    titanicSpec.name,
    titanicSpec.filename,
    titanicSpec.generateCsv()
  );
  const housingDs = profileDataset(
    housingSpec.name,
    housingSpec.filename,
    housingSpec.generateCsv()
  );

  db.saveDataset(titanicDs);
  db.saveDataset(housingDs);

  const { experiment, artifacts } = runAutoMlExperiment(
    titanicDs,
    {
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
      cvFolds: 5,
      stratified: true,
      handleImbalance: true,
      randomSeed: 42,
    },
    ['logistic_regression', 'random_forest_clf', 'gradient_boosting_clf', 'decision_tree_clf'],
    {
      experimentName: 'Titanic Survival Baseline Benchmark',
      runOptuna: false,
    }
  );
  db.saveExperiment(experiment, artifacts);
}

async function startServer() {
  seedInitialWorkspaceIfEmpty();

  const app = express();
  const PORT = Number(process.env.PORT || 3000);

  app.set('trust proxy', true);
  app.use(express.json({ limit: '20mb' }));
  app.use(express.urlencoded({ extended: true, limit: '20mb' }));

  app.use('/api', createApiRouter());

  const distDir = path.resolve(process.cwd(), 'dist');
  const isProd = process.env.NODE_ENV === 'production' && fs.existsSync(distDir);

  if (isProd) {
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  } else {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`ModelForge AI running on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
