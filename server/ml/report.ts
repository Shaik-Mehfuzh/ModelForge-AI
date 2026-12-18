import {
  ClassificationMetrics,
  DatasetRecord,
  ExperimentRecord,
  RegressionMetrics,
  TrainedModelSummary,
} from './types.ts';
import { StoredModelBundle } from './trainer.ts';

function escapeHtml(text: string): string {
  return text
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
}

export function buildMarkdownReport(
  dataset: DatasetRecord,
  experiment: ExperimentRecord,
  model: TrainedModelSummary
): string {
  const q = dataset.qualityReport;
  const lines: string[] = [
    `# ModelForge AI — Automated ML Evaluation Report`,
    ``,
    `Generated: ${new Date().toISOString()}`,
    `Experiment: ${experiment.name} (${experiment.id})`,
    `MLflow Run ID: ${model.mlflowRunId}`,
    ``,
    `## 1. Dataset Overview`,
    `- Dataset: ${dataset.name} (${dataset.filename})`,
    `- Dimensions: ${dataset.rows} rows × ${dataset.columns} columns`,
    `- Memory Footprint: ${(dataset.memoryBytes / 1024).toFixed(1)} KB`,
    `- Numerical Features: ${q.numericalColumns} | Categorical Features: ${q.categoricalColumns}`,
    ``,
    `## 2. Data Quality Analysis`,
    `- Overall Quality Score: ${q.overallScore} / 100`,
    `- Missing Cells: ${q.missingCells} (${q.missingPct}%)`,
    `- Duplicate Rows: ${q.duplicateRows}`,
    `- IQR Outliers Detected: ${q.totalOutliers}`,
    ``,
    `### Warnings & Recommendations`,
    ...(q.warnings.length > 0 ? q.warnings.map((w) => `- Warning: ${w}`) : ['- No critical structural warnings detected.']),
    ...q.recommendations.map((r) => `- Recommendation: ${r}`),
    ``,
    `## 3. Preprocessing & Leakage Prevention`,
    `- Task Type: ${experiment.taskType}`,
    `- Target Column: ${experiment.targetColumn}`,
    `- Train/Test Split: ${(1 - experiment.config.testSize) * 100}% / ${experiment.config.testSize * 100}% (Stratified: ${experiment.config.stratified ? 'Yes' : 'No'}, Seed: ${experiment.config.randomSeed})`,
    `- Cross-Validation Folds: ${experiment.config.cvFolds}`,
    `- Numerical Imputation: ${experiment.config.numericalImputation} | Scaling: ${experiment.config.scaling}`,
    `- Categorical Imputation: ${experiment.config.categoricalImputation} | Encoding: ${experiment.config.encoding}`,
    `- Feature Selection: ${experiment.config.featureSelection}`,
    ``,
    `## 4. Models Trained & Performance Comparison`,
  ];

  if (experiment.taskType === 'classification') {
    lines.push(`| Rank | Model | CV Score | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Composite |`);
    lines.push(`|---:|---|---:|---:|---:|---:|---:|---:|---:|`);
    experiment.models.forEach((m, idx) => {
      const cm = m.metrics as ClassificationMetrics;
      lines.push(
        `| ${idx + 1} | ${m.algorithmName} | ${m.cvMeanScore.toFixed(4)} | ${cm.accuracy.toFixed(4)} | ${cm.precision.toFixed(4)} | ${cm.recall.toFixed(4)} | ${cm.f1Score.toFixed(4)} | ${cm.rocAuc !== null ? cm.rocAuc.toFixed(4) : 'N/A'} | ${m.compositeRankScore.toFixed(4)} |`
      );
    });
  } else {
    lines.push(`| Rank | Model | CV Score | R² | Adjusted R² | RMSE | MAE | MSE | Composite |`);
    lines.push(`|---:|---|---:|---:|---:|---:|---:|---:|---:|`);
    experiment.models.forEach((m, idx) => {
      const rm = m.metrics as RegressionMetrics;
      lines.push(
        `| ${idx + 1} | ${m.algorithmName} | ${m.cvMeanScore.toFixed(4)} | ${rm.r2.toFixed(4)} | ${rm.adjustedR2.toFixed(4)} | ${rm.rmse.toFixed(4)} | ${rm.mae.toFixed(4)} | ${rm.mse.toFixed(4)} | ${m.compositeRankScore.toFixed(4)} |`
      );
    });
  }

  lines.push(
    ``,
    `## 5. Selected Model (${model.algorithmName} · ${model.version})`,
    `- Hyperparameters: \`${JSON.stringify(model.hyperparameters)}\``,
    `- Training Samples: ${model.trainRows} | Held-out Test Samples: ${model.testRows}`,
    ``,
    `## 6. Top Important Features (Mean |SHAP|)`,
    ...model.shapSummary
      .slice(0, 8)
      .map((s, idx) => `${idx + 1}. **${s.feature}** — Mean |SHAP|: ${s.meanAbsShap.toFixed(4)} (${s.correlationSign} direction)`),
    ``,
    `## 7. Limitations & Engineering Next Steps`,
    `- Ensure incoming production features match the trained schema (${model.rawFeatureColumns.join(', ')}).`,
    `- Monitor data drift on top SHAP features (${model.shapSummary.slice(0, 3).map((s) => s.rawFeature).join(', ')}).`,
    `- Re-run cross-validated hyperparameter tuning when dataset volume grows substantially.`
  );

  return lines.join('\n');
}

export function buildHtmlReport(
  dataset: DatasetRecord,
  experiment: ExperimentRecord,
  model: TrainedModelSummary
): string {
  const q = dataset.qualityReport;
  const rowsHtml = experiment.models
    .map((m, idx) => {
      if (experiment.taskType === 'classification') {
        const cm = m.metrics as ClassificationMetrics;
        return `<tr>
          <td>${idx + 1}</td>
          <td><strong>${escapeHtml(m.algorithmName)}</strong></td>
          <td>${m.cvMeanScore.toFixed(4)}</td>
          <td>${cm.accuracy.toFixed(4)}</td>
          <td>${cm.precision.toFixed(4)}</td>
          <td>${cm.recall.toFixed(4)}</td>
          <td>${cm.f1Score.toFixed(4)}</td>
          <td>${cm.rocAuc !== null ? cm.rocAuc.toFixed(4) : 'N/A'}</td>
          <td><strong>${m.compositeRankScore.toFixed(4)}</strong></td>
        </tr>`;
      }
      const rm = m.metrics as RegressionMetrics;
      return `<tr>
        <td>${idx + 1}</td>
        <td><strong>${escapeHtml(m.algorithmName)}</strong></td>
        <td>${m.cvMeanScore.toFixed(4)}</td>
        <td>${rm.r2.toFixed(4)}</td>
        <td>${rm.rmse.toFixed(4)}</td>
        <td>${rm.mae.toFixed(4)}</td>
        <td>${rm.mse.toFixed(4)}</td>
        <td><strong>${m.compositeRankScore.toFixed(4)}</strong></td>
      </tr>`;
    })
    .join('\n');

  const shapRows = model.shapSummary
    .slice(0, 10)
    .map(
      (s, i) => `<tr>
        <td>${i + 1}</td>
        <td>${escapeHtml(s.feature)}</td>
        <td>${s.meanAbsShap.toFixed(4)}</td>
        <td>${s.correlationSign}</td>
      </tr>`
    )
    .join('\n');

  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>ModelForge AI Report — ${escapeHtml(dataset.name)}</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: #0f172a; max-width: 960px; margin: 40px auto; padding: 0 24px; line-height: 1.6; }
  h1, h2 { color: #0f172a; border-bottom: 1px solid #e2e8f0; padding-bottom: 8px; }
  .grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin: 20px 0; }
  .stat { border: 1px solid #e2e8f0; border-radius: 8px; padding: 14px; background: #f8fafc; }
  .stat .label { font-size: 12px; color: #64748b; }
  .stat .val { font-size: 20px; font-weight: 700; margin-top: 4px; font-variant-numeric: tabular-nums; }
  table { width: 100%; border-collapse: collapse; margin: 16px 0; font-size: 13px; }
  th, td { border: 1px solid #e2e8f0; padding: 8px 10px; text-align: left; font-variant-numeric: tabular-nums; }
  th { background: #f1f5f9; }
</style>
</head>
<body>
  <h1>ModelForge AI — AutoML Audit Report</h1>
  <p>Dataset: <strong>${escapeHtml(dataset.name)}</strong> · Target: <strong>${escapeHtml(experiment.targetColumn)}</strong> (${experiment.taskType}) · Selected Model: <strong>${escapeHtml(model.algorithmName)} (${model.version})</strong></p>

  <div class="grid">
    <div class="stat"><div class="label">Rows / Columns</div><div class="val">${dataset.rows} / ${dataset.columns}</div></div>
    <div class="stat"><div class="label">Data Quality Score</div><div class="val">${q.overallScore} / 100</div></div>
    <div class="stat"><div class="label">Models Evaluated</div><div class="val">${experiment.models.length}</div></div>
    <div class="stat"><div class="label">Composite Rank</div><div class="val">${model.compositeRankScore.toFixed(4)}</div></div>
  </div>

  <h2>Model Comparison Leaderboard</h2>
  <table>
    <thead>
      ${
        experiment.taskType === 'classification'
          ? '<tr><th>Rank</th><th>Algorithm</th><th>CV Score</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>ROC-AUC</th><th>Composite</th></tr>'
          : '<tr><th>Rank</th><th>Algorithm</th><th>CV Score</th><th>R²</th><th>RMSE</th><th>MAE</th><th>MSE</th><th>Composite</th></tr>'
      }
    </thead>
    <tbody>${rowsHtml}</tbody>
  </table>

  <h2>Top Global Feature Importance (SHAP)</h2>
  <table>
    <thead><tr><th>#</th><th>Feature</th><th>Mean |SHAP|</th><th>Direction</th></tr></thead>
    <tbody>${shapRows}</tbody>
  </table>

  <h2>Data Quality & Recommendations</h2>
  <ul>
    ${q.recommendations.map((r) => `<li>${escapeHtml(r)}</li>`).join('')}
  </ul>
</body>
</html>`;
}

export function buildPortableArtifactBundle(
  model: TrainedModelSummary,
  bundle: StoredModelBundle
) {
  return {
    format: 'modelforge-portable-bundle-v1',
    joblibCompatibleSchema: true,
    exportedAt: new Date().toISOString(),
    metadata: {
      modelId: model.id,
      version: model.version,
      algorithmId: model.algorithmId,
      algorithmName: model.algorithmName,
      taskType: model.taskType,
      targetColumn: model.targetColumn,
      mlflowRunId: model.mlflowRunId,
      hyperparameters: model.hyperparameters,
      metrics: model.metrics,
    },
    pipeline: bundle.preprocessor,
    fittedWeightsAndTrees: bundle.model,
  };
}
