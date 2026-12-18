import { DatabaseSync } from 'node:sqlite';
import path from 'node:path';
import fs from 'node:fs';
import {
  DatasetRecord,
  DatasetSummary,
  ExperimentRecord,
  TrainedModelSummary,
} from '../ml/types.ts';

const DATA_DIR = path.resolve(process.cwd(), 'data');
if (!fs.existsSync(DATA_DIR)) {
  fs.mkdirSync(DATA_DIR, { recursive: true });
}

const DB_PATH = path.join(DATA_DIR, 'modelforge.db');

export interface DatabaseSettings {
  defaultSeed: number;
  defaultCvFolds: number;
  defaultTestSize: number;
  defaultOptunaTrials: number;
  mlflowExperimentName: string;
}

class ModelForgeDatabase {
  private db: DatabaseSync;

  constructor(dbPath: string = DB_PATH) {
    this.db = new DatabaseSync(dbPath);
    this.db.exec('PRAGMA journal_mode = WAL;');
    this.db.exec('PRAGMA foreign_keys = ON;');
    this.initSchema();
  }

  private initSchema(): void {
    this.db.exec(`
      CREATE TABLE IF NOT EXISTS datasets (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        filename TEXT NOT NULL,
        created_at TEXT NOT NULL,
        rows INTEGER NOT NULL,
        columns INTEGER NOT NULL,
        memory_bytes INTEGER NOT NULL,
        column_profiles_json TEXT NOT NULL,
        quality_report_json TEXT NOT NULL,
        preview_rows_json TEXT NOT NULL,
        raw_csv TEXT NOT NULL
      );

      CREATE TABLE IF NOT EXISTS experiments (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        dataset_id TEXT NOT NULL,
        dataset_name TEXT NOT NULL,
        task_type TEXT NOT NULL,
        target_column TEXT NOT NULL,
        config_json TEXT NOT NULL,
        best_model_id TEXT NOT NULL,
        best_algorithm_name TEXT NOT NULL,
        best_score_label TEXT NOT NULL,
        best_score_value REAL NOT NULL,
        status TEXT NOT NULL,
        created_at TEXT NOT NULL,
        optimization_json TEXT,
        FOREIGN KEY (dataset_id) REFERENCES datasets(id) ON DELETE CASCADE
      );

      CREATE TABLE IF NOT EXISTS models (
        id TEXT PRIMARY KEY,
        experiment_id TEXT NOT NULL,
        dataset_id TEXT NOT NULL,
        dataset_name TEXT NOT NULL,
        version TEXT NOT NULL,
        algorithm_id TEXT NOT NULL,
        algorithm_name TEXT NOT NULL,
        task_type TEXT NOT NULL,
        target_column TEXT NOT NULL,
        summary_json TEXT NOT NULL,
        artifact_json TEXT NOT NULL,
        mlflow_run_id TEXT NOT NULL,
        created_at TEXT NOT NULL,
        FOREIGN KEY (experiment_id) REFERENCES experiments(id) ON DELETE CASCADE
      );

      CREATE TABLE IF NOT EXISTS predictions_log (
        id TEXT PRIMARY KEY,
        model_id TEXT NOT NULL,
        mode TEXT NOT NULL,
        input_count INTEGER NOT NULL,
        created_at TEXT NOT NULL
      );

      CREATE TABLE IF NOT EXISTS settings (
        key TEXT PRIMARY KEY,
        value_json TEXT NOT NULL
      );
    `);
  }

  saveDataset(ds: DatasetRecord): void {
    const stmt = this.db.prepare(`
      INSERT OR REPLACE INTO datasets (
        id, name, filename, created_at, rows, columns, memory_bytes,
        column_profiles_json, quality_report_json, preview_rows_json, raw_csv
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    `);
    stmt.run(
      ds.id,
      ds.name,
      ds.filename,
      ds.createdAt,
      ds.rows,
      ds.columns,
      ds.memoryBytes,
      JSON.stringify(ds.columnProfiles),
      JSON.stringify(ds.qualityReport),
      JSON.stringify(ds.previewRows),
      ds.rawCsv
    );
  }

  listDatasets(): DatasetSummary[] {
    const rows = this.db
      .prepare(`
        SELECT id, name, filename, created_at, rows, columns, memory_bytes, quality_report_json
        FROM datasets
        ORDER BY created_at DESC
      `)
      .all() as Array<{
      id: string;
      name: string;
      filename: string;
      created_at: string;
      rows: number;
      columns: number;
      memory_bytes: number;
      quality_report_json: string;
    }>;

    return rows.map((r) => {
      const q = JSON.parse(r.quality_report_json);
      return {
        id: r.id,
        name: r.name,
        filename: r.filename,
        createdAt: r.created_at,
        rows: r.rows,
        columns: r.columns,
        memoryBytes: r.memory_bytes,
        qualityScore: q.overallScore,
        duplicateRows: q.duplicateRows,
        missingPct: q.missingPct,
        numericalColumns: q.numericalColumns,
        categoricalColumns: q.categoricalColumns,
      };
    });
  }

  getDataset(id: string): DatasetRecord | null {
    const row = this.db
      .prepare(`SELECT * FROM datasets WHERE id = ?`)
      .get(id) as
      | {
          id: string;
          name: string;
          filename: string;
          created_at: string;
          rows: number;
          columns: number;
          memory_bytes: number;
          column_profiles_json: string;
          quality_report_json: string;
          preview_rows_json: string;
          raw_csv: string;
        }
      | undefined;

    if (!row) return null;
    return {
      id: row.id,
      name: row.name,
      filename: row.filename,
      createdAt: row.created_at,
      rows: row.rows,
      columns: row.columns,
      memoryBytes: row.memory_bytes,
      columnProfiles: JSON.parse(row.column_profiles_json),
      qualityReport: JSON.parse(row.quality_report_json),
      previewRows: JSON.parse(row.preview_rows_json),
      rawCsv: row.raw_csv,
    };
  }

  deleteDataset(id: string): boolean {
    const res = this.db.prepare(`DELETE FROM datasets WHERE id = ?`).run(id);
    return Number(res.changes) > 0;
  }

  saveExperiment(exp: ExperimentRecord, modelArtifacts: Record<string, unknown>): void {
    const insertExp = this.db.prepare(`
      INSERT OR REPLACE INTO experiments (
        id, name, dataset_id, dataset_name, task_type, target_column,
        config_json, best_model_id, best_algorithm_name, best_score_label,
        best_score_value, status, created_at, optimization_json
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    `);
    insertExp.run(
      exp.id,
      exp.name,
      exp.datasetId,
      exp.datasetName,
      exp.taskType,
      exp.targetColumn,
      JSON.stringify(exp.config),
      exp.bestModelId,
      exp.bestAlgorithmName,
      exp.bestScoreLabel,
      exp.bestScoreValue,
      exp.status,
      exp.createdAt,
      exp.optimizationResult ? JSON.stringify(exp.optimizationResult) : null
    );

    const insertModel = this.db.prepare(`
      INSERT OR REPLACE INTO models (
        id, experiment_id, dataset_id, dataset_name, version, algorithm_id,
        algorithm_name, task_type, target_column, summary_json, artifact_json,
        mlflow_run_id, created_at
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    `);

    for (const model of exp.models) {
      const artifact = modelArtifacts[model.id];
      insertModel.run(
        model.id,
        model.experimentId,
        model.datasetId,
        model.datasetName,
        model.version,
        model.algorithmId,
        model.algorithmName,
        model.taskType,
        model.targetColumn,
        JSON.stringify(model),
        JSON.stringify(artifact),
        model.mlflowRunId,
        model.createdAt
      );
    }
  }

  listExperiments(): ExperimentRecord[] {
    const expRows = this.db
      .prepare(`SELECT * FROM experiments ORDER BY created_at DESC`)
      .all() as Array<{
      id: string;
      name: string;
      dataset_id: string;
      dataset_name: string;
      task_type: 'classification' | 'regression';
      target_column: string;
      config_json: string;
      best_model_id: string;
      best_algorithm_name: string;
      best_score_label: string;
      best_score_value: number;
      status: 'completed' | 'failed';
      created_at: string;
      optimization_json: string | null;
    }>;

    return expRows.map((row) => {
      const modelRows = this.db
        .prepare(`SELECT summary_json FROM models WHERE experiment_id = ?`)
        .all(row.id) as Array<{ summary_json: string }>;
      const models = modelRows
        .map((m) => JSON.parse(m.summary_json) as TrainedModelSummary)
        .sort((a, b) => b.compositeRankScore - a.compositeRankScore);

      return {
        id: row.id,
        name: row.name,
        datasetId: row.dataset_id,
        datasetName: row.dataset_name,
        taskType: row.task_type,
        targetColumn: row.target_column,
        config: JSON.parse(row.config_json),
        bestModelId: row.best_model_id,
        bestAlgorithmName: row.best_algorithm_name,
        bestScoreLabel: row.best_score_label,
        bestScoreValue: row.best_score_value,
        status: row.status,
        createdAt: row.created_at,
        models,
        optimizationResult: row.optimization_json ? JSON.parse(row.optimization_json) : undefined,
      };
    });
  }

  getExperiment(id: string): ExperimentRecord | null {
    const all = this.listExperiments();
    return all.find((e) => e.id === id) ?? null;
  }

  updateExperimentOptimization(
    experimentId: string,
    optimizationResult: unknown,
    newBestModel: TrainedModelSummary,
    newArtifact: unknown
  ): void {
    const expRow = this.db
      .prepare(`SELECT * FROM experiments WHERE id = ?`)
      .get(experimentId) as { best_score_label: string } | undefined;
    if (!expRow) return;

    this.db
      .prepare(
        `UPDATE models SET summary_json = json_set(summary_json, '$.isBestInExperiment', json('false')) WHERE experiment_id = ?`
      )
      .run(experimentId);

    this.db
      .prepare(`
        INSERT OR REPLACE INTO models (
          id, experiment_id, dataset_id, dataset_name, version, algorithm_id,
          algorithm_name, task_type, target_column, summary_json, artifact_json,
          mlflow_run_id, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
      `)
      .run(
        newBestModel.id,
        newBestModel.experimentId,
        newBestModel.datasetId,
        newBestModel.datasetName,
        newBestModel.version,
        newBestModel.algorithmId,
        newBestModel.algorithmName,
        newBestModel.taskType,
        newBestModel.targetColumn,
        JSON.stringify(newBestModel),
        JSON.stringify(newArtifact),
        newBestModel.mlflowRunId,
        newBestModel.createdAt
      );

    this.db
      .prepare(`
        UPDATE experiments
        SET best_model_id = ?, best_algorithm_name = ?, best_score_value = ?, optimization_json = ?
        WHERE id = ?
      `)
      .run(
        newBestModel.id,
        newBestModel.algorithmName,
        newBestModel.compositeRankScore,
        JSON.stringify(optimizationResult),
        experimentId
      );
  }

  listModels(): TrainedModelSummary[] {
    const rows = this.db
      .prepare(`SELECT summary_json FROM models ORDER BY created_at DESC`)
      .all() as Array<{ summary_json: string }>;
    return rows.map((r) => JSON.parse(r.summary_json) as TrainedModelSummary);
  }

  getNextModelVersion(algorithmId: string, datasetId: string): string {
    const row = this.db
      .prepare(`SELECT COUNT(*) as cnt FROM models WHERE algorithm_id = ? AND dataset_id = ?`)
      .get(algorithmId, datasetId) as { cnt: number };
    return `v${(row?.cnt ?? 0) + 1}.0`;
  }

  getModelWithArtifact(id: string): { summary: TrainedModelSummary; artifact: unknown } | null {
    const row = this.db
      .prepare(`SELECT summary_json, artifact_json FROM models WHERE id = ?`)
      .get(id) as { summary_json: string; artifact_json: string } | undefined;
    if (!row) return null;
    return {
      summary: JSON.parse(row.summary_json),
      artifact: JSON.parse(row.artifact_json),
    };
  }

  deleteModel(id: string): boolean {
    const res = this.db.prepare(`DELETE FROM models WHERE id = ?`).run(id);
    return Number(res.changes) > 0;
  }

  logPrediction(id: string, modelId: string, mode: 'single' | 'batch', inputCount: number): void {
    this.db
      .prepare(
        `INSERT INTO predictions_log (id, model_id, mode, input_count, created_at) VALUES (?, ?, ?, ?, ?)`
      )
      .run(id, modelId, mode, inputCount, new Date().toISOString());
  }

  getPredictionCount(): number {
    const row = this.db
      .prepare(`SELECT COALESCE(SUM(input_count), 0) as total FROM predictions_log`)
      .get() as { total: number };
    return row?.total ?? 0;
  }

  getSettings(): DatabaseSettings {
    const row = this.db
      .prepare(`SELECT value_json FROM settings WHERE key = 'app_settings'`)
      .get() as { value_json: string } | undefined;
    if (row) {
      return JSON.parse(row.value_json);
    }
    return {
      defaultSeed: 42,
      defaultCvFolds: 5,
      defaultTestSize: 0.2,
      defaultOptunaTrials: 12,
      mlflowExperimentName: 'modelforge-automl',
    };
  }

  saveSettings(settings: DatabaseSettings): void {
    this.db
      .prepare(`INSERT OR REPLACE INTO settings (key, value_json) VALUES ('app_settings', ?)`)
      .run(JSON.stringify(settings));
  }

  close(): void {
    this.db.close();
  }
}

export const db = new ModelForgeDatabase();
export { ModelForgeDatabase };
