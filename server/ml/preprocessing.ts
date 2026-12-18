import {
  ColumnProfile,
  PreprocessingConfig,
  TaskType,
} from './types.ts';
import { quantileSorted } from './csv.ts';

export function createSeededRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function shuffleIndices(n: number, rng: () => number): number[] {
  const arr = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}

export interface FittedFeatureSpec {
  rawColumn: string;
  type: 'numerical' | 'categorical';
  imputeValue: number | string;
  // For numerical scaling
  center: number;
  scale: number;
  // For categorical encoding
  categories?: string[];
  outputFeatureNames: string[];
}

export interface SerializedPreprocessor {
  config: PreprocessingConfig;
  featureSpecs: FittedFeatureSpec[];
  selectedOutputMask: boolean[];
  transformedFeatureNames: string[];
  classLabels: string[];
}

/**
 * Leakage-free preprocessing pipeline.
 * Must ONLY be fitted on training rows (`fitTransform`), then applied to validation/test/new rows (`transform`).
 */
export class PreprocessorPipeline {
  private config: PreprocessingConfig;
  private featureSpecs: FittedFeatureSpec[] = [];
  private selectedOutputMask: boolean[] = [];
  private transformedFeatureNames: string[] = [];
  private classLabels: string[] = [];

  constructor(config: PreprocessingConfig) {
    this.config = config;
  }

  fitTransform(
    trainRows: Record<string, string | number | boolean | null>[],
    profiles: ColumnProfile[]
  ): {
    X: number[][];
    y: number[];
    featureNames: string[];
    classLabels: string[];
  } {
    const profileMap = new Map(profiles.map((p) => [p.name, p]));
    const features = this.config.selectedFeatures.filter(
      (f) => f !== this.config.targetColumn
    );

    // 1. Fit target encoding (classification labels)
    if (this.config.taskType === 'classification') {
      const labelSet = new Set<string>();
      for (const r of trainRows) {
        const v = r[this.config.targetColumn];
        if (v !== null && v !== undefined) labelSet.add(String(v));
      }
      this.classLabels = Array.from(labelSet).sort();
    } else {
      this.classLabels = [];
    }

    // 2. Fit imputers, encoders, scalers strictly on trainRows
    this.featureSpecs = [];
    for (const col of features) {
      const prof = profileMap.get(col);
      const isNum = prof?.inferredType === 'numerical';

      if (isNum) {
        const nums = trainRows
          .map((r) => r[col])
          .filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
        const sorted = [...nums].sort((a, b) => a - b);
        const mean =
          nums.length > 0 ? nums.reduce((a, b) => a + b, 0) / nums.length : 0;
        const median = nums.length > 0 ? quantileSorted(sorted, 0.5) : 0;
        const imputeValue =
          this.config.numericalImputation === 'median' ? median : mean;

        const imputed = trainRows.map((r) => {
          const v = r[col];
          return typeof v === 'number' && Number.isFinite(v) ? v : imputeValue;
        });
        const impSorted = [...imputed].sort((a, b) => a - b);

        let center = 0;
        let scale = 1;
        if (this.config.scaling === 'standard') {
          center = imputed.reduce((a, b) => a + b, 0) / Math.max(1, imputed.length);
          const variance =
            imputed.reduce((a, b) => a + (b - center) ** 2, 0) /
            Math.max(1, imputed.length);
          scale = Math.sqrt(variance) || 1;
        } else if (this.config.scaling === 'minmax') {
          const min = impSorted[0] ?? 0;
          const max = impSorted[impSorted.length - 1] ?? 1;
          center = min;
          scale = max - min || 1;
        } else if (this.config.scaling === 'robust') {
          const q25 = quantileSorted(impSorted, 0.25);
          const q50 = quantileSorted(impSorted, 0.5);
          const q75 = quantileSorted(impSorted, 0.75);
          center = q50;
          scale = q75 - q25 || 1;
        }

        this.featureSpecs.push({
          rawColumn: col,
          type: 'numerical',
          imputeValue,
          center,
          scale,
          outputFeatureNames: [col],
        });
      } else {
        // Categorical / boolean
        const counts = new Map<string, number>();
        for (const r of trainRows) {
          const v = r[col];
          if (v !== null && v !== undefined) {
            const s = String(v);
            counts.set(s, (counts.get(s) ?? 0) + 1);
          }
        }
        const sortedCats = Array.from(counts.entries())
          .sort((a, b) => b[1] - a[1])
          .map(([k]) => k);

        const mode = sortedCats[0] ?? 'missing';
        const imputeValue =
          this.config.categoricalImputation === 'constant' ? 'Missing' : mode;

        // Limit one-hot cardinality cleanly to top 15 categories to prevent explosion
        const categories = sortedCats.slice(0, 15);
        if (this.config.categoricalImputation === 'constant' && !categories.includes('Missing')) {
          categories.push('Missing');
        }

        const outputFeatureNames =
          this.config.encoding === 'onehot'
            ? categories.map((cat) => `${col}=${cat}`)
            : [`${col}_ord`];

        this.featureSpecs.push({
          rawColumn: col,
          type: 'categorical',
          imputeValue,
          center: 0,
          scale: 1,
          categories,
          outputFeatureNames,
        });
      }
    }

    // Build raw transformed matrix before feature selection
    const rawMatrix = this.buildTransformedMatrix(trainRows);
    const allNames = this.featureSpecs.flatMap((s) => s.outputFeatureNames);
    const y = this.encodeTarget(trainRows);

    // 3. Feature Selection (strictly computed on trainRows)
    const numCols = allNames.length;
    this.selectedOutputMask = new Array(numCols).fill(true);

    if (this.config.featureSelection === 'variance_threshold') {
      for (let j = 0; j < numCols; j++) {
        const colVals = rawMatrix.map((row) => row[j]);
        const mean = colVals.reduce((a, b) => a + b, 0) / Math.max(1, colVals.length);
        const variance =
          colVals.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(1, colVals.length);
        if (variance < 1e-4) {
          this.selectedOutputMask[j] = false;
        }
      }
    } else if (this.config.featureSelection === 'top_k_f_score') {
      const k = Math.max(1, Math.min(numCols, this.config.topKFeatures));
      const scores = allNames.map((_, j) => {
        const colVals = rawMatrix.map((row) => row[j]);
        return { j, score: Math.abs(correlationScore(colVals, y)) };
      });
      scores.sort((a, b) => b.score - a.score);
      this.selectedOutputMask.fill(false);
      for (let i = 0; i < k; i++) {
        this.selectedOutputMask[scores[i].j] = true;
      }
    }

    // Guarantee at least 1 feature remains selected
    if (!this.selectedOutputMask.some(Boolean) && numCols > 0) {
      this.selectedOutputMask[0] = true;
    }

    this.transformedFeatureNames = allNames.filter((_, j) => this.selectedOutputMask[j]);
    const X = rawMatrix.map((row) => row.filter((_, j) => this.selectedOutputMask[j]));

    return {
      X,
      y,
      featureNames: this.transformedFeatureNames,
      classLabels: this.classLabels,
    };
  }

  transform(rows: Record<string, string | number | boolean | null>[]): number[][] {
    const rawMatrix = this.buildTransformedMatrix(rows);
    return rawMatrix.map((row) => row.filter((_, j) => this.selectedOutputMask[j]));
  }

  encodeTarget(rows: Record<string, string | number | boolean | null>[]): number[] {
    return rows.map((r) => {
      const v = r[this.config.targetColumn];
      if (this.config.taskType === 'classification') {
        const idx = this.classLabels.indexOf(String(v));
        return idx >= 0 ? idx : 0;
      }
      return typeof v === 'number' ? v : Number(v) || 0;
    });
  }

  private buildTransformedMatrix(
    rows: Record<string, string | number | boolean | null>[]
  ): number[][] {
    return rows.map((row) => {
      const out: number[] = [];
      for (const spec of this.featureSpecs) {
        const rawVal = row[spec.rawColumn];
        if (spec.type === 'numerical') {
          const num =
            typeof rawVal === 'number' && Number.isFinite(rawVal)
              ? rawVal
              : typeof rawVal === 'string' && rawVal.trim() !== '' && !Number.isNaN(Number(rawVal))
                ? Number(rawVal)
                : (spec.imputeValue as number);
          const scaled = (num - spec.center) / (spec.scale || 1);
          out.push(Number.isFinite(scaled) ? scaled : 0);
        } else {
          const str =
            rawVal !== null && rawVal !== undefined && String(rawVal).trim() !== ''
              ? String(rawVal)
              : String(spec.imputeValue);
          const cats = spec.categories ?? [];
          if (this.config.encoding === 'onehot') {
            for (const cat of cats) {
              out.push(str === cat ? 1 : 0);
            }
          } else {
            const idx = cats.indexOf(str);
            out.push(idx >= 0 ? idx : cats.length);
          }
        }
      }
      return out;
    });
  }

  getFeatureNames(): string[] {
    return this.transformedFeatureNames;
  }

  getClassLabels(): string[] {
    return this.classLabels;
  }

  toJSON(): SerializedPreprocessor {
    return {
      config: this.config,
      featureSpecs: this.featureSpecs,
      selectedOutputMask: this.selectedOutputMask,
      transformedFeatureNames: this.transformedFeatureNames,
      classLabels: this.classLabels,
    };
  }

  static fromJSON(data: SerializedPreprocessor): PreprocessorPipeline {
    const p = new PreprocessorPipeline(data.config);
    p.featureSpecs = data.featureSpecs;
    p.selectedOutputMask = data.selectedOutputMask;
    p.transformedFeatureNames = data.transformedFeatureNames;
    p.classLabels = data.classLabels;
    return p;
  }
}

function correlationScore(xs: number[], ys: number[]): number {
  const n = xs.length;
  if (n < 2) return 0;
  const mx = xs.reduce((a, b) => a + b, 0) / n;
  const my = ys.reduce((a, b) => a + b, 0) / n;
  let num = 0;
  let dx2 = 0;
  let dy2 = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - mx;
    const dy = ys[i] - my;
    num += dx * dy;
    dx2 += dx * dx;
    dy2 += dy * dy;
  }
  const den = Math.sqrt(dx2 * dy2);
  return den < 1e-12 ? 0 : num / den;
}

export function cleanAndSplitRows(
  rows: Record<string, string | number | boolean | null>[],
  config: PreprocessingConfig
): {
  trainRows: Record<string, string | number | boolean | null>[];
  testRows: Record<string, string | number | boolean | null>[];
  droppedMissingTargets: number;
  droppedDuplicates: number;
} {
  // Drop rows where target itself is missing
  const validTargetRows = rows.filter((r) => {
    const t = r[config.targetColumn];
    if (t === null || t === undefined) return false;
    if (config.taskType === 'regression') {
      const n = typeof t === 'number' ? t : Number(t);
      return Number.isFinite(n);
    }
    return String(t).trim() !== '';
  });
  const droppedMissingTargets = rows.length - validTargetRows.length;

  let cleaned = validTargetRows;
  let droppedDuplicates = 0;
  if (config.dropDuplicates) {
    const seen = new Set<string>();
    const deduped: typeof validTargetRows = [];
    for (const r of validTargetRows) {
      const sig = Object.values(r)
        .map((v) => String(v ?? '__NULL__'))
        .join('\u0001');
      if (!seen.has(sig)) {
        seen.add(sig);
        deduped.push(r);
      } else {
        droppedDuplicates += 1;
      }
    }
    cleaned = deduped;
  }

  if (cleaned.length < 8) {
    throw new Error('Fewer than 8 valid rows remain after removing missing targets/duplicates.');
  }

  const rng = createSeededRng(config.randomSeed);
  const testRatio = Math.max(0.1, Math.min(0.4, config.testSize));

  if (config.taskType === 'classification' && config.stratified) {
    const byClass = new Map<string, number[]>();
    cleaned.forEach((r, idx) => {
      const k = String(r[config.targetColumn]);
      const arr = byClass.get(k) ?? [];
      arr.push(idx);
      byClass.set(k, arr);
    });
    const trainIndices: number[] = [];
    const testIndices: number[] = [];
    for (const indices of byClass.values()) {
      const perm = shuffleIndices(indices.length, rng).map((p) => indices[p]);
      const nTest = Math.max(1, Math.round(perm.length * testRatio));
      const boundedTest = Math.min(perm.length - 1, nTest);
      for (let i = 0; i < perm.length; i++) {
        if (i < boundedTest) testIndices.push(perm[i]);
        else trainIndices.push(perm[i]);
      }
    }
    return {
      trainRows: trainIndices.map((i) => cleaned[i]),
      testRows: testIndices.map((i) => cleaned[i]),
      droppedMissingTargets,
      droppedDuplicates,
    };
  }

  const perm = shuffleIndices(cleaned.length, rng);
  const nTest = Math.max(2, Math.round(cleaned.length * testRatio));
  const testSet = new Set(perm.slice(0, nTest));
  const trainRows: typeof cleaned = [];
  const testRows: typeof cleaned = [];
  cleaned.forEach((r, idx) => {
    if (testSet.has(idx)) testRows.push(r);
    else trainRows.push(r);
  });

  return { trainRows, testRows, droppedMissingTargets, droppedDuplicates };
}

export function createKFoldIndices(
  n: number,
  k: number,
  taskType: TaskType,
  yLabels: (string | number)[],
  stratified: boolean,
  seed: number
): { trainIdx: number[]; valIdx: number[] }[] {
  const folds = Math.max(2, Math.min(k, Math.floor(n / 2)));
  const rng = createSeededRng(seed + 17);
  const buckets: number[][] = Array.from({ length: folds }, () => []);

  if (taskType === 'classification' && stratified) {
    const byClass = new Map<string, number[]>();
    for (let i = 0; i < n; i++) {
      const label = String(yLabels[i]);
      const arr = byClass.get(label) ?? [];
      arr.push(i);
      byClass.set(label, arr);
    }
    let cursor = 0;
    for (const idxs of byClass.values()) {
      const perm = shuffleIndices(idxs.length, rng).map((p) => idxs[p]);
      for (const idx of perm) {
        buckets[cursor % folds].push(idx);
        cursor += 1;
      }
    }
  } else {
    const perm = shuffleIndices(n, rng);
    perm.forEach((idx, pos) => {
      buckets[pos % folds].push(idx);
    });
  }

  return buckets.map((valIdx, foldId) => {
    const trainIdx: number[] = [];
    for (let f = 0; f < folds; f++) {
      if (f !== foldId) trainIdx.push(...buckets[f]);
    }
    return { trainIdx, valIdx };
  });
}

export function inferTaskType(
  profiles: ColumnProfile[],
  targetColumn: string
): TaskType {
  const prof = profiles.find((p) => p.name === targetColumn);
  if (!prof) return 'classification';
  if (prof.inferredType !== 'numerical') return 'classification';
  if (prof.uniqueCount <= 12 && Number.isInteger(prof.min ?? 0) && Number.isInteger(prof.max ?? 0)) {
    return 'classification';
  }
  return 'regression';
}
