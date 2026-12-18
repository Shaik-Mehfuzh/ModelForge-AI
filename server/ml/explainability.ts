import { ShapExplanation, ShapFeatureSummary } from './types.ts';
import {
  FittedModelArtifact,
  predictClassifierProba,
  predictRegressor,
} from './algorithms.ts';
import { createSeededRng } from './preprocessing.ts';

function rawFeatureOf(transformedName: string): string {
  const eqIdx = transformedName.indexOf('=');
  if (eqIdx > 0) return transformedName.slice(0, eqIdx);
  if (transformedName.endsWith('_ord')) return transformedName.slice(0, -4);
  return transformedName;
}

function modelScalarOutput(artifact: FittedModelArtifact, X: number[][]): number[] {
  if (artifact.taskType === 'regression') {
    return predictRegressor(artifact, X);
  }
  const { probabilities } = predictClassifierProba(artifact, X);
  const posIdx = artifact.numClasses >= 2 ? 1 : 0;
  return probabilities.map((p) => p[posIdx] ?? p[0] ?? 0.5);
}

/**
 * Computes exact LinearSHAP for linear models and Kernel/Coalition Shapley values
 * for non-linear tree, forest, boosting, SVM, and KNN pipelines.
 */
export function computeInstanceShap(
  artifact: FittedModelArtifact,
  row: number[],
  backgroundX: number[][],
  featureNames: string[],
  classLabels: string[],
  rawInputRow?: Record<string, string | number | boolean | null>,
  seed = 42
): ShapExplanation {
  const p = featureNames.length;
  const bgSample = backgroundX.slice(0, Math.min(40, backgroundX.length));
  const bgPreds = modelScalarOutput(artifact, bgSample);
  const baseValue = bgPreds.reduce((a, b) => a + b, 0) / Math.max(1, bgPreds.length);
  const predScalar = modelScalarOutput(artifact, [row])[0] ?? baseValue;

  const shapValues = new Array(p).fill(0);

  // Check if linear regression / ridge / lasso -> exact LinearSHAP!
  if (
    artifact.algorithmId === 'linear_regression' ||
    artifact.algorithmId === 'ridge_regression' ||
    artifact.algorithmId === 'lasso_regression'
  ) {
    const st = artifact.state as { weights: number[]; bias: number };
    const colMeans = new Array(p).fill(0);
    for (const bg of bgSample) {
      for (let j = 0; j < p; j++) colMeans[j] += bg[j] ?? 0;
    }
    for (let j = 0; j < p; j++) {
      colMeans[j] /= Math.max(1, bgSample.length);
      shapValues[j] = st.weights[j] * ((row[j] ?? 0) - colMeans[j]);
    }
  } else {
    // Antithetic Coalition Shapley estimation across background distribution
    const rng = createSeededRng(seed);
    const nCoalitions = Math.min(28, Math.max(12, p * 2));
    const perm = Array.from({ length: p }, (_, i) => i);

    for (let m = 0; m < nCoalitions; m++) {
      for (let i = p - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        [perm[i], perm[j]] = [perm[j], perm[i]];
      }
      const bg = bgSample[m % Math.max(1, bgSample.length)] ?? new Array(p).fill(0);
      const curr = [...bg];
      let prevOut = modelScalarOutput(artifact, [curr])[0] ?? baseValue;

      for (const featIdx of perm) {
        curr[featIdx] = row[featIdx] ?? 0;
        const nextOut = modelScalarOutput(artifact, [curr])[0] ?? baseValue;
        shapValues[featIdx] += (nextOut - prevOut) / nCoalitions;
        prevOut = nextOut;
      }
    }
  }

  // Normalize small residual gap so sum(shap) + baseValue == predictedValue (efficiency axiom)
  const sumShap = shapValues.reduce((a, b) => a + b, 0);
  const targetDelta = predScalar - baseValue;
  if (Math.abs(sumShap) > 1e-8 && Math.abs(targetDelta - sumShap) > 1e-4) {
    const scale = targetDelta / sumShap;
    for (let j = 0; j < p; j++) shapValues[j] *= scale;
  }

  const contributions = featureNames
    .map((feat, j) => {
      const rawFeat = rawFeatureOf(feat);
      const rawVal = rawInputRow?.[rawFeat];
      const displayVal =
        rawVal !== undefined && rawVal !== null
          ? (typeof rawVal === 'boolean' ? String(rawVal) : rawVal)
          : Number((row[j] ?? 0).toFixed(3));

      return {
        feature: feat,
        rawFeature: rawFeat,
        inputValue: displayVal,
        shapValue: Number(shapValues[j].toFixed(4)),
      };
    })
    .sort((a, b) => Math.abs(b.shapValue) - Math.abs(a.shapValue));

  let predictedLabel: string | undefined;
  let probability: number | undefined;
  if (artifact.taskType === 'classification') {
    const { predictions, probabilities } = predictClassifierProba(artifact, [row]);
    const cls = predictions[0] ?? 0;
    predictedLabel = classLabels[cls] ?? String(cls);
    probability = probabilities[0]?.[cls] ?? predScalar;
  }

  const topDrivers = contributions.slice(0, 4);
  const narrative = topDrivers.map((d) => {
    const dir = d.shapValue >= 0 ? 'increased' : 'decreased';
    const mag =
      artifact.taskType === 'classification'
        ? `${(Math.abs(d.shapValue) * 100).toFixed(1)}% probability`
        : `${Math.abs(d.shapValue).toFixed(2)} units`;
    return `${d.feature} (${d.inputValue}) ${dir} the prediction by ${mag}.`;
  });

  return {
    baseValue: Number(baseValue.toFixed(4)),
    predictedValue: Number(predScalar.toFixed(4)),
    predictedLabel,
    probability: probability !== undefined ? Number(probability.toFixed(4)) : undefined,
    contributions,
    narrative,
  };
}

export function computeGlobalShapSummary(
  artifact: FittedModelArtifact,
  XEval: number[][],
  XBackground: number[][],
  featureNames: string[],
  classLabels: string[],
  rawEvalRows: Record<string, string | number | boolean | null>[],
  seed = 42
): {
  summary: ShapFeatureSummary[];
  sampleExplanations: ShapExplanation[];
} {
  const sampleCount = Math.min(24, XEval.length);
  const p = featureNames.length;
  const explanations: ShapExplanation[] = [];

  const featureSamples: { featureValue: number; shapValue: number }[][] = Array.from(
    { length: p },
    () => []
  );

  for (let i = 0; i < sampleCount; i++) {
    const exp = computeInstanceShap(
      artifact,
      XEval[i],
      XBackground,
      featureNames,
      classLabels,
      rawEvalRows[i],
      seed + i * 7
    );
    explanations.push(exp);
    const byName = new Map(exp.contributions.map((c) => [c.feature, c.shapValue]));
    for (let j = 0; j < p; j++) {
      featureSamples[j].push({
        featureValue: XEval[i][j] ?? 0,
        shapValue: byName.get(featureNames[j]) ?? 0,
      });
    }
  }

  const summary: ShapFeatureSummary[] = featureNames
    .map((feat, j) => {
      const samples = featureSamples[j];
      const meanAbs =
        samples.reduce((acc, s) => acc + Math.abs(s.shapValue), 0) /
        Math.max(1, samples.length);
      const vals = samples.map((s) => s.featureValue);
      const minV = vals.length > 0 ? Math.min(...vals) : 0;
      const maxV = vals.length > 0 ? Math.max(...vals) : 1;
      const span = maxV - minV || 1;

      // Determine monotonic correlation sign between feature value and SHAP value
      let cov = 0;
      const meanF = vals.reduce((a, b) => a + b, 0) / Math.max(1, vals.length);
      const meanS =
        samples.reduce((a, b) => a + b.shapValue, 0) / Math.max(1, samples.length);
      for (const s of samples) {
        cov += (s.featureValue - meanF) * (s.shapValue - meanS);
      }
      const correlationSign: 'positive' | 'negative' | 'mixed' =
        cov > 1e-4 ? 'positive' : cov < -1e-4 ? 'negative' : 'mixed';

      return {
        feature: feat,
        rawFeature: rawFeatureOf(feat),
        meanAbsShap: Number(meanAbs.toFixed(4)),
        correlationSign,
        samples: samples.map((s) => ({
          featureValue: Number(s.featureValue.toFixed(3)),
          normalizedValue: Number(((s.featureValue - minV) / span).toFixed(3)),
          shapValue: Number(s.shapValue.toFixed(4)),
        })),
      };
    })
    .sort((a, b) => b.meanAbsShap - a.meanAbsShap);

  return {
    summary,
    sampleExplanations: explanations.slice(0, 8),
  };
}
