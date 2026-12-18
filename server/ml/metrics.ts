import { ClassificationMetrics, RegressionMetrics } from './types.ts';

function binaryRocAuc(yTrue: number[], yScores: number[]): number | null {
  const positives = yTrue.filter((y) => y === 1).length;
  const negatives = yTrue.length - positives;
  if (positives === 0 || negatives === 0) return null;

  const pairs = yScores.map((score, idx) => ({ score, label: yTrue[idx] }));
  pairs.sort((a, b) => b.score - a.score);

  let tp = 0;
  let fp = 0;
  let prevTp = 0;
  let prevFp = 0;
  let auc = 0;

  for (let i = 0; i < pairs.length; i++) {
    if (pairs[i].label === 1) tp += 1;
    else fp += 1;
    if (i === pairs.length - 1 || pairs[i].score !== pairs[i + 1].score) {
      auc += ((fp - prevFp) * (tp + prevTp)) / 2;
      prevTp = tp;
      prevFp = fp;
    }
  }
  return Number((auc / (positives * negatives)).toFixed(4));
}

export function computeClassificationMetrics(
  yTrue: number[],
  yPred: number[],
  probs: number[][],
  classLabels: string[]
): ClassificationMetrics {
  const n = yTrue.length;
  const k = Math.max(2, classLabels.length);
  const matrix = Array.from({ length: k }, () => new Array(k).fill(0));

  let correct = 0;
  for (let i = 0; i < n; i++) {
    const t = Math.min(k - 1, Math.max(0, yTrue[i]));
    const p = Math.min(k - 1, Math.max(0, yPred[i]));
    matrix[t][p] += 1;
    if (t === p) correct += 1;
  }

  const accuracy = n > 0 ? correct / n : 0;

  let weightedPrec = 0;
  let weightedRec = 0;
  let weightedF1 = 0;
  let totalSupport = 0;

  for (let c = 0; c < k; c++) {
    const tp = matrix[c][c];
    let fp = 0;
    let fn = 0;
    let support = 0;
    for (let r = 0; r < k; r++) {
      support += matrix[c][r];
      if (r !== c) {
        fp += matrix[r][c];
        fn += matrix[c][r];
      }
    }
    const prec = tp + fp > 0 ? tp / (tp + fp) : 0;
    const rec = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1 = prec + rec > 0 ? (2 * prec * rec) / (prec + rec) : 0;

    weightedPrec += prec * support;
    weightedRec += rec * support;
    weightedF1 += f1 * support;
    totalSupport += support;
  }

  const precision = totalSupport > 0 ? weightedPrec / totalSupport : 0;
  const recall = totalSupport > 0 ? weightedRec / totalSupport : 0;
  const f1Score = totalSupport > 0 ? weightedF1 / totalSupport : 0;

  let rocAuc: number | null = null;
  if (probs.length === n && probs[0]?.length >= 2) {
    if (k === 2) {
      rocAuc = binaryRocAuc(
        yTrue.map((y) => (y === 1 ? 1 : 0)),
        probs.map((p) => p[1] ?? 0.5)
      );
    } else {
      // Macro OvR ROC-AUC for multiclass
      const aucs: number[] = [];
      for (let c = 0; c < k; c++) {
        const auc = binaryRocAuc(
          yTrue.map((y) => (y === c ? 1 : 0)),
          probs.map((p) => p[c] ?? 0)
        );
        if (auc !== null) aucs.push(auc);
      }
      if (aucs.length > 0) {
        rocAuc = Number((aucs.reduce((a, b) => a + b, 0) / aucs.length).toFixed(4));
      }
    }
  }

  // Multi-metric ranking: never accuracy alone!
  // Weighted composite: 45% F1 + 30% ROC-AUC (or Recall if null) + 15% Precision + 10% Accuracy
  const aucComponent = rocAuc !== null ? rocAuc : recall;
  const compositeScore = Number(
    (0.45 * f1Score + 0.3 * aucComponent + 0.15 * precision + 0.1 * accuracy).toFixed(4)
  );

  return {
    accuracy: Number(accuracy.toFixed(4)),
    precision: Number(precision.toFixed(4)),
    recall: Number(recall.toFixed(4)),
    f1Score: Number(f1Score.toFixed(4)),
    rocAuc,
    confusionMatrix: {
      labels: classLabels.length > 0 ? classLabels : ['0', '1'],
      matrix,
    },
    compositeScore,
  };
}

export function computeRegressionMetrics(
  yTrue: number[],
  yPred: number[],
  numFeatures: number
): RegressionMetrics {
  const n = yTrue.length;
  if (n === 0) {
    return { mae: 0, mse: 0, rmse: 0, r2: 0, adjustedR2: 0, compositeScore: 0 };
  }

  let absErr = 0;
  let sqErr = 0;
  let sumY = 0;
  for (let i = 0; i < n; i++) {
    const err = yTrue[i] - yPred[i];
    absErr += Math.abs(err);
    sqErr += err * err;
    sumY += yTrue[i];
  }
  const meanY = sumY / n;
  let ssTot = 0;
  for (let i = 0; i < n; i++) {
    ssTot += (yTrue[i] - meanY) ** 2;
  }

  const mae = absErr / n;
  const mse = sqErr / n;
  const rmse = Math.sqrt(mse);
  const r2 = ssTot > 1e-12 ? 1 - sqErr / ssTot : 0;
  const denom = Math.max(1, n - numFeatures - 1);
  const adjustedR2 = n > numFeatures + 1 ? 1 - ((1 - r2) * (n - 1)) / denom : r2;
  const targetStd = Math.sqrt(ssTot / Math.max(1, n)) || 1;
  const nrmse = Math.min(2, rmse / targetStd);
  const compositeScore = Number((0.65 * Math.max(-1, r2) + 0.35 * (1 - nrmse)).toFixed(4));

  return {
    mae: Number(mae.toFixed(4)),
    mse: Number(mse.toFixed(4)),
    rmse: Number(rmse.toFixed(4)),
    r2: Number(r2.toFixed(4)),
    adjustedR2: Number(adjustedR2.toFixed(4)),
    compositeScore,
  };
}
