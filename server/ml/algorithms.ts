import { AlgorithmId, TaskType } from './types.ts';
import { createSeededRng } from './preprocessing.ts';

export interface AlgorithmDefinition {
  id: AlgorithmId;
  name: string;
  taskType: TaskType;
  family: string;
  description: string;
  defaultParams: Record<string, number | string>;
  supportsClassWeights: boolean;
}

export const ALGORITHM_CATALOG: AlgorithmDefinition[] = [
  {
    id: 'logistic_regression',
    name: 'Logistic Regression',
    taskType: 'classification',
    family: 'Linear Model',
    description: 'L2-regularized multinomial/binary logistic model with calibrated probabilities.',
    defaultParams: { C: 1.0, maxIter: 350, learningRate: 0.15 },
    supportsClassWeights: true,
  },
  {
    id: 'decision_tree_clf',
    name: 'Decision Tree',
    taskType: 'classification',
    family: 'Tree Model',
    description: 'CART decision tree minimizing Gini impurity with depth pruning.',
    defaultParams: { maxDepth: 6, minSamplesSplit: 4 },
    supportsClassWeights: true,
  },
  {
    id: 'random_forest_clf',
    name: 'Random Forest',
    taskType: 'classification',
    family: 'Ensemble Bagging',
    description: 'Bootstrap ensemble of CART trees using random feature subspaces.',
    defaultParams: { nEstimators: 30, maxDepth: 7, minSamplesSplit: 3 },
    supportsClassWeights: true,
  },
  {
    id: 'svm_clf',
    name: 'Support Vector Machine',
    taskType: 'classification',
    family: 'Kernel / Margin',
    description: 'Maximum-margin hinge-loss classifier with calibrated sigmoid probabilities.',
    defaultParams: { C: 1.0, epochs: 250 },
    supportsClassWeights: true,
  },
  {
    id: 'knn_clf',
    name: 'K-Nearest Neighbors',
    taskType: 'classification',
    family: 'Instance-Based',
    description: 'Distance-weighted neighborhood classifier over standardized feature space.',
    defaultParams: { nNeighbors: 5, weights: 'distance' },
    supportsClassWeights: false,
  },
  {
    id: 'gradient_boosting_clf',
    name: 'Gradient Boosting',
    taskType: 'classification',
    family: 'Ensemble Boosting',
    description: 'Stagewise additive residual trees optimizing log-loss deviance.',
    defaultParams: { nEstimators: 35, learningRate: 0.12, maxDepth: 3 },
    supportsClassWeights: false,
  },
  {
    id: 'linear_regression',
    name: 'Linear Regression',
    taskType: 'regression',
    family: 'Linear Model',
    description: 'Ordinary least squares linear estimator solved via stabilized normal equations.',
    defaultParams: { fitIntercept: 1 },
    supportsClassWeights: false,
  },
  {
    id: 'ridge_regression',
    name: 'Ridge Regression',
    taskType: 'regression',
    family: 'Regularized Linear',
    description: 'L2-penalized linear model mitigating multicollinearity across features.',
    defaultParams: { alpha: 1.0 },
    supportsClassWeights: false,
  },
  {
    id: 'lasso_regression',
    name: 'Lasso Regression',
    taskType: 'regression',
    family: 'Sparse Linear',
    description: 'L1 coordinate-descent estimator performing automatic sparse shrinkage.',
    defaultParams: { alpha: 0.08, maxIter: 400 },
    supportsClassWeights: false,
  },
  {
    id: 'decision_tree_reg',
    name: 'Decision Tree Regressor',
    taskType: 'regression',
    family: 'Tree Model',
    description: 'CART regression tree partitioning feature space by variance reduction.',
    defaultParams: { maxDepth: 6, minSamplesSplit: 4 },
    supportsClassWeights: false,
  },
  {
    id: 'random_forest_reg',
    name: 'Random Forest Regressor',
    taskType: 'regression',
    family: 'Ensemble Bagging',
    description: 'Averaged bootstrap forest of regression trees reducing prediction variance.',
    defaultParams: { nEstimators: 30, maxDepth: 7, minSamplesSplit: 3 },
    supportsClassWeights: false,
  },
  {
    id: 'gradient_boosting_reg',
    name: 'Gradient Boosting Regressor',
    taskType: 'regression',
    family: 'Ensemble Boosting',
    description: 'Sequential residual tree boosting with learning rate shrinkage.',
    defaultParams: { nEstimators: 40, learningRate: 0.1, maxDepth: 3 },
    supportsClassWeights: false,
  },
];

export interface FittedModelArtifact {
  algorithmId: AlgorithmId;
  taskType: TaskType;
  numClasses: number;
  numFeatures: number;
  params: Record<string, number | string>;
  state: unknown;
}

// --- Linear Algebra Helpers ---
function solveLinearSystem(A: number[][], b: number[]): number[] {
  const n = A.length;
  const aug = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(aug[r][col]) > Math.abs(aug[pivot][col])) pivot = r;
    }
    [aug[col], aug[pivot]] = [aug[pivot], aug[col]];
    const diag = Math.abs(aug[col][col]) < 1e-10 ? 1e-10 : aug[col][col];
    for (let r = col + 1; r < n; r++) {
      const factor = aug[r][col] / diag;
      for (let c = col; c <= n; c++) {
        aug[r][c] -= factor * aug[col][c];
      }
    }
  }
  const x = new Array(n).fill(0);
  for (let i = n - 1; i >= 0; i--) {
    let sum = aug[i][n];
    for (let j = i + 1; j < n; j++) sum -= aug[i][j] * x[j];
    const d = Math.abs(aug[i][i]) < 1e-10 ? 1e-10 : aug[i][i];
    x[i] = sum / d;
  }
  return x;
}

function fitRidgeClosedForm(X: number[][], y: number[], alpha: number): { weights: number[]; bias: number } {
  const n = X.length;
  const p = X[0]?.length ?? 0;
  if (n === 0 || p === 0) return { weights: new Array(p).fill(0), bias: 0 };

  const xMean = new Array(p).fill(0);
  let yMean = 0;
  for (let i = 0; i < n; i++) {
    yMean += y[i];
    for (let j = 0; j < p; j++) xMean[j] += X[i][j];
  }
  yMean /= n;
  for (let j = 0; j < p; j++) xMean[j] /= n;

  const XtX = Array.from({ length: p }, () => new Array(p).fill(0));
  const Xty = new Array(p).fill(0);
  for (let i = 0; i < n; i++) {
    const dy = y[i] - yMean;
    for (let j = 0; j < p; j++) {
      const dxj = X[i][j] - xMean[j];
      Xty[j] += dxj * dy;
      for (let k = j; k < p; k++) {
        XtX[j][k] += dxj * (X[i][k] - xMean[k]);
      }
    }
  }
  for (let j = 0; j < p; j++) {
    XtX[j][j] += alpha;
    for (let k = 0; k < j; k++) XtX[j][k] = XtX[k][j];
  }

  const weights = solveLinearSystem(XtX, Xty);
  let bias = yMean;
  for (let j = 0; j < p; j++) bias -= weights[j] * xMean[j];
  return { weights, bias };
}

function fitLassoCoordinateDescent(
  X: number[][],
  y: number[],
  alpha: number,
  maxIter: number
): { weights: number[]; bias: number } {
  const n = X.length;
  const p = X[0]?.length ?? 0;
  if (n === 0 || p === 0) return { weights: new Array(p).fill(0), bias: 0 };

  const xMean = new Array(p).fill(0);
  let yMean = 0;
  for (let i = 0; i < n; i++) {
    yMean += y[i];
    for (let j = 0; j < p; j++) xMean[j] += X[i][j];
  }
  yMean /= n;
  for (let j = 0; j < p; j++) xMean[j] /= n;

  const Xc = X.map((row) => row.map((v, j) => v - xMean[j]));
  const yc = y.map((v) => v - yMean);
  const weights = new Array(p).fill(0);
  const colNorms = new Array(p).fill(0);
  for (let j = 0; j < p; j++) {
    let s = 0;
    for (let i = 0; i < n; i++) s += Xc[i][j] * Xc[i][j];
    colNorms[j] = s;
  }

  const residuals = [...yc];
  for (let iter = 0; iter < maxIter; iter++) {
    let maxDelta = 0;
    for (let j = 0; j < p; j++) {
      if (colNorms[j] < 1e-10) continue;
      const oldW = weights[j];
      let rho = 0;
      for (let i = 0; i < n; i++) {
        rho += Xc[i][j] * (residuals[i] + oldW * Xc[i][j]);
      }
      const thresh = n * alpha;
      let newW = 0;
      if (rho > thresh) newW = (rho - thresh) / colNorms[j];
      else if (rho < -thresh) newW = (rho + thresh) / colNorms[j];

      const dw = newW - oldW;
      if (Math.abs(dw) > 1e-7) {
        weights[j] = newW;
        for (let i = 0; i < n; i++) residuals[i] -= dw * Xc[i][j];
        maxDelta = Math.max(maxDelta, Math.abs(dw));
      }
    }
    if (maxDelta < 1e-5) break;
  }

  let bias = yMean;
  for (let j = 0; j < p; j++) bias -= weights[j] * xMean[j];
  return { weights, bias };
}

// --- CART Decision Tree (Classification & Regression) ---
interface TreeNode {
  leaf: boolean;
  featureIndex?: number;
  threshold?: number;
  left?: TreeNode;
  right?: TreeNode;
  // Classification leaf probs; Regression leaf value
  classProbs?: number[];
  value?: number;
}

function giniImpurity(counts: number[], total: number): number {
  if (total <= 0) return 0;
  let sumSq = 0;
  for (const c of counts) {
    const p = c / total;
    sumSq += p * p;
  }
  return 1 - sumSq;
}

function buildClassificationTree(
  X: number[][],
  y: number[],
  sampleWeights: number[],
  numClasses: number,
  maxDepth: number,
  minSamplesSplit: number,
  featureSubsample: number | null,
  rng: () => number,
  depth = 0
): TreeNode {
  const n = X.length;
  const p = X[0]?.length ?? 0;

  const counts = new Array(numClasses).fill(0);
  let totalWeight = 0;
  for (let i = 0; i < n; i++) {
    counts[y[i]] += sampleWeights[i];
    totalWeight += sampleWeights[i];
  }
  const classProbs = counts.map((c) => (totalWeight > 0 ? c / totalWeight : 1 / numClasses));
  const pure = counts.filter((c) => c > 0).length <= 1;

  if (depth >= maxDepth || n < minSamplesSplit || pure || p === 0) {
    return { leaf: true, classProbs };
  }

  const parentGini = giniImpurity(counts, totalWeight);
  let bestGain = 1e-7;
  let bestFeature = -1;
  let bestThreshold = 0;

  // Select candidate features
  let candidateFeatures = Array.from({ length: p }, (_, i) => i);
  if (featureSubsample !== null && featureSubsample < p) {
    for (let i = p - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [candidateFeatures[i], candidateFeatures[j]] = [candidateFeatures[j], candidateFeatures[i]];
    }
    candidateFeatures = candidateFeatures.slice(0, featureSubsample);
  }

  for (const f of candidateFeatures) {
    const pairs = X.map((row, idx) => ({ val: row[f], y: y[idx], w: sampleWeights[idx] }));
    pairs.sort((a, b) => a.val - b.val);

    const leftCounts = new Array(numClasses).fill(0);
    const rightCounts = [...counts];
    let leftW = 0;
    let rightW = totalWeight;

    // Limit candidate thresholds for speed on large arrays
    const step = Math.max(1, Math.floor(n / 32));
    for (let i = 0; i < n - 1; i++) {
      const item = pairs[i];
      leftCounts[item.y] += item.w;
      rightCounts[item.y] -= item.w;
      leftW += item.w;
      rightW -= item.w;

      if (i % step !== 0 && i !== n - 2) continue;
      if (pairs[i].val === pairs[i + 1].val) continue;
      if (leftW <= 0 || rightW <= 0) continue;

      const weightedGini =
        (leftW / totalWeight) * giniImpurity(leftCounts, leftW) +
        (rightW / totalWeight) * giniImpurity(rightCounts, rightW);
      const gain = parentGini - weightedGini;
      if (gain > bestGain) {
        bestGain = gain;
        bestFeature = f;
        bestThreshold = (pairs[i].val + pairs[i + 1].val) / 2;
      }
    }
  }

  if (bestFeature === -1) {
    return { leaf: true, classProbs };
  }

  const leftIdx: number[] = [];
  const rightIdx: number[] = [];
  for (let i = 0; i < n; i++) {
    if (X[i][bestFeature] <= bestThreshold) leftIdx.push(i);
    else rightIdx.push(i);
  }

  if (leftIdx.length === 0 || rightIdx.length === 0) {
    return { leaf: true, classProbs };
  }

  return {
    leaf: false,
    featureIndex: bestFeature,
    threshold: bestThreshold,
    left: buildClassificationTree(
      leftIdx.map((i) => X[i]),
      leftIdx.map((i) => y[i]),
      leftIdx.map((i) => sampleWeights[i]),
      numClasses,
      maxDepth,
      minSamplesSplit,
      featureSubsample,
      rng,
      depth + 1
    ),
    right: buildClassificationTree(
      rightIdx.map((i) => X[i]),
      rightIdx.map((i) => y[i]),
      rightIdx.map((i) => sampleWeights[i]),
      numClasses,
      maxDepth,
      minSamplesSplit,
      featureSubsample,
      rng,
      depth + 1
    ),
  };
}

function buildRegressionTree(
  X: number[][],
  y: number[],
  maxDepth: number,
  minSamplesSplit: number,
  featureSubsample: number | null,
  rng: () => number,
  depth = 0
): TreeNode {
  const n = X.length;
  const p = X[0]?.length ?? 0;
  const mean = n > 0 ? y.reduce((a, b) => a + b, 0) / n : 0;

  if (depth >= maxDepth || n < minSamplesSplit || p === 0) {
    return { leaf: true, value: mean };
  }

  let totalSum = 0;
  let totalSq = 0;
  for (const val of y) {
    totalSum += val;
    totalSq += val * val;
  }
  const parentMse = totalSq / n - (totalSum / n) ** 2;
  if (parentMse < 1e-10) {
    return { leaf: true, value: mean };
  }

  let bestReduction = 1e-9;
  let bestFeature = -1;
  let bestThreshold = 0;

  let candidateFeatures = Array.from({ length: p }, (_, i) => i);
  if (featureSubsample !== null && featureSubsample < p) {
    for (let i = p - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [candidateFeatures[i], candidateFeatures[j]] = [candidateFeatures[j], candidateFeatures[i]];
    }
    candidateFeatures = candidateFeatures.slice(0, featureSubsample);
  }

  for (const f of candidateFeatures) {
    const pairs = X.map((row, idx) => ({ val: row[f], y: y[idx] }));
    pairs.sort((a, b) => a.val - b.val);

    let leftSum = 0;
    let leftSq = 0;
    let leftCount = 0;
    const step = Math.max(1, Math.floor(n / 32));

    for (let i = 0; i < n - 1; i++) {
      leftSum += pairs[i].y;
      leftSq += pairs[i].y * pairs[i].y;
      leftCount += 1;

      if (i % step !== 0 && i !== n - 2) continue;
      if (pairs[i].val === pairs[i + 1].val) continue;

      const rightCount = n - leftCount;
      const rightSum = totalSum - leftSum;
      const rightSq = totalSq - leftSq;
      const leftMse = leftSq / leftCount - (leftSum / leftCount) ** 2;
      const rightMse = rightSq / rightCount - (rightSum / rightCount) ** 2;
      const weightedMse = (leftCount / n) * leftMse + (rightCount / n) * rightMse;
      const reduction = parentMse - weightedMse;
      if (reduction > bestReduction) {
        bestReduction = reduction;
        bestFeature = f;
        bestThreshold = (pairs[i].val + pairs[i + 1].val) / 2;
      }
    }
  }

  if (bestFeature === -1) {
    return { leaf: true, value: mean };
  }

  const leftIdx: number[] = [];
  const rightIdx: number[] = [];
  for (let i = 0; i < n; i++) {
    if (X[i][bestFeature] <= bestThreshold) leftIdx.push(i);
    else rightIdx.push(i);
  }
  if (leftIdx.length === 0 || rightIdx.length === 0) {
    return { leaf: true, value: mean };
  }

  return {
    leaf: false,
    featureIndex: bestFeature,
    threshold: bestThreshold,
    left: buildRegressionTree(
      leftIdx.map((i) => X[i]),
      leftIdx.map((i) => y[i]),
      maxDepth,
      minSamplesSplit,
      featureSubsample,
      rng,
      depth + 1
    ),
    right: buildRegressionTree(
      rightIdx.map((i) => X[i]),
      rightIdx.map((i) => y[i]),
      maxDepth,
      minSamplesSplit,
      featureSubsample,
      rng,
      depth + 1
    ),
  };
}

function predictTreeNode(node: TreeNode, row: number[]): TreeNode {
  let curr = node;
  while (!curr.leaf) {
    const val = row[curr.featureIndex!] ?? 0;
    curr = val <= curr.threshold! ? curr.left! : curr.right!;
  }
  return curr;
}

// --- Logistic Regression (Binary & Softmax Multiclass) ---
interface LogisticState {
  weights: number[][]; // [numClasses][numFeatures]
  bias: number[];
}

function softmax(logits: number[]): number[] {
  const maxLogit = Math.max(...logits);
  const exps = logits.map((l) => Math.exp(Math.max(-30, Math.min(30, l - maxLogit))));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((e) => e / sum);
}

function fitLogisticRegression(
  X: number[][],
  y: number[],
  sampleWeights: number[],
  numClasses: number,
  C: number,
  maxIter: number,
  learningRate: number
): LogisticState {
  const n = X.length;
  const p = X[0]?.length ?? 0;
  const weights = Array.from({ length: numClasses }, () => new Array(p).fill(0));
  const bias = new Array(numClasses).fill(0);
  const regLambda = 1 / Math.max(0.01, C * n);
  const totalW = sampleWeights.reduce((a, b) => a + b, 0) || 1;

  for (let iter = 0; iter < maxIter; iter++) {
    const gradW = Array.from({ length: numClasses }, () => new Array(p).fill(0));
    const gradB = new Array(numClasses).fill(0);

    for (let i = 0; i < n; i++) {
      const logits = new Array(numClasses).fill(0);
      for (let c = 0; c < numClasses; c++) {
        let z = bias[c];
        for (let j = 0; j < p; j++) z += weights[c][j] * X[i][j];
        logits[c] = z;
      }
      const probs = softmax(logits);
      const wi = sampleWeights[i];
      for (let c = 0; c < numClasses; c++) {
        const target = y[i] === c ? 1 : 0;
        const err = (probs[c] - target) * wi;
        gradB[c] += err;
        for (let j = 0; j < p; j++) {
          gradW[c][j] += err * X[i][j];
        }
      }
    }

    for (let c = 0; c < numClasses; c++) {
      bias[c] -= learningRate * (gradB[c] / totalW);
      for (let j = 0; j < p; j++) {
        const g = gradW[c][j] / totalW + regLambda * weights[c][j];
        weights[c][j] -= learningRate * g;
      }
    }
  }
  return { weights, bias };
}

// --- SVM (OvR Hinge Loss with L2 + Sigmoid Margin Probabilities) ---
interface SvmState {
  weights: number[][];
  bias: number[];
}

function fitSvmClassifier(
  X: number[][],
  y: number[],
  sampleWeights: number[],
  numClasses: number,
  C: number,
  epochs: number,
  seed: number
): SvmState {
  const n = X.length;
  const p = X[0]?.length ?? 0;
  const weights = Array.from({ length: numClasses }, () => new Array(p).fill(0));
  const bias = new Array(numClasses).fill(0);
  const lambda = 1 / Math.max(0.01, C * n);
  const rng = createSeededRng(seed);

  for (let c = 0; c < numClasses; c++) {
    let t = 1;
    for (let ep = 0; ep < epochs; ep++) {
      for (let step = 0; step < n; step++) {
        const i = Math.floor(rng() * n);
        const yi = y[i] === c ? 1 : -1;
        const wi = sampleWeights[i];
        let margin = bias[c];
        for (let j = 0; j < p; j++) margin += weights[c][j] * X[i][j];
        const eta = 1 / (lambda * t + 10);
        if (yi * margin < 1) {
          bias[c] += eta * yi * wi;
          for (let j = 0; j < p; j++) {
            weights[c][j] = (1 - eta * lambda) * weights[c][j] + eta * yi * X[i][j] * wi;
          }
        } else {
          for (let j = 0; j < p; j++) {
            weights[c][j] = (1 - eta * lambda) * weights[c][j];
          }
        }
        t += 1;
      }
    }
  }
  return { weights, bias };
}

// --- Gradient Boosting Classifier (Binary / OvR Deviance Boosting) ---
interface GbcState {
  initLogOdds: number[];
  learningRate: number;
  treesPerClass: TreeNode[][];
}

function fitGradientBoostingClassifier(
  X: number[][],
  y: number[],
  numClasses: number,
  nEstimators: number,
  learningRate: number,
  maxDepth: number,
  seed: number
): GbcState {
  const n = X.length;
  const rng = createSeededRng(seed);
  const initLogOdds = new Array(numClasses).fill(0);
  const treesPerClass: TreeNode[][] = Array.from({ length: numClasses }, () => []);

  for (let c = 0; c < numClasses; c++) {
    const posRate = Math.max(0.01, Math.min(0.99, y.filter((v) => v === c).length / Math.max(1, n)));
    initLogOdds[c] = Math.log(posRate / (1 - posRate));
    const F = new Array(n).fill(initLogOdds[c]);

    for (let m = 0; m < nEstimators; m++) {
      const residuals = new Array(n);
      for (let i = 0; i < n; i++) {
        const prob = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, F[i]))));
        const target = y[i] === c ? 1 : 0;
        residuals[i] = target - prob;
      }
      const tree = buildRegressionTree(X, residuals, maxDepth, 3, null, rng);
      treesPerClass[c].push(tree);
      for (let i = 0; i < n; i++) {
        const leafVal = predictTreeNode(tree, X[i]).value ?? 0;
        F[i] += learningRate * leafVal;
      }
    }
  }

  return { initLogOdds, learningRate, treesPerClass };
}

// --- Gradient Boosting Regressor ---
interface GbrState {
  initMean: number;
  learningRate: number;
  trees: TreeNode[];
}

function fitGradientBoostingRegressor(
  X: number[][],
  y: number[],
  nEstimators: number,
  learningRate: number,
  maxDepth: number,
  seed: number
): GbrState {
  const n = X.length;
  const rng = createSeededRng(seed);
  const initMean = y.reduce((a, b) => a + b, 0) / Math.max(1, n);
  const pred = new Array(n).fill(initMean);
  const trees: TreeNode[] = [];

  for (let m = 0; m < nEstimators; m++) {
    const residuals = y.map((yi, i) => yi - pred[i]);
    const tree = buildRegressionTree(X, residuals, maxDepth, 3, null, rng);
    trees.push(tree);
    for (let i = 0; i < n; i++) {
      pred[i] += learningRate * (predictTreeNode(tree, X[i]).value ?? 0);
    }
  }

  return { initMean, learningRate, trees };
}

// --- Unified Fit & Predict Entry Points ---
export function fitAlgorithm(
  algorithmId: AlgorithmId,
  X: number[][],
  y: number[],
  numClasses: number,
  params: Record<string, number | string>,
  handleImbalance: boolean,
  seed: number
): FittedModelArtifact {
  const n = X.length;
  const p = X[0]?.length ?? 0;
  const rng = createSeededRng(seed);

  const def = ALGORITHM_CATALOG.find((a) => a.id === algorithmId);
  if (!def) throw new Error(`Unknown algorithm: ${algorithmId}`);
  const mergedParams = { ...def.defaultParams, ...params };

  // Compute class weights if classification & imbalance handling enabled
  const sampleWeights = new Array(n).fill(1);
  if (def.taskType === 'classification' && handleImbalance && def.supportsClassWeights) {
    const counts = new Array(numClasses).fill(0);
    for (const yi of y) counts[yi] += 1;
    for (let i = 0; i < n; i++) {
      const c = y[i];
      sampleWeights[i] = counts[c] > 0 ? n / (numClasses * counts[c]) : 1;
    }
  }

  let state: unknown;

  switch (algorithmId) {
    case 'logistic_regression': {
      state = fitLogisticRegression(
        X,
        y,
        sampleWeights,
        numClasses,
        Number(mergedParams.C ?? 1),
        Number(mergedParams.maxIter ?? 350),
        Number(mergedParams.learningRate ?? 0.15)
      );
      break;
    }
    case 'decision_tree_clf': {
      state = buildClassificationTree(
        X,
        y,
        sampleWeights,
        numClasses,
        Number(mergedParams.maxDepth ?? 6),
        Number(mergedParams.minSamplesSplit ?? 4),
        null,
        rng
      );
      break;
    }
    case 'random_forest_clf': {
      const nEst = Number(mergedParams.nEstimators ?? 30);
      const maxDepth = Number(mergedParams.maxDepth ?? 7);
      const minSplit = Number(mergedParams.minSamplesSplit ?? 3);
      const featSub = Math.max(1, Math.round(Math.sqrt(p)));
      const trees: TreeNode[] = [];
      for (let t = 0; t < nEst; t++) {
        const bootX: number[][] = [];
        const bootY: number[] = [];
        const bootW: number[] = [];
        for (let i = 0; i < n; i++) {
          const idx = Math.floor(rng() * n);
          bootX.push(X[idx]);
          bootY.push(y[idx]);
          bootW.push(sampleWeights[idx]);
        }
        trees.push(
          buildClassificationTree(bootX, bootY, bootW, numClasses, maxDepth, minSplit, featSub, rng)
        );
      }
      state = { trees };
      break;
    }
    case 'svm_clf': {
      state = fitSvmClassifier(
        X,
        y,
        sampleWeights,
        numClasses,
        Number(mergedParams.C ?? 1),
        Number(mergedParams.epochs ?? 250),
        seed
      );
      break;
    }
    case 'knn_clf': {
      state = {
        X,
        y,
        nNeighbors: Math.max(1, Math.min(n, Number(mergedParams.nNeighbors ?? 5))),
        weights: String(mergedParams.weights ?? 'distance'),
      };
      break;
    }
    case 'gradient_boosting_clf': {
      state = fitGradientBoostingClassifier(
        X,
        y,
        numClasses,
        Number(mergedParams.nEstimators ?? 35),
        Number(mergedParams.learningRate ?? 0.12),
        Number(mergedParams.maxDepth ?? 3),
        seed
      );
      break;
    }
    case 'linear_regression': {
      state = fitRidgeClosedForm(X, y, 1e-6);
      break;
    }
    case 'ridge_regression': {
      state = fitRidgeClosedForm(X, y, Number(mergedParams.alpha ?? 1.0));
      break;
    }
    case 'lasso_regression': {
      state = fitLassoCoordinateDescent(
        X,
        y,
        Number(mergedParams.alpha ?? 0.08),
        Number(mergedParams.maxIter ?? 400)
      );
      break;
    }
    case 'decision_tree_reg': {
      state = buildRegressionTree(
        X,
        y,
        Number(mergedParams.maxDepth ?? 6),
        Number(mergedParams.minSamplesSplit ?? 4),
        null,
        rng
      );
      break;
    }
    case 'random_forest_reg': {
      const nEst = Number(mergedParams.nEstimators ?? 30);
      const maxDepth = Number(mergedParams.maxDepth ?? 7);
      const minSplit = Number(mergedParams.minSamplesSplit ?? 3);
      const featSub = Math.max(1, Math.round(Math.sqrt(p)));
      const trees: TreeNode[] = [];
      for (let t = 0; t < nEst; t++) {
        const bootX: number[][] = [];
        const bootY: number[] = [];
        for (let i = 0; i < n; i++) {
          const idx = Math.floor(rng() * n);
          bootX.push(X[idx]);
          bootY.push(y[idx]);
        }
        trees.push(buildRegressionTree(bootX, bootY, maxDepth, minSplit, featSub, rng));
      }
      state = { trees };
      break;
    }
    case 'gradient_boosting_reg': {
      state = fitGradientBoostingRegressor(
        X,
        y,
        Number(mergedParams.nEstimators ?? 40),
        Number(mergedParams.learningRate ?? 0.1),
        Number(mergedParams.maxDepth ?? 3),
        seed
      );
      break;
    }
  }

  return {
    algorithmId,
    taskType: def.taskType,
    numClasses,
    numFeatures: p,
    params: mergedParams,
    state,
  };
}

export function predictClassifierProba(
  artifact: FittedModelArtifact,
  X: number[][]
): { predictions: number[]; probabilities: number[][] } {
  const k = artifact.numClasses;
  const probabilities: number[][] = [];
  const predictions: number[] = [];

  for (const row of X) {
    let probs = new Array(k).fill(1 / k);

    switch (artifact.algorithmId) {
      case 'logistic_regression': {
        const st = artifact.state as LogisticState;
        const logits = st.weights.map((w, c) => {
          let z = st.bias[c];
          for (let j = 0; j < row.length; j++) z += w[j] * (row[j] ?? 0);
          return z;
        });
        probs = softmax(logits);
        break;
      }
      case 'decision_tree_clf': {
        const tree = artifact.state as TreeNode;
        probs = predictTreeNode(tree, row).classProbs ?? probs;
        break;
      }
      case 'random_forest_clf': {
        const { trees } = artifact.state as { trees: TreeNode[] };
        const sum = new Array(k).fill(0);
        for (const tree of trees) {
          const tp = predictTreeNode(tree, row).classProbs ?? probs;
          for (let c = 0; c < k; c++) sum[c] += tp[c] ?? 0;
        }
        probs = sum.map((s) => s / Math.max(1, trees.length));
        break;
      }
      case 'svm_clf': {
        const st = artifact.state as SvmState;
        const margins = st.weights.map((w, c) => {
          let z = st.bias[c];
          for (let j = 0; j < row.length; j++) z += w[j] * (row[j] ?? 0);
          return z;
        });
        const sigs = margins.map((m) => 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, m)))));
        const sum = sigs.reduce((a, b) => a + b, 0) || 1;
        probs = sigs.map((s) => s / sum);
        break;
      }
      case 'knn_clf': {
        const st = artifact.state as {
          X: number[][];
          y: number[];
          nNeighbors: number;
          weights: string;
        };
        const dists = st.X.map((trainRow, idx) => {
          let sq = 0;
          for (let j = 0; j < row.length; j++) {
            const d = (row[j] ?? 0) - (trainRow[j] ?? 0);
            sq += d * d;
          }
          return { dist: Math.sqrt(sq), label: st.y[idx] };
        });
        dists.sort((a, b) => a.dist - b.dist);
        const topK = dists.slice(0, st.nNeighbors);
        const votes = new Array(k).fill(0);
        for (const nb of topK) {
          const w = st.weights === 'distance' ? 1 / (nb.dist + 1e-4) : 1;
          votes[nb.label] += w;
        }
        const total = votes.reduce((a, b) => a + b, 0) || 1;
        probs = votes.map((v) => v / total);
        break;
      }
      case 'gradient_boosting_clf': {
        const st = artifact.state as GbcState;
        const rawProbs = new Array(k).fill(0);
        for (let c = 0; c < k; c++) {
          let F = st.initLogOdds[c];
          for (const tree of st.treesPerClass[c]) {
            F += st.learningRate * (predictTreeNode(tree, row).value ?? 0);
          }
          rawProbs[c] = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, F))));
        }
        const sum = rawProbs.reduce((a, b) => a + b, 0) || 1;
        probs = rawProbs.map((p) => p / sum);
        break;
      }
    }

    let bestClass = 0;
    for (let c = 1; c < k; c++) {
      if (probs[c] > probs[bestClass]) bestClass = c;
    }
    probabilities.push(probs.map((p) => Number(p.toFixed(4))));
    predictions.push(bestClass);
  }

  return { predictions, probabilities };
}

export function predictRegressor(
  artifact: FittedModelArtifact,
  X: number[][]
): number[] {
  return X.map((row) => {
    switch (artifact.algorithmId) {
      case 'linear_regression':
      case 'ridge_regression':
      case 'lasso_regression': {
        const st = artifact.state as { weights: number[]; bias: number };
        let val = st.bias;
        for (let j = 0; j < row.length; j++) val += st.weights[j] * (row[j] ?? 0);
        return val;
      }
      case 'decision_tree_reg': {
        return predictTreeNode(artifact.state as TreeNode, row).value ?? 0;
      }
      case 'random_forest_reg': {
        const { trees } = artifact.state as { trees: TreeNode[] };
        const sum = trees.reduce((acc, t) => acc + (predictTreeNode(t, row).value ?? 0), 0);
        return sum / Math.max(1, trees.length);
      }
      case 'gradient_boosting_reg': {
        const st = artifact.state as GbrState;
        let val = st.initMean;
        for (const t of st.trees) {
          val += st.learningRate * (predictTreeNode(t, row).value ?? 0);
        }
        return val;
      }
      default:
        return 0;
    }
  });
}
