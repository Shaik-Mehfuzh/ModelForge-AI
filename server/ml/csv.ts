import Papa from 'papaparse';
import crypto from 'node:crypto';
import {
  ColumnProfile,
  ColumnType,
  DatasetQualityReport,
  DatasetRecord,
} from './types.ts';

const MISSING_TOKENS = new Set(['', 'na', 'n/a', 'nan', 'null', 'none', 'undefined', '?']);

export function isMissingValue(val: unknown): boolean {
  if (val === null || val === undefined) return true;
  if (typeof val === 'number') return Number.isNaN(val) || !Number.isFinite(val);
  if (typeof val === 'string') {
    return MISSING_TOKENS.has(val.trim().toLowerCase());
  }
  return false;
}

export function parseCsvRows(csvText: string): {
  headers: string[];
  rows: Record<string, string | number | boolean | null>[];
} {
  const trimmed = csvText.trim();
  if (!trimmed) {
    throw new Error('CSV content is empty.');
  }

  const parsed = Papa.parse<Record<string, string>>(trimmed, {
    header: true,
    skipEmptyLines: 'greedy',
    transformHeader: (h) => h.trim(),
  });

  if (parsed.errors.length > 0 && parsed.data.length === 0) {
    throw new Error(`CSV parse error: ${parsed.errors[0].message}`);
  }

  const headers = (parsed.meta.fields ?? []).filter((h) => h.length > 0);
  if (headers.length < 2) {
    throw new Error('Dataset must contain at least 2 columns (features + target).');
  }
  if (parsed.data.length < 10) {
    throw new Error('Dataset must contain at least 10 rows for reliable ML splitting.');
  }

  const rows: Record<string, string | number | boolean | null>[] = parsed.data.map((raw) => {
    const cleanRow: Record<string, string | number | boolean | null> = {};
    for (const h of headers) {
      const rawVal = raw[h];
      if (isMissingValue(rawVal)) {
        cleanRow[h] = null;
      } else if (typeof rawVal === 'string') {
        const s = rawVal.trim();
        if (s.toLowerCase() === 'true') cleanRow[h] = true;
        else if (s.toLowerCase() === 'false') cleanRow[h] = false;
        else if (/^-?\d+(\.\d+)?([eE][+-]?\d+)?$/.test(s)) {
          const num = Number(s);
          cleanRow[h] = Number.isFinite(num) ? num : s;
        } else {
          cleanRow[h] = s;
        }
      } else {
        cleanRow[h] = rawVal ?? null;
      }
    }
    return cleanRow;
  });

  return { headers, rows };
}

export function quantileSorted(sorted: number[], q: number): number {
  if (sorted.length === 0) return 0;
  const pos = (sorted.length - 1) * q;
  const base = Math.floor(pos);
  const rest = pos - base;
  if (sorted[base + 1] !== undefined) {
    return sorted[base] + rest * (sorted[base + 1] - sorted[base]);
  }
  return sorted[base];
}

export function profileDataset(
  name: string,
  filename: string,
  rawCsv: string
): DatasetRecord {
  const { headers, rows } = parseCsvRows(rawCsv);
  const totalRows = rows.length;
  const totalCols = headers.length;
  const memoryBytes = Buffer.byteLength(rawCsv, 'utf8');

  // Detect duplicate rows
  const seenSignatures = new Set<string>();
  let duplicateRows = 0;
  for (const row of rows) {
    const sig = headers.map((h) => String(row[h] ?? '__NULL__')).join('\u0001');
    if (seenSignatures.has(sig)) {
      duplicateRows += 1;
    } else {
      seenSignatures.add(sig);
    }
  }

  let totalMissingCells = 0;
  let totalOutliers = 0;
  let numericalColumns = 0;
  let categoricalColumns = 0;
  const warnings: string[] = [];
  const recommendations: string[] = [];

  const columnProfiles: ColumnProfile[] = headers.map((col) => {
    const values = rows.map((r) => r[col]);
    const nonNull = values.filter((v) => v !== null && v !== undefined);
    const missingCount = totalRows - nonNull.length;
    totalMissingCells += missingCount;
    const missingPct = Number(((missingCount / totalRows) * 100).toFixed(2));

    const uniqueSet = new Set(nonNull.map((v) => String(v)));
    const uniqueCount = uniqueSet.size;
    const isConstant = uniqueCount <= 1;

    // Infer column type
    const numericValues = nonNull
      .map((v) => (typeof v === 'number' ? v : typeof v === 'boolean' ? (v ? 1 : 0) : NaN))
      .filter((n) => !Number.isNaN(n));
    const allBool = nonNull.length > 0 && nonNull.every((v) => typeof v === 'boolean');
    const isNumeric = !allBool && nonNull.length > 0 && numericValues.length / nonNull.length >= 0.85;

    let inferredType: ColumnType = 'categorical';
    if (allBool) inferredType = 'boolean';
    else if (isNumeric) inferredType = 'numerical';

    const colNameLower = col.toLowerCase();
    const isIdLike =
      (uniqueCount >= totalRows * 0.96 && totalRows >= 25 && (colNameLower === 'id' || colNameLower.endsWith('_id') || colNameLower.startsWith('id_') || colNameLower.endsWith('id'))) ||
      (inferredType === 'categorical' && uniqueCount === totalRows && totalRows > 30);

    let outlierCount = 0;
    let outlierPct = 0;
    let warning: string | undefined;

    if (isConstant) {
      warning = 'Constant column (zero variance); automatically excluded by feature selection.';
      warnings.push(`Column "${col}" has constant values.`);
    } else if (isIdLike) {
      warning = 'Identifier-like high-cardinality column; recommended to exclude from training.';
      warnings.push(`Column "${col}" appears to be a unique identifier.`);
    } else if (missingPct > 30) {
      warning = `High missingness (${missingPct}%). Consider dropping or robust imputation.`;
      warnings.push(`Column "${col}" has ${missingPct}% missing values.`);
    }

    const sampleValues = nonNull.slice(0, 5);

    if (inferredType === 'numerical' && numericValues.length > 0) {
      numericalColumns += 1;
      const sorted = [...numericValues].sort((a, b) => a - b);
      const n = sorted.length;
      const sum = sorted.reduce((acc, v) => acc + v, 0);
      const mean = sum / n;
      const variance = sorted.reduce((acc, v) => acc + (v - mean) ** 2, 0) / Math.max(1, n - 1);
      const std = Math.sqrt(variance);
      const min = sorted[0];
      const max = sorted[n - 1];
      const q25 = quantileSorted(sorted, 0.25);
      const median = quantileSorted(sorted, 0.5);
      const q75 = quantileSorted(sorted, 0.75);
      const iqr = q75 - q25;
      const lowerFence = q25 - 1.5 * iqr;
      const upperFence = q75 + 1.5 * iqr;

      outlierCount =
        iqr > 0 ? sorted.filter((v) => v < lowerFence || v > upperFence).length : 0;
      outlierPct = Number(((outlierCount / totalRows) * 100).toFixed(2));
      totalOutliers += outlierCount;

      const skewness =
        std > 1e-9
          ? sorted.reduce((acc, v) => acc + ((v - mean) / std) ** 3, 0) / n
          : 0;

      return {
        name: col,
        inferredType,
        missingCount,
        missingPct,
        uniqueCount,
        outlierCount,
        outlierPct,
        isConstant,
        isIdLike,
        suitableAsFeature: !isConstant && !isIdLike && missingPct < 80,
        warning,
        sampleValues,
        mean: Number(mean.toFixed(4)),
        std: Number(std.toFixed(4)),
        min: Number(min.toFixed(4)),
        q25: Number(q25.toFixed(4)),
        median: Number(median.toFixed(4)),
        q75: Number(q75.toFixed(4)),
        max: Number(max.toFixed(4)),
        skewness: Number(skewness.toFixed(3)),
      };
    } else {
      categoricalColumns += 1;
      const counts = new Map<string, number>();
      for (const v of nonNull) {
        const key = String(v);
        counts.set(key, (counts.get(key) ?? 0) + 1);
      }
      const topValues = Array.from(counts.entries())
        .sort((a, b) => b[1] - a[1])
        .slice(0, 10)
        .map(([value, count]) => ({
          value,
          count,
          pct: Number(((count / Math.max(1, nonNull.length)) * 100).toFixed(2)),
        }));

      return {
        name: col,
        inferredType,
        missingCount,
        missingPct,
        uniqueCount,
        outlierCount: 0,
        outlierPct: 0,
        isConstant,
        isIdLike,
        suitableAsFeature: !isConstant && !isIdLike && missingPct < 80,
        warning,
        sampleValues,
        topValues,
      };
    }
  });

  const missingPct = Number(
    ((totalMissingCells / Math.max(1, totalRows * totalCols)) * 100).toFixed(2)
  );

  if (duplicateRows > 0) {
    warnings.push(`Detected ${duplicateRows} duplicate row(s).`);
    recommendations.push('Enable duplicate removal in Data Preprocessing to prevent train-test leakage.');
  }
  if (totalMissingCells > 0) {
    recommendations.push('Apply median/mode imputation inside Scikit-learn style CV pipelines.');
  }
  if (totalOutliers > 0) {
    recommendations.push('Consider Robust Scaling (IQR-centered) for skewed features with outliers.');
  }
  if (totalRows < 80) {
    warnings.push(`Small dataset (${totalRows} rows). Cross-validation variance may be elevated.`);
    recommendations.push('Use 5-fold cross-validation and regularized linear/tree models.');
  }
  if (recommendations.length === 0) {
    recommendations.push('Dataset is clean and ready for automated EDA and model training.');
  }

  let qualityScore = 100;
  qualityScore -= Math.min(30, missingPct * 1.4);
  qualityScore -= Math.min(20, (duplicateRows / totalRows) * 100);
  qualityScore -= Math.min(15, warnings.length * 3);
  qualityScore = Math.max(35, Math.round(qualityScore));

  const qualityReport: DatasetQualityReport = {
    overallScore: qualityScore,
    totalRows,
    totalColumns: totalCols,
    numericalColumns,
    categoricalColumns,
    missingCells: totalMissingCells,
    missingPct,
    duplicateRows,
    totalOutliers,
    memoryBytes,
    warnings,
    recommendations,
  };

  return {
    id: `ds_${crypto.randomBytes(6).toString('hex')}`,
    name,
    filename,
    createdAt: new Date().toISOString(),
    rows: totalRows,
    columns: totalCols,
    memoryBytes,
    columnProfiles,
    qualityReport,
    previewRows: rows.slice(0, 20),
    rawCsv,
  };
}

// Deterministic sample datasets so demonstrations work immediately without network calls
function makePrng(seed: number) {
  let a = seed;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export interface SampleDatasetSpec {
  key: string;
  name: string;
  filename: string;
  taskHint: 'classification' | 'regression';
  defaultTarget: string;
  description: string;
  generateCsv: () => string;
}

export const SAMPLE_DATASETS: SampleDatasetSpec[] = [
  {
    key: 'titanic_survival',
    name: 'Titanic Passenger Survival',
    filename: 'titanic_survival.csv',
    taskHint: 'classification',
    defaultTarget: 'Survived',
    description: '240 passenger records with demographics, fare, cabin class, missing ages, and survival label.',
    generateCsv: () => {
      const rand = makePrng(101);
      const lines = ['PassengerId,Pclass,Sex,Age,SibSp,Parch,Fare,Embarked,Survived'];
      const ports = ['S', 'C', 'Q'];
      for (let i = 1; i <= 240; i++) {
        const pclass = rand() < 0.25 ? 1 : rand() < 0.5 ? 2 : 3;
        const sex = rand() < 0.42 ? 'female' : 'male';
        const hasMissingAge = rand() < 0.08;
        const age = hasMissingAge
          ? ''
          : Math.max(1, Math.min(76, Math.round(32 - pclass * 3 + (rand() - 0.5) * 28)));
        const sibsp = rand() < 0.68 ? 0 : rand() < 0.85 ? 1 : 2;
        const parch = rand() < 0.75 ? 0 : 1;
        const baseFare = pclass === 1 ? 78 : pclass === 2 ? 24 : 11;
        const fare = Math.max(4.5, baseFare + (rand() - 0.3) * baseFare * 0.85).toFixed(2);
        const embarked = rand() < 0.02 ? '' : ports[Math.floor(rand() * ports.length)];

        // Realistic survival probability logit
        let logit = -1.1;
        if (sex === 'female') logit += 2.25;
        if (pclass === 1) logit += 1.25;
        else if (pclass === 2) logit += 0.35;
        else logit -= 0.7;
        const ageNum = age === '' ? 28 : Number(age);
        if (ageNum < 14) logit += 0.9;
        if (Number(fare) > 65) logit += 0.35;
        const prob = 1 / (1 + Math.exp(-logit));
        const survived = rand() < prob ? 1 : 0;

        lines.push(`${i},${pclass},${sex},${age},${sibsp},${parch},${fare},${embarked},${survived}`);
      }
      // Add 2 intentional duplicate rows to demonstrate duplicate detection
      lines.push(lines[12]);
      lines.push(lines[25]);
      return lines.join('\n');
    },
  },
  {
    key: 'heart_disease',
    name: 'Clinical Heart Disease Risk',
    filename: 'heart_disease.csv',
    taskHint: 'classification',
    defaultTarget: 'HeartDisease',
    description: '220 clinical patient profiles with cholesterol, resting BP, max HR, chest pain type, and diagnosis.',
    generateCsv: () => {
      const rand = makePrng(202);
      const lines = ['Age,Sex,ChestPainType,RestingBP,Cholesterol,MaxHR,ExerciseAngina,Oldpeak,HeartDisease'];
      const cpTypes = ['ATA', 'NAP', 'ASY', 'TA'];
      for (let i = 0; i < 220; i++) {
        const age = Math.round(35 + rand() * 40);
        const sex = rand() < 0.65 ? 'M' : 'F';
        const cp = cpTypes[Math.floor(rand() * cpTypes.length)];
        const bp = Math.round(112 + (age - 35) * 0.6 + (rand() - 0.5) * 32);
        const chol = rand() < 0.04 ? '' : Math.round(175 + rand() * 145);
        const maxHr = Math.round(182 - age * 0.7 + (rand() - 0.5) * 30);
        const angina = rand() < 0.35 ? 'Yes' : 'No';
        const oldpeak = Number((Math.max(0, (rand() * 3.4) - (cp === 'ATA' ? 0.8 : 0))).toFixed(1));

        let logit = -1.3;
        if (cp === 'ASY') logit += 1.65;
        if (angina === 'Yes') logit += 1.3;
        if (sex === 'M') logit += 0.55;
        logit += (age - 52) * 0.04;
        logit += (oldpeak - 1.0) * 0.7;
        logit -= (maxHr - 140) * 0.025;
        const prob = 1 / (1 + Math.exp(-logit));
        const target = rand() < prob ? 1 : 0;

        lines.push(`${age},${sex},${cp},${bp},${chol},${maxHr},${angina},${oldpeak},${target}`);
      }
      return lines.join('\n');
    },
  },
  {
    key: 'iris_species',
    name: 'Iris Botanical Classification',
    filename: 'iris_species.csv',
    taskHint: 'classification',
    defaultTarget: 'Species',
    description: '150 multi-class flower measurements (Setosa, Versicolor, Virginica) for 3-class evaluation.',
    generateCsv: () => {
      const rand = makePrng(303);
      const lines = ['SepalLengthCm,SepalWidthCm,PetalLengthCm,PetalWidthCm,Species'];
      const specs = [
        { name: 'Iris-setosa', sl: [5.0, 0.35], sw: [3.4, 0.38], pl: [1.5, 0.17], pw: [0.25, 0.1] },
        { name: 'Iris-versicolor', sl: [5.9, 0.5], sw: [2.8, 0.31], pl: [4.3, 0.45], pw: [1.3, 0.2] },
        { name: 'Iris-virginica', sl: [6.6, 0.6], sw: [3.0, 0.32], pl: [5.5, 0.52], pw: [2.0, 0.26] },
      ];
      const gauss = () => {
        const u = 1 - rand();
        const v = rand();
        return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
      };
      for (const s of specs) {
        for (let i = 0; i < 50; i++) {
          const sl = Math.max(4.1, s.sl[0] + gauss() * s.sl[1]).toFixed(2);
          const sw = Math.max(2.0, s.sw[0] + gauss() * s.sw[1]).toFixed(2);
          const pl = Math.max(1.0, s.pl[0] + gauss() * s.pl[1]).toFixed(2);
          const pw = Math.max(0.1, s.pw[0] + gauss() * s.pw[1]).toFixed(2);
          lines.push(`${sl},${sw},${pl},${pw},${s.name}`);
        }
      }
      return lines.join('\n');
    },
  },
  {
    key: 'housing_prices',
    name: 'Metro Housing Valuation',
    filename: 'housing_prices.csv',
    taskHint: 'regression',
    defaultTarget: 'SalePriceUSD',
    description: '260 residential property listings with area, bedrooms, neighborhood tier, age, and sale price.',
    generateCsv: () => {
      const rand = makePrng(404);
      const lines = ['SqFtLiving,Bedrooms,Bathrooms,LotSizeSqFt,YearBuilt,Neighborhood,GarageCars,SalePriceUSD'];
      const tiers = ['Downtown', 'Suburban', 'Waterfront', 'Suburban', 'Oakridge'];
      for (let i = 0; i < 260; i++) {
        const nb = tiers[Math.floor(rand() * tiers.length)];
        const sqft = Math.round(950 + rand() * 2400);
        const beds = Math.max(1, Math.min(6, Math.round(sqft / 620 + (rand() - 0.5))));
        const baths = Number(Math.max(1, Math.min(4.5, (beds * 0.75 + rand() * 0.5))).toFixed(1));
        const lot = Math.round(2800 + sqft * 1.6 + rand() * 4500);
        const yearBuilt = Math.round(1960 + rand() * 64);
        const garage = rand() < 0.2 ? 0 : rand() < 0.65 ? 2 : 1;

        const nbPremium =
          nb === 'Waterfront' ? 145000 : nb === 'Downtown' ? 72000 : nb === 'Oakridge' ? 38000 : 12000;
        const noise = (rand() - 0.5) * 26000;
        const price = Math.round(
          92000 +
            sqft * 158 +
            beds * 14500 +
            baths * 18000 +
            garage * 16500 +
            (yearBuilt - 1960) * 1150 +
            nbPremium +
            noise
        );
        const maybeLot = rand() < 0.03 ? '' : lot;
        lines.push(`${sqft},${beds},${baths},${maybeLot},${yearBuilt},${nb},${garage},${price}`);
      }
      return lines.join('\n');
    },
  },
];
