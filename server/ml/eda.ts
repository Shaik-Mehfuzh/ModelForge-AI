import { DatasetRecord, EdaReport, TaskType } from './types.ts';
import { parseCsvRows, quantileSorted } from './csv.ts';

function pearsonCorrelation(xs: number[], ys: number[]): number {
  const n = xs.length;
  if (n < 3) return 0;
  let sumX = 0;
  let sumY = 0;
  for (let i = 0; i < n; i++) {
    sumX += xs[i];
    sumY += ys[i];
  }
  const meanX = sumX / n;
  const meanY = sumY / n;
  let num = 0;
  let denX = 0;
  let denY = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - meanX;
    const dy = ys[i] - meanY;
    num += dx * dy;
    denX += dx * dx;
    denY += dy * dy;
  }
  const denom = Math.sqrt(denX * denY);
  if (denom < 1e-12) return 0;
  return Number((num / denom).toFixed(3));
}

export function generateEdaReport(dataset: DatasetRecord): EdaReport {
  const { rows } = parseCsvRows(dataset.rawCsv);
  const numericalStats = dataset.columnProfiles.filter(
    (c) => c.inferredType === 'numerical' && !c.isIdLike
  );
  const categoricalStats = dataset.columnProfiles.filter(
    (c) => c.inferredType !== 'numerical' && !c.isIdLike
  );

  const numericCols = numericalStats.map((c) => c.name);
  const corrMatrix: number[][] = numericCols.map((colA) =>
    numericCols.map((colB) => {
      if (colA === colB) return 1;
      const xs: number[] = [];
      const ys: number[] = [];
      for (const r of rows) {
        const a = r[colA];
        const b = r[colB];
        if (typeof a === 'number' && typeof b === 'number') {
          xs.push(a);
          ys.push(b);
        }
      }
      return pearsonCorrelation(xs, ys);
    })
  );

  // Histograms (up to 12 bins)
  const histograms = numericalStats.map((profile) => {
    const vals = rows
      .map((r) => r[profile.name])
      .filter((v): v is number => typeof v === 'number');
    if (vals.length === 0) {
      return { column: profile.name, bins: [] };
    }
    const min = Math.min(...vals);
    const max = Math.max(...vals);
    const span = max - min;
    const nBins = Math.min(12, Math.max(5, Math.ceil(Math.sqrt(vals.length) / 1.5)));
    if (span < 1e-9) {
      return {
        column: profile.name,
        bins: [{ label: String(min), count: vals.length, start: min, end: max }],
      };
    }
    const step = span / nBins;
    const counts = new Array(nBins).fill(0);
    for (const v of vals) {
      const idx = Math.min(nBins - 1, Math.floor((v - min) / step));
      counts[idx] += 1;
    }
    const bins = counts.map((count, i) => {
      const start = min + i * step;
      const end = start + step;
      const fmt = (n: number) => (Math.abs(n) >= 1000 ? `${(n / 1000).toFixed(1)}k` : n.toFixed(1));
      return {
        label: `${fmt(start)}–${fmt(end)}`,
        count,
        start: Number(start.toFixed(3)),
        end: Number(end.toFixed(3)),
      };
    });
    return { column: profile.name, bins };
  });

  // Box Plots
  const boxPlots = numericalStats.map((profile) => {
    const vals = rows
      .map((r) => r[profile.name])
      .filter((v): v is number => typeof v === 'number')
      .sort((a, b) => a - b);
    if (vals.length === 0) {
      return {
        column: profile.name,
        min: 0,
        q25: 0,
        median: 0,
        q75: 0,
        max: 0,
        iqr: 0,
        lowerFence: 0,
        upperFence: 0,
        outliers: [],
      };
    }
    const q25 = quantileSorted(vals, 0.25);
    const median = quantileSorted(vals, 0.5);
    const q75 = quantileSorted(vals, 0.75);
    const iqr = q75 - q25;
    const lowerFence = q25 - 1.5 * iqr;
    const upperFence = q75 + 1.5 * iqr;
    const outliers = vals.filter((v) => v < lowerFence || v > upperFence).slice(0, 25);
    return {
      column: profile.name,
      min: Number(vals[0].toFixed(3)),
      q25: Number(q25.toFixed(3)),
      median: Number(median.toFixed(3)),
      q75: Number(q75.toFixed(3)),
      max: Number(vals[vals.length - 1].toFixed(3)),
      iqr: Number(iqr.toFixed(3)),
      lowerFence: Number(lowerFence.toFixed(3)),
      upperFence: Number(upperFence.toFixed(3)),
      outliers,
    };
  });

  // Missingness by column
  const missingByColumn = dataset.columnProfiles.map((c) => ({
    column: c.name,
    missingCount: c.missingCount,
    missingPct: c.missingPct,
  }));

  // Scatter pairs: top correlated numeric pairs (up to 6 pairs)
  const candidatePairs: { i: number; j: number; absCorr: number; corr: number }[] = [];
  for (let i = 0; i < numericCols.length; i++) {
    for (let j = i + 1; j < numericCols.length; j++) {
      const corr = corrMatrix[i][j];
      candidatePairs.push({ i, j, absCorr: Math.abs(corr), corr });
    }
  }
  candidatePairs.sort((a, b) => b.absCorr - a.absCorr);

  const labelCol = categoricalStats[categoricalStats.length - 1]?.name;
  const scatterPairs = candidatePairs.slice(0, 6).map(({ i, j, corr }) => {
    const xCol = numericCols[i];
    const yCol = numericCols[j];
    const points: { x: number; y: number; label?: string }[] = [];
    for (const r of rows) {
      const xv = r[xCol];
      const yv = r[yCol];
      if (typeof xv === 'number' && typeof yv === 'number') {
        points.push({
          x: xv,
          y: yv,
          label: labelCol && r[labelCol] !== null ? String(r[labelCol]) : undefined,
        });
      }
      if (points.length >= 250) break;
    }
    return { xCol, yCol, correlation: corr, points };
  });

  // Target distributions for every suitable column
  const targetDistributions: EdaReport['targetDistributions'] = {};
  for (const col of dataset.columnProfiles) {
    if (col.isIdLike || col.isConstant) continue;
    const isLikelyClass =
      col.inferredType !== 'numerical' || (col.uniqueCount <= 12 && Number.isInteger(col.min ?? 0) && Number.isInteger(col.max ?? 0));
    const taskType: TaskType = isLikelyClass ? 'classification' : 'regression';

    if (taskType === 'classification') {
      const counts = new Map<string, number>();
      let total = 0;
      for (const r of rows) {
        const v = r[col.name];
        if (v !== null && v !== undefined) {
          const key = String(v);
          counts.set(key, (counts.get(key) ?? 0) + 1);
          total += 1;
        }
      }
      const classes = Array.from(counts.entries())
        .sort((a, b) => b[1] - a[1])
        .slice(0, 15)
        .map(([label, count]) => ({
          label,
          count,
          pct: Number(((count / Math.max(1, total)) * 100).toFixed(1)),
        }));
      targetDistributions[col.name] = { type: 'classification', classes };
    } else {
      const hist = histograms.find((h) => h.column === col.name);
      targetDistributions[col.name] = {
        type: 'regression',
        bins: (hist?.bins ?? []).map((b) => ({ label: b.label, count: b.count })),
      };
    }
  }

  return {
    datasetId: dataset.id,
    numericalStats,
    categoricalStats,
    correlationMatrix: {
      columns: numericCols,
      values: corrMatrix,
    },
    histograms,
    boxPlots,
    missingByColumn,
    scatterPairs,
    targetDistributions,
  };
}
