import {
  EpileptorParams,
  X0_CRITICAL,
  ZoneClassification,
  classifyX0,
  createRng,
  simulateEpileptorNetwork,
} from './epileptor';
import { BrainRegion, ObservedRecording, computeEnvelope } from './patients';

export interface NodePosterior {
  regionId: number;
  code: string;
  name: string;
  hasElectrode: boolean;
  priorMean: number;
  priorStd: number;
  mean: number;
  std: number;
  ci95Low: number;
  ci95High: number;
  probEZ: number; // P(x0 >= -1.88 | Y)
  probPZ: number; // P(-2.14 <= x0 < -1.88 | Y)
  probHZ: number; // P(x0 < -2.14 | Y)
  inferredZone: ZoneClassification;
  samples: number[]; // Final posterior ensemble samples
  uncertaintyLevel: 'Low' | 'Moderate' | 'High (Thin Data)';
}

export interface IterationMetric {
  iteration: number;
  rmseEnvelope: number;
  r2Fit: number;
  logPosterior: number;
  meanPosteriorStd: number;
}

export interface ClinicalAgreement {
  ezPrecision: number;
  ezRecall: number;
  ezJaccard: number;
  zoneAccuracy: number;
  flaggedEZ: string[];
  clinicianEZ: string[];
}

export interface InferenceResult {
  nodePosteriors: NodePosterior[];
  ksPosterior: {
    mean: number;
    std: number;
    ci95Low: number;
    ci95High: number;
    samples: number[];
  };
  predictiveMeanLfp: Float64Array[];
  predictiveMeanEnv: Float64Array[];
  predictiveStdEnv: Float64Array[];
  predictiveTimes: Float64Array;
  iterations: IterationMetric[];
  agreement: ClinicalAgreement;
  overallR2: number;
  overallRmse: number;
  elapsedMs: number;
}

export interface InferenceConfig {
  ensembleSize: number;     // M particles (e.g., 28)
  maxIterations: number;    // K EKI iterations (e.g., 5)
  obsNoiseSigma: number;    // Likelihood noise std on envelope features
  duration: number;         // Simulation window (e.g., 1800)
  dt: number;               // Integration step (e.g., 0.08)
  seed?: number;
}

const FEATURES_PER_CHANNEL = 3;

/**
 * Subtract resting baseline noise floor (30th percentile of envelope) so silent
 * channels with Gaussian SEEG measurement noise map cleanly to ~0.
 */
export function subtractNoiseFloor(env: Float64Array): Float64Array {
  const sorted = Array.from(env).sort((a, b) => a - b);
  const floor = sorted[Math.floor(sorted.length * 0.30)] ?? 0;
  const out = new Float64Array(env.length);
  for (let t = 0; t < env.length; t++) {
    out[t] = Math.max(0, env[t] - floor * 1.15);
  }
  return out;
}

function extractObservedFeatureVector(
  envelopes: Float64Array[],
  x1Traces: Float64Array[] | null,
  observedIndices: number[],
  applyNoiseFloor: boolean
): number[] {
  const features: number[] = [];
  for (const idx of observedIndices) {
    const rawEnv = envelopes[idx];
    const env = applyNoiseFloor ? subtractNoiseFloor(rawEnv) : rawEnv;
    const T = env.length;
    const t1 = Math.floor(T * 0.08);
    const t2 = Math.floor(T * 0.34);

    let earlySum = 0;
    for (let t = t1; t < t2; t++) earlySum += env[t];
    const early = (earlySum / Math.max(1, t2 - t1)) * 1.4;

    let totalSum = 0;
    for (let t = t1; t < T; t++) totalSum += env[t];
    const meanEnv = totalSum / Math.max(1, T - t1);

    let duty = 0;
    if (x1Traces) {
      const x1 = x1Traces[idx];
      let ictalCount = 0;
      for (let t = 0; t < x1.length; t++) {
        if (x1[t] > -0.75) ictalCount++;
      }
      duty = (ictalCount / x1.length) * 1.5;
    } else {
      let activeCount = 0;
      for (let t = t1; t < T; t++) {
        if (env[t] > 0.18) activeCount++;
      }
      duty = (activeCount / Math.max(1, T - t1)) * 1.5;
    }

    features.push(early, meanEnv, duty);
  }
  return features;
}

/**
 * Compute graph-localization weights rho[i][j] between node i and observed node j
 * using 1-hop and 2-hop structural connectivity weights so distant unobserved nodes
 * do not suffer spurious Monte Carlo ensemble correlations.
 */
function buildLocalizationMatrix(weights: number[][], observedIndices: number[]): number[][] {
  const N = weights.length;
  const twoHop = Array.from({ length: N }, () => new Array<number>(N).fill(0));
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      let s = 0;
      for (let k = 0; k < N; k++) {
        s += weights[j][k] * weights[k][i];
      }
      twoHop[i][j] = s;
    }
  }

  return Array.from({ length: N }, (_, i) =>
    observedIndices.map((j) => {
      if (i === j) return 1.0;
      const direct = Math.max(weights[j][i], weights[i][j]);
      const indirect = twoHop[i][j];
      return Math.min(1.0, 0.72 * direct + 0.18 * indirect);
    })
  );
}

/** Cholesky + linear solve for symmetric positive definite matrix A * X = B */
function solveSPD(A: number[][], B: number[][]): number[][] {
  const n = A.length;
  const m = B[0].length;
  const L = Array.from({ length: n }, () => new Array<number>(n).fill(0));

  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let sum = A[i][j];
      for (let k = 0; k < j; k++) sum -= L[i][k] * L[j][k];
      if (i === j) {
        L[i][j] = Math.sqrt(Math.max(1e-9, sum));
      } else {
        L[i][j] = sum / L[j][j];
      }
    }
  }

  const Y = Array.from({ length: n }, () => new Array<number>(m).fill(0));
  for (let col = 0; col < m; col++) {
    for (let i = 0; i < n; i++) {
      let sum = B[i][col];
      for (let k = 0; k < i; k++) sum -= L[i][k] * Y[k][col];
      Y[i][col] = sum / L[i][i];
    }
  }

  const X = Array.from({ length: n }, () => new Array<number>(m).fill(0));
  for (let col = 0; col < m; col++) {
    for (let i = n - 1; i >= 0; i--) {
      let sum = Y[i][col];
      for (let k = i + 1; k < n; k++) sum -= L[k][i] * X[k][col];
      X[i][col] = sum / L[i][i];
    }
  }
  return X;
}

function quantileSorted(sorted: number[], q: number): number {
  if (sorted.length === 0) return 0;
  const pos = (sorted.length - 1) * q;
  const base = Math.floor(pos);
  const rest = pos - base;
  if (base + 1 < sorted.length) {
    return sorted[base] + rest * (sorted[base + 1] - sorted[base]);
  }
  return sorted[base];
}

export async function runBayesianInference(
  regions: BrainRegion[],
  weights: number[][],
  baseParams: EpileptorParams,
  observed: ObservedRecording,
  config: InferenceConfig,
  onProgress?: (iter: number, total: number, metric: IterationMetric) => void
): Promise<InferenceResult> {
  const tStart = performance.now();
  const N = regions.length;
  const P = N + 1; // N per-node x0 parameters + 1 global Ks coupling parameter
  const M = config.ensembleSize;
  const K = config.maxIterations;
  const rng = createRng(config.seed ?? 7713);

  const observedIndices = regions
    .map((_, idx) => (observed.hasElectrode[idx] ? idx : -1))
    .filter((idx) => idx >= 0);

  const yObs = extractObservedFeatureVector(observed.envelope, null, observedIndices, true);
  const D = yObs.length;
  const locWeights = buildLocalizationMatrix(weights, observedIndices);

  // Prior: x0_i ~ N(-2.22, 0.38^2), Ks ~ N(baseParams.Ks, 0.22^2)
  const priorMean = new Array<number>(P);
  const priorStd = new Array<number>(P);
  for (let i = 0; i < N; i++) {
    priorMean[i] = -2.22;
    priorStd[i] = 0.38;
  }
  priorMean[N] = baseParams.Ks;
  priorStd[N] = 0.22;

  // Initialize M particles from prior
  let particles: number[][] = Array.from({ length: M }, () =>
    priorMean.map((mu, j) => {
      const val = mu + priorStd[j] * rng.nextGaussian();
      return j < N ? Math.max(-2.85, Math.min(-1.42, val)) : Math.max(-1.4, Math.min(-0.2, val));
    })
  );

  // Augmented observation vector: [yObs (D), priorMean (P)]
  const augY = [...yObs, ...priorMean];
  const augDim = D + P;
  const obsSigma = Math.max(0.05, config.obsNoiseSigma * 0.62);
  const stepAlpha = Math.max(1.0, (K - 1) * 0.42);

  const sampleStride = 32;
  const simDt = Math.min(0.06, config.dt);
  const iterations: IterationMetric[] = [];

  let latestEnvRuns: Float64Array[][] = [];
  let latestLfpRuns: Float64Array[][] = [];
  let latestTimes: Float64Array = new Float64Array(0);

  for (let iter = 0; iter < K; iter++) {
    const gMat: number[][] = Array.from({ length: M }, () => new Array<number>(augDim).fill(0));
    latestEnvRuns = [];
    latestLfpRuns = [];

    for (let m = 0; m < M; m++) {
      const theta = particles[m];
      const x0Vec = theta.slice(0, N);
      const ksVal = theta[N];

      const sim = simulateEpileptorNetwork({
        x0: x0Vec,
        weights,
        params: { ...baseParams, Ks: ksVal, noiseStd: 0 },
        duration: config.duration,
        dt: simDt,
        sampleStride,
        seed: 5000 + iter * 100 + m,
      });

      latestTimes = sim.times;
      const envPerNode = sim.lfp.map((trace) => computeEnvelope(trace, 8));
      latestEnvRuns.push(envPerNode);
      latestLfpRuns.push(sim.lfp);

      const feat = extractObservedFeatureVector(envPerNode, sim.x1, observedIndices, true);
      for (let d = 0; d < D; d++) gMat[m][d] = feat[d];
      for (let p = 0; p < P; p++) gMat[m][D + p] = theta[p];
    }

    const thetaMean = new Array<number>(P).fill(0);
    const gMean = new Array<number>(augDim).fill(0);
    for (let m = 0; m < M; m++) {
      for (let p = 0; p < P; p++) thetaMean[p] += particles[m][p] / M;
      for (let d = 0; d < augDim; d++) gMean[d] += gMat[m][d] / M;
    }

    let mseFeat = 0;
    let featObsMean = 0;
    for (let d = 0; d < D; d++) featObsMean += yObs[d] / Math.max(1, D);
    let featSsTot = 0;
    for (let d = 0; d < D; d++) {
      const err = yObs[d] - gMean[d];
      mseFeat += err * err;
      const tot = yObs[d] - featObsMean;
      featSsTot += tot * tot;
    }
    const rmseEnvelope = D > 0 ? Math.sqrt(mseFeat / D) : 0;
    const r2Fit = featSsTot > 1e-8 ? Math.max(0, Math.min(1, 1 - mseFeat / featSsTot)) : 0;

    let priorPenalty = 0;
    for (let p = 0; p < P; p++) {
      const z = (thetaMean[p] - priorMean[p]) / priorStd[p];
      priorPenalty += 0.5 * z * z;
    }
    const logPosterior = -0.5 * (mseFeat / (obsSigma * obsSigma)) - priorPenalty;

    let avgStd = 0;
    for (let i = 0; i < N; i++) {
      let v = 0;
      for (let m = 0; m < M; m++) {
        const diff = particles[m][i] - thetaMean[i];
        v += diff * diff;
      }
      avgStd += Math.sqrt(v / Math.max(1, M - 1));
    }
    avgStd /= N;

    const metric: IterationMetric = {
      iteration: iter + 1,
      rmseEnvelope,
      r2Fit,
      logPosterior,
      meanPosteriorStd: avgStd,
    };
    iterations.push(metric);
    onProgress?.(iter + 1, K, metric);

    if (iter === K - 1) break;

    const Ctg = Array.from({ length: P }, () => new Array<number>(augDim).fill(0));
    const Cgg = Array.from({ length: augDim }, () => new Array<number>(augDim).fill(0));

    for (let m = 0; m < M; m++) {
      for (let p = 0; p < P; p++) {
        const dtVal = particles[m][p] - thetaMean[p];
        for (let d = 0; d < augDim; d++) {
          Ctg[p][d] += (dtVal * (gMat[m][d] - gMean[d])) / (M - 1);
        }
      }
      for (let d1 = 0; d1 < augDim; d1++) {
        const dg1 = gMat[m][d1] - gMean[d1];
        for (let d2 = 0; d2 <= d1; d2++) {
          Cgg[d1][d2] += (dg1 * (gMat[m][d2] - gMean[d2])) / (M - 1);
        }
      }
    }

    // Apply structural localization to Ctg
    for (let i = 0; i < N; i++) {
      for (let obsPos = 0; obsPos < observedIndices.length; obsPos++) {
        const loc = locWeights[i][obsPos];
        const baseD = obsPos * FEATURES_PER_CHANNEL;
        for (let f = 0; f < FEATURES_PER_CHANNEL; f++) {
          Ctg[i][baseD + f] *= loc;
        }
      }
      for (let p2 = 0; p2 < P; p2++) {
        if (i !== p2) Ctg[i][D + p2] = 0;
      }
    }

    // Shrink off-diagonal Cgg terms by 0.55 to eliminate spurious cross-hemisphere leakage when M ~ D
    const shrinkage = 0.55;
    for (let d1 = 0; d1 < augDim; d1++) {
      for (let d2 = 0; d2 < d1; d2++) {
        // Keep within-channel / parameter-self structure stronger than distant cross-channel terms
        const sameBlock =
          (d1 < D && d2 < D && Math.floor(d1 / FEATURES_PER_CHANNEL) === Math.floor(d2 / FEATURES_PER_CHANNEL)) ||
          d1 === d2;
        const factor = sameBlock ? 1.0 : 1.0 - shrinkage;
        Cgg[d1][d2] *= factor;
        Cgg[d2][d1] = Cgg[d1][d2];
      }
      if (d1 < D) {
        Cgg[d1][d1] += stepAlpha * obsSigma * obsSigma;
      } else {
        const pIdx = d1 - D;
        Cgg[d1][d1] += stepAlpha * priorStd[pIdx] * priorStd[pIdx];
      }
    }

    const CtgT = Array.from({ length: augDim }, (_, d) =>
      Array.from({ length: P }, (__, p) => Ctg[p][d])
    );
    const KT = solveSPD(Cgg, CtgT);

    const sqrtAlpha = Math.sqrt(stepAlpha);
    const nextParticles: number[][] = Array.from({ length: M }, () => new Array<number>(P));
    for (let m = 0; m < M; m++) {
      const residual = new Array<number>(augDim);
      for (let d = 0; d < augDim; d++) {
        const noiseScale = d < D ? sqrtAlpha * obsSigma : sqrtAlpha * priorStd[d - D];
        const perturbedY = augY[d] + noiseScale * rng.nextGaussian();
        residual[d] = perturbedY - gMat[m][d];
      }
      for (let p = 0; p < P; p++) {
        let delta = 0;
        for (let d = 0; d < augDim; d++) {
          delta += KT[d][p] * residual[d];
        }
        // Small tempered exploration jitter to avoid particle collapse
        const jitter = p < N && !observed.hasElectrode[p] ? 0.045 * rng.nextGaussian() : 0.015 * rng.nextGaussian();
        const updated = particles[m][p] + delta + jitter;
        nextParticles[m][p] =
          p < N
            ? Math.max(-2.95, Math.min(-1.35, updated))
            : Math.max(-1.5, Math.min(-0.15, updated));
      }
    }
    particles = nextParticles;

    await new Promise((resolve) => setTimeout(resolve, 0));
  }

  const nodePosteriors: NodePosterior[] = regions.map((region, i) => {
    const samples = particles.map((p) => p[i]);
    const sorted = [...samples].sort((a, b) => a - b);
    const mean = samples.reduce((acc, v) => acc + v, 0) / M;
    const variance =
      samples.reduce((acc, v) => acc + (v - mean) * (v - mean), 0) / Math.max(1, M - 1);
    const std = Math.sqrt(variance);
    const ci95Low = quantileSorted(sorted, 0.025);
    const ci95High = quantileSorted(sorted, 0.975);

    const countEZ = samples.filter((v) => v >= -1.88).length;
    const countPZ = samples.filter((v) => v >= -2.14 && v < -1.88).length;
    const countHZ = samples.filter((v) => v < -2.14).length;

    const probEZ = countEZ / M;
    const probPZ = countPZ / M;
    const probHZ = countHZ / M;

    const inferredZone: ZoneClassification =
      mean >= -1.88 || probEZ >= 0.5
        ? 'EZ'
        : mean >= -2.14 || probEZ + probPZ >= 0.5
          ? 'PZ'
          : 'HZ';

    const uncertaintyLevel: NodePosterior['uncertaintyLevel'] =
      std > 0.22 ? 'High (Thin Data)' : std > 0.12 ? 'Moderate' : 'Low';

    return {
      regionId: region.id,
      code: region.code,
      name: region.name,
      hasElectrode: observed.hasElectrode[i],
      priorMean: priorMean[i],
      priorStd: priorStd[i],
      mean,
      std,
      ci95Low,
      ci95High,
      probEZ,
      probPZ,
      probHZ,
      inferredZone,
      samples,
      uncertaintyLevel,
    };
  });

  const ksSamples = particles.map((p) => p[N]);
  const ksSorted = [...ksSamples].sort((a, b) => a - b);
  const ksMean = ksSamples.reduce((a, b) => a + b, 0) / M;
  const ksStd = Math.sqrt(
    ksSamples.reduce((a, v) => a + (v - ksMean) * (v - ksMean), 0) / Math.max(1, M - 1)
  );

  const T = latestTimes.length;
  const predictiveMeanLfp = Array.from({ length: N }, () => new Float64Array(T));
  const predictiveMeanEnv = Array.from({ length: N }, () => new Float64Array(T));
  const predictiveStdEnv = Array.from({ length: N }, () => new Float64Array(T));

  for (let i = 0; i < N; i++) {
    for (let t = 0; t < T; t++) {
      let sumLfp = 0;
      let sumEnv = 0;
      for (let m = 0; m < M; m++) {
        sumLfp += latestLfpRuns[m][i][t];
        sumEnv += latestEnvRuns[m][i][t];
      }
      const mLfp = sumLfp / M;
      const mEnv = sumEnv / M;
      predictiveMeanLfp[i][t] = mLfp;
      predictiveMeanEnv[i][t] = mEnv;

      let vEnv = 0;
      for (let m = 0; m < M; m++) {
        const d = latestEnvRuns[m][i][t] - mEnv;
        vEnv += d * d;
      }
      predictiveStdEnv[i][t] = Math.sqrt(vEnv / Math.max(1, M - 1));
    }
  }

  const flaggedEZ = nodePosteriors.filter((n) => n.inferredZone === 'EZ').map((n) => n.code);
  const clinicianEZ = regions.filter((r) => r.clinicianZone === 'EZ').map((r) => r.code);
  const tp = flaggedEZ.filter((c) => clinicianEZ.includes(c)).length;
  const ezPrecision = flaggedEZ.length > 0 ? tp / flaggedEZ.length : clinicianEZ.length === 0 ? 1 : 0;
  const ezRecall = clinicianEZ.length > 0 ? tp / clinicianEZ.length : 1;
  const unionSize = new Set([...flaggedEZ, ...clinicianEZ]).size;
  const ezJaccard = unionSize > 0 ? tp / unionSize : 1;
  const exactZoneMatches = regions.filter(
    (r, idx) => r.clinicianZone === nodePosteriors[idx].inferredZone
  ).length;
  const zoneAccuracy = exactZoneMatches / N;

  const finalIter = iterations[iterations.length - 1];

  return {
    nodePosteriors,
    ksPosterior: {
      mean: ksMean,
      std: ksStd,
      ci95Low: quantileSorted(ksSorted, 0.025),
      ci95High: quantileSorted(ksSorted, 0.975),
      samples: ksSamples,
    },
    predictiveMeanLfp,
    predictiveMeanEnv,
    predictiveStdEnv,
    predictiveTimes: latestTimes,
    iterations,
    agreement: {
      ezPrecision,
      ezRecall,
      ezJaccard,
      zoneAccuracy,
      flaggedEZ,
      clinicianEZ,
    },
    overallR2: finalIter?.r2Fit ?? 0,
    overallRmse: finalIter?.rmseEnvelope ?? 0,
    elapsedMs: Math.round(performance.now() - tStart),
  };
}

export { X0_CRITICAL, classifyX0 };
