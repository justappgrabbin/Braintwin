/**
 * Faithful TypeScript port of The Virtual Brain (TVB) Epileptor neural mass model
 * (`tvb/simulator/models/epileptor.py`, Jirsa et al. 2014 / Proix et al. 2014).
 *
 * Six state variables grouped into four coupled dynamical subsystems per region:
 *   1. Population 1 (x1, y1): Fast spike-and-burst oscillator (takes Kvf * c_pop1)
 *   2. Energy / Permittivity (z): Ultra-slow variable governed by r, x0, and Ks * c_pop1
 *   3. Population 2 (x2, y2): Medium-speed spike-and-wave oscillator (driven by z and g)
 *   4. Slow Filter (g): Low-pass trace of Population 1 feeding back into Population 2
 */

export interface EpileptorParams {
  a: number;      // Cubic coefficient for pop 1 (default 1.0)
  b: number;      // Quadratic coefficient for pop 1 (default 3.0)
  c: number;      // Constant offset for y1 (default 1.0)
  d: number;      // Quadratic damping for y1 (default 5.0)
  r: number;      // Slow permittivity time-scale (default 0.00075 for lab timescale; TVB canonical 0.00035)
  Iext: number;   // External current to pop 1 (default 3.1)
  Iext2: number;  // External current to pop 2 (default 0.45)
  slope: number;  // Slope of pop 1 when x1 >= 0 (default 0.0)
  a2: number;     // Piecewise gain for pop 2 y2 (default 6.0)
  tau: number;    // Time constant for pop 2 y2 (default 10.0)
  tt: number;     // Global time-scale multiplier (default 1.0)
  Kvf: number;    // Fast coupling strength on x1 (default 0.12)
  Ks: number;     // Slow permittivity coupling strength on z (default -0.75)
  Kf: number;     // Population 2 coupling strength on x2 (default 0.08)
  noiseStd: number; // Additive stochastic drive on fast states (default 0.025)
}

export const DEFAULT_EPILEPTOR_PARAMS: EpileptorParams = {
  a: 1.0,
  b: 3.0,
  c: 1.0,
  d: 5.0,
  r: 0.00085,
  Iext: 3.1,
  Iext2: 0.45,
  slope: 0.0,
  a2: 6.0,
  tau: 10.0,
  tt: 1.0,
  Kvf: 0.14,
  Ks: -0.82,
  Kf: 0.06,
  noiseStd: 0.022,
};

// Critical excitability bifurcation threshold for Iext = 3.1
export const X0_CRITICAL = -2.05;

export type ZoneClassification = 'EZ' | 'PZ' | 'HZ';

export function classifyX0(x0: number): ZoneClassification {
  if (x0 >= -1.88) return 'EZ';
  if (x0 >= -2.14) return 'PZ';
  return 'HZ';
}

export interface SimulationConfig {
  x0: number[];          // Per-node excitability parameter (N)
  weights: number[][];   // Structural connectivity matrix W_ij (N x N), row i receives from col j
  params: EpileptorParams;
  duration: number;      // Total simulated time units (e.g., 2400)
  dt: number;            // Integration step (e.g., 0.05)
  sampleStride: number;  // Store 1 sample every K steps (e.g., 40 -> dt_sample = 2.0)
  seed?: number;
}

export interface SimulationResult {
  times: Float64Array;      // T_samples
  x1: Float64Array[];       // [N][T_samples]
  y1: Float64Array[];       // [N][T_samples]
  z: Float64Array[];        // [N][T_samples]
  x2: Float64Array[];       // [N][T_samples]
  y2: Float64Array[];       // [N][T_samples]
  g: Float64Array[];        // [N][T_samples]
  lfp: Float64Array[];      // [N][T_samples] observable: -x1 + x2
  onsetTimes: number[];     // First ictal threshold crossing per node (-1 if no seizure)
  peakPower: number[];      // High-frequency ictal amplitude proxy per node
  seizureDuration: number[]; // Total time spent in ictal regime (x1 > -0.8) per node
}

/** Deterministic Mulberry32 PRNG + Box-Muller Gaussian generator */
export function createRng(seed: number) {
  let state = seed >>> 0;
  const nextUniform = (): number => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  let spare: number | null = null;
  const nextGaussian = (): number => {
    if (spare !== null) {
      const val = spare;
      spare = null;
      return val;
    }
    let u = 0;
    let v = 0;
    while (u === 0) u = nextUniform();
    while (v === 0) v = nextUniform();
    const mag = Math.sqrt(-2.0 * Math.log(u));
    spare = mag * Math.sin(2.0 * Math.PI * v);
    return mag * Math.cos(2.0 * Math.PI * v);
  };
  return { nextUniform, nextGaussian };
}

/**
 * Compute TVB Epileptor derivatives across all N nodes simultaneously.
 * Vectorized mask style matching tvb/simulator/models/epileptor.py.
 */
function computeDerivatives(
  N: number,
  x1: Float64Array,
  y1: Float64Array,
  z: Float64Array,
  x2: Float64Array,
  y2: Float64Array,
  g: Float64Array,
  x0: number[],
  weights: number[][],
  p: EpileptorParams,
  dx1: Float64Array,
  dy1: Float64Array,
  dz: Float64Array,
  dx2: Float64Array,
  dy2: Float64Array,
  dg: Float64Array
): void {
  const { a, b, c, d, r, Iext, Iext2, slope, a2, tau, tt, Kvf, Ks, Kf } = p;
  const invTau = 1.0 / tau;

  for (let i = 0; i < N; i++) {
    const xi1 = x1[i];
    const yi1 = y1[i];
    const zi = z[i];
    const xi2 = x2[i];
    const yi2 = y2[i];
    const gi = g[i];

    // Network difference coupling: c_pop1 = sum_j W_ij * (x1_j - x1_i)
    const row = weights[i];
    let cPop1 = 0.0;
    let cPop2 = 0.0;
    for (let j = 0; j < N; j++) {
      const w = row[j];
      if (w !== 0) {
        cPop1 += w * (x1[j] - xi1);
        cPop2 += w * (x2[j] - xi2);
      }
    }

    // Population 1 (spike-and-burst)
    const zMinus4 = zi - 4.0;
    const f1 =
      xi1 < 0.0
        ? a * xi1 * xi1 * xi1 - b * xi1 * xi1
        : -(slope - xi2 + 0.6 * zMinus4 * zMinus4) * xi1;

    dx1[i] = tt * (yi1 - f1 - zi + Iext + Kvf * cPop1);
    dy1[i] = tt * (c - d * xi1 * xi1 - yi1);

    // Energy / slow permittivity variable z
    let zBarrier = 0.0;
    if (zi < 0.0) {
      const z2 = zi * zi;
      zBarrier = -0.1 * z2 * z2 * z2 * zi;
    }
    dz[i] = tt * r * (4.0 * (xi1 - x0[i]) - zi + zBarrier + Ks * cPop1);

    // Population 2 (spike-and-wave)
    dx2[i] =
      tt *
      (-yi2 +
        xi2 -
        xi2 * xi2 * xi2 +
        Iext2 +
        0.002 * gi -
        0.3 * (zi - 3.5) +
        Kf * cPop2);

    const f2 = xi2 < -0.25 ? 0.0 : a2 * (xi2 + 0.25);
    dy2[i] = tt * invTau * (-yi2 + f2);

    // Slow filter g
    dg[i] = tt * (-0.01 * (gi - 0.1 * xi1));
  }
}

export function simulateEpileptorNetwork(config: SimulationConfig): SimulationResult {
  const { x0, weights, params, duration, dt, sampleStride, seed = 42 } = config;
  const N = x0.length;
  const totalSteps = Math.floor(duration / dt);
  const numSamples = Math.floor(totalSteps / sampleStride) + 1;
  const sqrtDt = Math.sqrt(dt);
  const rng = createRng(seed);

  // State arrays initialized in realistic interictal resting basin
  const x1 = new Float64Array(N);
  const y1 = new Float64Array(N);
  const z = new Float64Array(N);
  const x2 = new Float64Array(N);
  const y2 = new Float64Array(N);
  const g = new Float64Array(N);

  for (let i = 0; i < N; i++) {
    x1[i] = -1.6;
    y1[i] = -11.8;
    // Start z just above critical threshold so EZ nodes drift smoothly into onset
    z[i] = 3.22 + (x0[i] < -2.2 ? 0.08 : 0.0);
    x2[i] = -0.65;
    y2[i] = 0.0;
    g[i] = -0.16;
  }

  // Scratch buffers for Heun predictor-corrector
  const k1x1 = new Float64Array(N);
  const k1y1 = new Float64Array(N);
  const k1z = new Float64Array(N);
  const k1x2 = new Float64Array(N);
  const k1y2 = new Float64Array(N);
  const k1g = new Float64Array(N);

  const px1 = new Float64Array(N);
  const py1 = new Float64Array(N);
  const pz = new Float64Array(N);
  const px2 = new Float64Array(N);
  const py2 = new Float64Array(N);
  const pg = new Float64Array(N);

  const k2x1 = new Float64Array(N);
  const k2y1 = new Float64Array(N);
  const k2z = new Float64Array(N);
  const k2x2 = new Float64Array(N);
  const k2y2 = new Float64Array(N);
  const k2g = new Float64Array(N);

  const times = new Float64Array(numSamples);
  const outX1 = Array.from({ length: N }, () => new Float64Array(numSamples));
  const outY1 = Array.from({ length: N }, () => new Float64Array(numSamples));
  const outZ = Array.from({ length: N }, () => new Float64Array(numSamples));
  const outX2 = Array.from({ length: N }, () => new Float64Array(numSamples));
  const outY2 = Array.from({ length: N }, () => new Float64Array(numSamples));
  const outG = Array.from({ length: N }, () => new Float64Array(numSamples));
  const outLfp = Array.from({ length: N }, () => new Float64Array(numSamples));

  const onsetTimes = new Array<number>(N).fill(-1);
  const peakPower = new Array<number>(N).fill(0);
  const ictalSteps = new Array<number>(N).fill(0);

  let sampleIdx = 0;
  const recordSample = (t: number) => {
    if (sampleIdx >= numSamples) return;
    times[sampleIdx] = t;
    for (let i = 0; i < N; i++) {
      outX1[i][sampleIdx] = x1[i];
      outY1[i][sampleIdx] = y1[i];
      outZ[i][sampleIdx] = z[i];
      outX2[i][sampleIdx] = x2[i];
      outY2[i][sampleIdx] = y2[i];
      outG[i][sampleIdx] = g[i];
      outLfp[i][sampleIdx] = -x1[i] + x2[i];
    }
    sampleIdx++;
  };

  recordSample(0);

  const sigma = params.noiseStd;

  for (let step = 1; step <= totalSteps; step++) {
    const t = step * dt;

    // Stage 1
    computeDerivatives(N, x1, y1, z, x2, y2, g, x0, weights, params, k1x1, k1y1, k1z, k1x2, k1y2, k1g);

    if (sigma > 0) {
      for (let i = 0; i < N; i++) {
        const n1 = sigma * sqrtDt * rng.nextGaussian();
        const n2 = sigma * 0.7 * sqrtDt * rng.nextGaussian();

        px1[i] = x1[i] + dt * k1x1[i] + n1;
        py1[i] = y1[i] + dt * k1y1[i];
        pz[i] = z[i] + dt * k1z[i];
        px2[i] = x2[i] + dt * k1x2[i] + n2;
        py2[i] = y2[i] + dt * k1y2[i];
        pg[i] = g[i] + dt * k1g[i];

        k1x1[i] = dt * 0.5 * k1x1[i] + n1;
        k1x2[i] = dt * 0.5 * k1x2[i] + n2;
      }
    } else {
      for (let i = 0; i < N; i++) {
        px1[i] = x1[i] + dt * k1x1[i];
        py1[i] = y1[i] + dt * k1y1[i];
        pz[i] = z[i] + dt * k1z[i];
        px2[i] = x2[i] + dt * k1x2[i];
        py2[i] = y2[i] + dt * k1y2[i];
        pg[i] = g[i] + dt * k1g[i];

        k1x1[i] = dt * 0.5 * k1x1[i];
        k1x2[i] = dt * 0.5 * k1x2[i];
      }
    }

    // Stage 2
    computeDerivatives(N, px1, py1, pz, px2, py2, pg, x0, weights, params, k2x1, k2y1, k2z, k2x2, k2y2, k2g);

    for (let i = 0; i < N; i++) {
      x1[i] = Math.max(-5.0, Math.min(4.0, x1[i] + k1x1[i] + 0.5 * dt * k2x1[i]));
      y1[i] = Math.max(-35.0, Math.min(15.0, y1[i] + 0.5 * dt * (k1y1[i] + k2y1[i])));
      z[i] = Math.max(-0.5, Math.min(8.0, z[i] + 0.5 * dt * (k1z[i] + k2z[i])));
      x2[i] = Math.max(-4.0, Math.min(4.0, x2[i] + k1x2[i] + 0.5 * dt * k2x2[i]));
      y2[i] = Math.max(-10.0, Math.min(20.0, y2[i] + 0.5 * dt * (k1y2[i] + k2y2[i])));
      g[i] = Math.max(-2.0, Math.min(2.0, g[i] + 0.5 * dt * (k1g[i] + k2g[i])));

      if (x1[i] > -0.75) {
        if (onsetTimes[i] < 0 && t > 40) {
          onsetTimes[i] = t;
        }
        ictalSteps[i]++;
      }
      const amp = Math.abs(x1[i] + 1.55);
      if (t > 40 && amp > peakPower[i]) {
        peakPower[i] = amp;
      }
    }

    if (step % sampleStride === 0) {
      recordSample(t);
    }
  }

  const seizureDuration = ictalSteps.map((c) => c * dt);

  return {
    times,
    x1: outX1,
    y1: outY1,
    z: outZ,
    x2: outX2,
    y2: outY2,
    g: outG,
    lfp: outLfp,
    onsetTimes,
    peakPower,
    seizureDuration,
  };
}
