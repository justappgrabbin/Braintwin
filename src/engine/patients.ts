import {
  DEFAULT_EPILEPTOR_PARAMS,
  EpileptorParams,
  SimulationResult,
  ZoneClassification,
  createRng,
  simulateEpileptorNetwork,
} from './epileptor';

export interface BrainRegion {
  id: number;
  code: string;
  name: string;
  hemisphere: 'L' | 'R';
  lobe: string;
  x: number; // 0..100 normalized anatomical canvas coordinate
  y: number; // 0..100 normalized anatomical canvas coordinate
  clinicianZone: ZoneClassification;
  trueX0: number;
  hasElectrode: boolean;
}

export interface PatientPreset {
  id: string;
  code: string;
  title: string;
  subtitle: string;
  clinicalSummary: string;
  regions: BrainRegion[];
  weights: number[][];
  params: EpileptorParams;
  obsNoiseStd: number;
  seed: number;
}

const REGION_SCAFFOLD: Omit<BrainRegion, 'clinicianZone' | 'trueX0' | 'hasElectrode'>[] = [
  { id: 0, code: 'L-HPC', name: 'Left Hippocampus', hemisphere: 'L', lobe: 'Mesial Temporal', x: 34, y: 58 },
  { id: 1, code: 'L-AMG', name: 'Left Amygdala', hemisphere: 'L', lobe: 'Mesial Temporal', x: 31, y: 45 },
  { id: 2, code: 'L-ENT', name: 'Left Entorhinal Cortex', hemisphere: 'L', lobe: 'Parahippocampal', x: 26, y: 66 },
  { id: 3, code: 'L-TMP', name: 'Left Temporal Pole', hemisphere: 'L', lobe: 'Lateral Temporal', x: 18, y: 39 },
  { id: 4, code: 'L-INS', name: 'Left Anterior Insula', hemisphere: 'L', lobe: 'Insular', x: 32, y: 32 },
  { id: 5, code: 'L-ORB', name: 'Left Orbitofrontal', hemisphere: 'L', lobe: 'Prefrontal', x: 35, y: 17 },
  { id: 6, code: 'R-HPC', name: 'Right Hippocampus', hemisphere: 'R', lobe: 'Mesial Temporal', x: 66, y: 58 },
  { id: 7, code: 'R-AMG', name: 'Right Amygdala', hemisphere: 'R', lobe: 'Mesial Temporal', x: 69, y: 45 },
  { id: 8, code: 'R-ENT', name: 'Right Entorhinal Cortex', hemisphere: 'R', lobe: 'Parahippocampal', x: 74, y: 66 },
  { id: 9, code: 'R-TMP', name: 'Right Temporal Pole', hemisphere: 'R', lobe: 'Lateral Temporal', x: 82, y: 39 },
  { id: 10, code: 'R-INS', name: 'Right Anterior Insula', hemisphere: 'R', lobe: 'Insular', x: 68, y: 32 },
  { id: 11, code: 'R-ORB', name: 'Right Orbitofrontal', hemisphere: 'R', lobe: 'Prefrontal', x: 65, y: 17 },
];

function createBaseMatrix(overrides: Array<[number, number, number]> = []): number[][] {
  const N = 12;
  const W = Array.from({ length: N }, () => new Array<number>(N).fill(0));
  const setSym = (i: number, j: number, w: number) => {
    W[i][j] = w;
    W[j][i] = w;
  };

  // Left hemisphere structural tracts (diffusion MRI tractography weights)
  setSym(0, 1, 0.84); // L-HPC <-> L-AMG
  setSym(0, 2, 0.90); // L-HPC <-> L-ENT
  setSym(1, 2, 0.56); // L-AMG <-> L-ENT
  setSym(1, 3, 0.72); // L-AMG <-> L-TMP
  setSym(2, 3, 0.62); // L-ENT <-> L-TMP
  setSym(1, 4, 0.66); // L-AMG <-> L-INS
  setSym(3, 4, 0.44); // L-TMP <-> L-INS
  setSym(4, 5, 0.68); // L-INS <-> L-ORB
  setSym(1, 5, 0.36); // L-AMG <-> L-ORB

  // Right hemisphere structural tracts
  setSym(6, 7, 0.84); // R-HPC <-> R-AMG
  setSym(6, 8, 0.90); // R-HPC <-> R-ENT
  setSym(7, 8, 0.56); // R-AMG <-> R-ENT
  setSym(7, 9, 0.72); // R-AMG <-> R-TMP
  setSym(8, 9, 0.62); // R-ENT <-> R-TMP
  setSym(7, 10, 0.66); // R-AMG <-> R-INS
  setSym(9, 10, 0.44); // R-TMP <-> R-INS
  setSym(10, 11, 0.68); // R-INS <-> R-ORB
  setSym(7, 11, 0.36); // R-AMG <-> R-ORB

  // Commissural inter-hemispheric connections
  setSym(0, 6, 0.28); // Hippocampal commissure
  setSym(1, 7, 0.24); // Anterior commissure
  setSym(4, 10, 0.18); // Insular commissural
  setSym(5, 11, 0.42); // Prefrontal callosal

  for (const [i, j, w] of overrides) {
    setSym(i, j, w);
  }
  return W;
}

export const PATIENT_PRESETS: PatientPreset[] = [
  {
    id: 'vep-01',
    code: 'VEP-01',
    title: 'Left Mesial Temporal EZ',
    subtitle: 'Unilateral hippocampal-entorhinal focus with anterior temporal spread',
    clinicalSummary:
      'Focal impaired-awareness seizures with left mesial temporal onset on SEEG. Diffusion MRI shows dense ipsilateral uncinate and parahippocampal fiber bundles.',
    regions: REGION_SCAFFOLD.map((r) => {
      const config: Record<number, { trueX0: number; clinicianZone: ZoneClassification; hasElectrode: boolean }> = {
        0: { trueX0: -1.60, clinicianZone: 'EZ', hasElectrode: true },
        1: { trueX0: -2.01, clinicianZone: 'PZ', hasElectrode: true },
        2: { trueX0: -1.66, clinicianZone: 'EZ', hasElectrode: true },
        3: { trueX0: -2.06, clinicianZone: 'PZ', hasElectrode: true },
        4: { trueX0: -2.38, clinicianZone: 'HZ', hasElectrode: true },
        5: { trueX0: -2.48, clinicianZone: 'HZ', hasElectrode: true },
        6: { trueX0: -2.40, clinicianZone: 'HZ', hasElectrode: true },
        7: { trueX0: -2.46, clinicianZone: 'HZ', hasElectrode: true },
        8: { trueX0: -2.50, clinicianZone: 'HZ', hasElectrode: false },
        9: { trueX0: -2.52, clinicianZone: 'HZ', hasElectrode: true },
        10: { trueX0: -2.48, clinicianZone: 'HZ', hasElectrode: true },
        11: { trueX0: -2.54, clinicianZone: 'HZ', hasElectrode: false },
      };
      return { ...r, ...config[r.id] };
    }),
    weights: createBaseMatrix(),
    params: { ...DEFAULT_EPILEPTOR_PARAMS },
    obsNoiseStd: 0.14,
    seed: 1042,
  },
  {
    id: 'vep-02',
    code: 'VEP-02',
    title: 'Bitemporal Propagating Network',
    subtitle: 'Right amygdala focus recruiting contralateral hippocampus across commissure',
    clinicalSummary:
      'Rapid bilateral synchronization via enlarged hippocampal and anterior commissural tracts. Right amygdala initiates ictal discharge before crossing to Left Hippocampus.',
    regions: REGION_SCAFFOLD.map((r) => {
      const config: Record<number, { trueX0: number; clinicianZone: ZoneClassification; hasElectrode: boolean }> = {
        0: { trueX0: -1.98, clinicianZone: 'PZ', hasElectrode: true },
        1: { trueX0: -2.07, clinicianZone: 'PZ', hasElectrode: true },
        2: { trueX0: -2.38, clinicianZone: 'HZ', hasElectrode: false },
        3: { trueX0: -2.44, clinicianZone: 'HZ', hasElectrode: true },
        4: { trueX0: -2.42, clinicianZone: 'HZ', hasElectrode: true },
        5: { trueX0: -2.50, clinicianZone: 'HZ', hasElectrode: false },
        6: { trueX0: -1.96, clinicianZone: 'PZ', hasElectrode: true },
        7: { trueX0: -1.58, clinicianZone: 'EZ', hasElectrode: true },
        8: { trueX0: -2.04, clinicianZone: 'PZ', hasElectrode: true },
        9: { trueX0: -1.65, clinicianZone: 'EZ', hasElectrode: true },
        10: { trueX0: -2.00, clinicianZone: 'PZ', hasElectrode: true },
        11: { trueX0: -2.44, clinicianZone: 'HZ', hasElectrode: false },
      };
      return { ...r, ...config[r.id] };
    }),
    weights: createBaseMatrix([
      [0, 6, 0.62],
      [1, 7, 0.58],
    ]),
    params: { ...DEFAULT_EPILEPTOR_PARAMS, Ks: -0.92, Kvf: 0.16 },
    obsNoiseStd: 0.16,
    seed: 2089,
  },
  {
    id: 'vep-03',
    code: 'VEP-03',
    title: 'Sparse SEEG (Thin-Data Regime)',
    subtitle: '5 of 12 regions instrumented; primary insula focus unobserved directly',
    clinicalSummary:
      'Illustrates the thin-data posterior uncertainty challenge: Left Anterior Insula and Amygdala lack direct depth electrodes, so the twin infers wide credible bounds from downstream propagation.',
    regions: REGION_SCAFFOLD.map((r) => {
      const config: Record<number, { trueX0: number; clinicianZone: ZoneClassification; hasElectrode: boolean }> = {
        0: { trueX0: -2.28, clinicianZone: 'HZ', hasElectrode: true },
        1: { trueX0: -1.72, clinicianZone: 'EZ', hasElectrode: false },
        2: { trueX0: -2.35, clinicianZone: 'HZ', hasElectrode: false },
        3: { trueX0: -2.04, clinicianZone: 'PZ', hasElectrode: true },
        4: { trueX0: -1.61, clinicianZone: 'EZ', hasElectrode: false },
        5: { trueX0: -2.02, clinicianZone: 'PZ', hasElectrode: true },
        6: { trueX0: -2.48, clinicianZone: 'HZ', hasElectrode: true },
        7: { trueX0: -2.46, clinicianZone: 'HZ', hasElectrode: false },
        8: { trueX0: -2.52, clinicianZone: 'HZ', hasElectrode: false },
        9: { trueX0: -2.50, clinicianZone: 'HZ', hasElectrode: false },
        10: { trueX0: -2.42, clinicianZone: 'HZ', hasElectrode: true },
        11: { trueX0: -2.50, clinicianZone: 'HZ', hasElectrode: false },
      };
      return { ...r, ...config[r.id] };
    }),
    weights: createBaseMatrix([
      [4, 5, 0.85],
      [1, 3, 0.82],
    ]),
    params: { ...DEFAULT_EPILEPTOR_PARAMS, Ks: -0.88 },
    obsNoiseStd: 0.18,
    seed: 3177,
  },
];

export interface ObservedRecording {
  times: Float64Array;
  lfp: Float64Array[]; // Observed noisy LFP per region (zeroed/masked if !hasElectrode)
  envelope: Float64Array[]; // Smoothed sliding RMS power per region
  hasElectrode: boolean[];
  onsetTimes: number[];
  sourceLabel: string;
}

export function computeEnvelope(signal: Float64Array, windowRadius = 8): Float64Array {
  const T = signal.length;
  const env = new Float64Array(T);
  // Compute local high-pass energy relative to baseline median/mean
  for (let t = 0; t < T; t++) {
    const start = Math.max(0, t - windowRadius);
    const end = Math.min(T - 1, t + windowRadius);
    let mean = 0;
    const count = end - start + 1;
    for (let k = start; k <= end; k++) mean += signal[k];
    mean /= count;

    let varSum = 0;
    for (let k = start; k <= end; k++) {
      const diff = signal[k] - mean;
      varSum += diff * diff;
    }
    // Combine oscillatory RMS variance with slow DC shift relative to resting baseline (~0.95)
    const rms = Math.sqrt(varSum / count);
    const dcShift = Math.abs(mean - 0.95);
    env[t] = rms + 0.55 * dcShift;
  }
  return env;
}

export function generatePatientObservations(
  preset: PatientPreset,
  duration = 2000,
  dt = 0.05,
  sampleStride = 40
): { groundTruthSim: SimulationResult; observed: ObservedRecording } {
  const trueX0 = preset.regions.map((r) => r.trueX0);
  const groundTruthSim = simulateEpileptorNetwork({
    x0: trueX0,
    weights: preset.weights,
    params: preset.params,
    duration,
    dt,
    sampleStride,
    seed: preset.seed,
  });

  const rng = createRng(preset.seed + 991);
  const N = preset.regions.length;
  const T = groundTruthSim.times.length;

  const noisyLfp: Float64Array[] = [];
  const envelope: Float64Array[] = [];

  for (let i = 0; i < N; i++) {
    const arr = new Float64Array(T);
    const src = groundTruthSim.lfp[i];
    for (let t = 0; t < T; t++) {
      arr[t] = src[t] + preset.obsNoiseStd * rng.nextGaussian();
    }
    noisyLfp.push(arr);
    envelope.push(computeEnvelope(arr, 7));
  }

  return {
    groundTruthSim,
    observed: {
      times: groundTruthSim.times,
      lfp: noisyLfp,
      envelope,
      hasElectrode: preset.regions.map((r) => r.hasElectrode),
      onsetTimes: groundTruthSim.onsetTimes,
      sourceLabel: `${preset.code} SEEG Recording`,
    },
  };
}
