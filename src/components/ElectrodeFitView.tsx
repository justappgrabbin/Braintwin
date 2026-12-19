import React, { useState } from 'react';
import { Download, Upload } from 'lucide-react';
import { InferenceResult, subtractNoiseFloor } from '../engine/bayesianInference';
import { BrainRegion, ObservedRecording } from '../engine/patients';
import { EpileptorParams, SimulationResult } from '../engine/epileptor';

interface ElectrodeFitViewProps {
  regions: BrainRegion[];
  weights: number[][];
  params: EpileptorParams;
  observed: ObservedRecording;
  simResult: SimulationResult;
  inferenceResult: InferenceResult | null;
  onRunInference: () => void;
  onImportObservedEnvelope: (channelEnvelopes: Float64Array[], label: string) => void;
}

export const ElectrodeFitView: React.FC<ElectrodeFitViewProps> = ({
  regions,
  weights,
  params,
  observed,
  simResult,
  inferenceResult,
  onRunInference,
  onImportObservedEnvelope,
}) => {
  const [probeFrac, setProbeFrac] = useState<number | null>(null);
  const [showUnobserved, setShowUnobserved] = useState(false);
  const [importError, setImportError] = useState<string | null>(null);

  const displayRegions = showUnobserved
    ? regions
    : regions.filter((r) => observed.hasElectrode[r.id]);

  const handleExportTwin = () => {
    const payload = {
      exportedAt: new Date().toISOString(),
      source: observed.sourceLabel,
      epileptorParams: params,
      regions: regions.map((r, i) => ({
        id: r.id,
        code: r.code,
        name: r.name,
        hasElectrode: observed.hasElectrode[i],
        clinicianZone: r.clinicianZone,
        posterior: inferenceResult?.nodePosteriors[i] ?? null,
      })),
      connectivityMatrix: weights,
      inferenceMetrics: inferenceResult
        ? {
            overallR2: inferenceResult.overallR2,
            overallRmse: inferenceResult.overallRmse,
            ksPosterior: inferenceResult.ksPosterior,
            agreement: inferenceResult.agreement,
          }
        : null,
      simulatedOnsetsMs: simResult.onsetTimes,
    };

    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `epileptor-twin-snapshot.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleImportFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    setImportError(null);
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const text = await file.text();
      const parsed = JSON.parse(text);
      if (!Array.isArray(parsed.envelopes) || parsed.envelopes.length !== regions.length) {
        setImportError(`Expected JSON with "envelopes": array of ${regions.length} numeric arrays.`);
        return;
      }
      const arrays = parsed.envelopes.map((arr: number[]) => Float64Array.from(arr));
      onImportObservedEnvelope(arrays, file.name);
    } catch {
      setImportError('Invalid JSON file. Provide {"envelopes": [[...], ...]} with 12 region arrays.');
    }
  };

  const obsTimes = observed.times;
  const maxObsTime = obsTimes[obsTimes.length - 1] ?? 1800;
  const probeTime = probeFrac !== null ? probeFrac * maxObsTime : null;

  return (
    <div className="space-y-4">
      {/* Toolbar */}
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-md px-4 py-3 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
            SEEG Electrode Validation &amp; Posterior Predictive Fit
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Dashed line = Observed SEEG envelope ({observed.sourceLabel}) · Solid line + shaded band = Twin posterior predictive mean ± 2σ
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setShowUnobserved((v) => !v)}
            className="px-3 py-1.5 text-xs font-medium rounded border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 text-slate-700 dark:text-slate-200 cursor-pointer whitespace-nowrap"
          >
            {showUnobserved ? 'Observed Electrodes Only' : 'Include Unobserved Regions'}
          </button>

          <label className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 hover:bg-slate-100 dark:hover:bg-slate-700 text-slate-700 dark:text-slate-200 cursor-pointer whitespace-nowrap">
            <Upload className="w-3.5 h-3.5" />
            Import SEEG JSON
            <input type="file" accept=".json" onChange={handleImportFile} className="hidden" />
          </label>

          <button
            type="button"
            onClick={handleExportTwin}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded bg-slate-900 dark:bg-slate-100 text-white dark:text-slate-900 hover:bg-slate-800 dark:hover:bg-white cursor-pointer whitespace-nowrap"
          >
            <Download className="w-3.5 h-3.5" />
            Export Snapshot
          </button>
        </div>
      </div>

      {importError && (
        <div className="bg-rose-50 dark:bg-rose-950/40 border border-rose-200 dark:border-rose-800 text-rose-700 dark:text-rose-300 text-xs px-4 py-2.5 rounded">
          {importError}
        </div>
      )}

      {!inferenceResult && (
        <div className="bg-amber-50 dark:bg-amber-950/30 border border-amber-200 dark:border-amber-800 rounded-md px-4 py-3 flex flex-wrap items-center justify-between gap-3 text-xs text-amber-800 dark:text-amber-300">
          <span>
            Showing observed SEEG envelopes only. Run Bayesian inference to overlay posterior predictive curves and ±2σ uncertainty ribbons.
          </span>
          <button
            type="button"
            onClick={onRunInference}
            className="px-3 py-1.5 rounded bg-amber-600 hover:bg-amber-700 text-white font-semibold cursor-pointer whitespace-nowrap"
          >
            Run Inference Now
          </button>
        </div>
      )}

      {/* Channel Fit Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
        {displayRegions.map((region) => {
          const id = region.id;
          const rawObsEnv = observed.envelope[id];
          const cleanObs = subtractNoiseFloor(rawObsEnv);
          const T_obs = cleanObs.length;

          const predMean = inferenceResult?.predictiveMeanEnv[id];
          const predStd = inferenceResult?.predictiveStdEnv[id];
          const T_pred = predMean?.length ?? 0;

          let maxY = 1.1;
          for (let t = 0; t < T_obs; t++) if (cleanObs[t] > maxY) maxY = cleanObs[t];
          if (predMean && predStd) {
            for (let t = 0; t < T_pred; t++) {
              const up = predMean[t] + 2 * predStd[t];
              if (up > maxY) maxY = up;
            }
          }
          maxY *= 1.1;

          const obsPoints: string[] = [];
          const obsStride = Math.max(1, Math.floor(T_obs / 160));
          for (let t = 0; t < T_obs; t += obsStride) {
            const x = (t / Math.max(1, T_obs - 1)) * 360;
            const y = 96 - (cleanObs[t] / maxY) * 86;
            obsPoints.push(`${x.toFixed(1)},${y.toFixed(1)}`);
          }

          let predLine = '';
          let ribbonArea = '';
          if (predMean && predStd && T_pred > 1) {
            const pStride = Math.max(1, Math.floor(T_pred / 160));
            const upperPts: string[] = [];
            const lowerPts: string[] = [];
            const meanPts: string[] = [];

            for (let t = 0; t < T_pred; t += pStride) {
              const x = (t / (T_pred - 1)) * 360;
              const yMean = 96 - (predMean[t] / maxY) * 86;
              const yHi = 96 - (Math.min(maxY, predMean[t] + 2 * predStd[t]) / maxY) * 86;
              const yLo = 96 - (Math.max(0, predMean[t] - 2 * predStd[t]) / maxY) * 86;
              meanPts.push(`${x.toFixed(1)},${yMean.toFixed(1)}`);
              upperPts.push(`${x.toFixed(1)},${yHi.toFixed(1)}`);
              lowerPts.unshift(`${x.toFixed(1)},${yLo.toFixed(1)}`);
            }
            predLine = meanPts.join(' ');
            ribbonArea = [...upperPts, ...lowerPts].join(' ');
          }

          const probeObsIdx =
            probeFrac !== null ? Math.min(T_obs - 1, Math.round(probeFrac * (T_obs - 1))) : null;
          const probePredIdx =
            probeFrac !== null && T_pred > 0
              ? Math.min(T_pred - 1, Math.round(probeFrac * (T_pred - 1)))
              : null;

          const post = inferenceResult?.nodePosteriors[id];

          return (
            <div
              key={id}
              className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-md p-3.5 space-y-2"
            >
              <div className="flex items-center justify-between text-xs">
                <div className="flex items-center gap-2">
                  <span className="font-mono font-semibold text-slate-900 dark:text-slate-100">
                    {region.code}
                  </span>
                  <span className="text-slate-500 dark:text-slate-400">{region.name}</span>
                </div>
                <span className="font-mono tabular-nums text-slate-600 dark:text-slate-300">
                  {post ? `${post.inferredZone} (${post.mean.toFixed(2)} ± ${post.std.toFixed(2)})` : observed.hasElectrode[id] ? 'Observed' : 'Unobserved'}
                </span>
              </div>

              <svg
                viewBox="0 0 360 104"
                onMouseMove={(e) => {
                  const rect = e.currentTarget.getBoundingClientRect();
                  setProbeFrac(Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width)));
                }}
                onMouseLeave={() => setProbeFrac(null)}
                className="w-full h-28 bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 rounded cursor-crosshair"
                role="img"
                aria-label={`${region.code} observed vs twin predictive fit`}
              >
                <line x1="0" y1="96" x2="360" y2="96" className="stroke-slate-200 dark:stroke-slate-800" strokeWidth="0.7" />
                {ribbonArea && (
                  <polygon points={ribbonArea} fill="rgba(37, 99, 235, 0.16)" />
                )}
                {predLine && (
                  <polyline points={predLine} fill="none" stroke="#2563eb" strokeWidth="1.8" />
                )}
                <polyline
                  points={obsPoints.join(' ')}
                  fill="none"
                  stroke="#64748b"
                  strokeWidth="1.5"
                  strokeDasharray="4 3"
                />
                {probeFrac !== null && (
                  <line
                    x1={probeFrac * 360}
                    y1="0"
                    x2={probeFrac * 360}
                    y2="104"
                    stroke="#0f172a"
                    className="dark:stroke-slate-300"
                    strokeWidth="0.8"
                  />
                )}
              </svg>

              <div className="flex items-center justify-between text-[11px] font-mono tabular-nums text-slate-500 dark:text-slate-400">
                <span>
                  {probeTime !== null && probeObsIdx !== null
                    ? `t=${probeTime.toFixed(0)}ms · Obs=${cleanObs[probeObsIdx].toFixed(2)}`
                    : `0 – ${maxObsTime.toFixed(0)} ms`}
                </span>
                <span>
                  {probePredIdx !== null && predMean && predStd
                    ? `Twin=${predMean[probePredIdx].toFixed(2)} ± ${(2 * predStd[probePredIdx]).toFixed(2)}`
                    : observed.hasElectrode[id]
                      ? 'SEEG Implanted'
                      : 'Hidden Region (Model Extrapolation)'}
                </span>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
