import React from 'react';
import { InferenceResult } from '../engine/bayesianInference';
import { BrainRegion } from '../engine/patients';

interface InferenceViewProps {
  regions: BrainRegion[];
  inferenceResult: InferenceResult | null;
  isInferring: boolean;
  onRunInference: () => void;
  onSelectNode: (id: number) => void;
  onApplyPosteriorToSim: () => void;
}

export const InferenceView: React.FC<InferenceViewProps> = ({
  regions,
  inferenceResult,
  isInferring,
  onRunInference,
  onSelectNode,
  onApplyPosteriorToSim,
}) => {
  if (!inferenceResult) {
    return (
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-md p-10 text-center space-y-4">
        <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
          Bayesian Posterior Inference Not Yet Run
        </h2>
        <p className="text-sm text-slate-600 dark:text-slate-400 max-w-xl mx-auto">
          Run Graph-Localized Ensemble Kalman Inversion to infer per-region excitability distributions{' '}
          <span className="font-mono">q(x0 | Y)</span> and global permittivity coupling{' '}
          <span className="font-mono">q(Ks | Y)</span> from the implanted SEEG electrodes.
        </p>
        <button
          type="button"
          onClick={onRunInference}
          disabled={isInferring}
          className="px-4 py-2 text-xs font-semibold rounded bg-blue-600 hover:bg-blue-700 text-white cursor-pointer"
        >
          {isInferring ? 'Running Inference...' : 'Run Bayesian Inference'}
        </button>
      </div>
    );
  }

  const { nodePosteriors, ksPosterior, iterations, agreement, overallR2, elapsedMs } = inferenceResult;
  const meanStd =
    nodePosteriors.reduce((acc, n) => acc + n.std, 0) / Math.max(1, nodePosteriors.length);

  // Map x0 in [-2.95, -1.30] -> [0, 100]%
  const x0Min = -2.95;
  const x0Max = -1.30;
  const toPct = (v: number) => Math.max(0, Math.min(100, ((v - x0Min) / (x0Max - x0Min)) * 100));

  // Build Ks histogram bins in [-1.5, -0.15]
  const ksBins = 12;
  const ksMin = -1.5;
  const ksMax = -0.15;
  const ksCounts = new Array<number>(ksBins).fill(0);
  for (const s of ksPosterior.samples) {
    const idx = Math.max(0, Math.min(ksBins - 1, Math.floor(((s - ksMin) / (ksMax - ksMin)) * ksBins)));
    ksCounts[idx]++;
  }
  const maxKsCount = Math.max(1, ...ksCounts);

  return (
    <div className="space-y-4">
      {/* Top 4-Metric KPI Strip */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3">
        <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-md p-4">
          <div className="text-xs text-slate-500 dark:text-slate-400">Posterior Predictive Fit (R²)</div>
          <div className="text-2xl font-mono font-semibold tabular-nums text-slate-900 dark:text-slate-100 mt-1">
            {overallR2.toFixed(3)}
          </div>
          <div className="text-xs font-mono text-slate-500 dark:text-slate-400 mt-1">
            Converged in {iterations.length} iters · {elapsedMs} ms
          </div>
        </div>

        <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-md p-4">
          <div className="text-xs text-slate-500 dark:text-slate-400">Mean Posterior Uncertainty (σ)</div>
          <div className="text-2xl font-mono font-semibold tabular-nums text-slate-900 dark:text-slate-100 mt-1">
            ±{meanStd.toFixed(3)}
          </div>
          <div className="text-xs font-mono text-slate-500 dark:text-slate-400 mt-1">
            Observed vs unobserved spread preserved
          </div>
        </div>

        <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-md p-4">
          <div className="text-xs text-slate-500 dark:text-slate-400">Clinician EZ Agreement (Jaccard)</div>
          <div className="text-2xl font-mono font-semibold tabular-nums text-slate-900 dark:text-slate-100 mt-1">
            {(agreement.ezJaccard * 100).toFixed(0)} <span className="text-xs font-normal text-slate-400">%</span>
          </div>
          <div className="text-xs font-mono text-slate-500 dark:text-slate-400 mt-1">
            Zone accuracy: {(agreement.zoneAccuracy * 100).toFixed(0)}% ({regions.length} regions)
          </div>
        </div>

        <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-md p-4">
          <div className="text-xs text-slate-500 dark:text-slate-400">Global Permittivity Coupling (Ks)</div>
          <div className="text-2xl font-mono font-semibold tabular-nums text-slate-900 dark:text-slate-100 mt-1">
            {ksPosterior.mean.toFixed(2)} <span className="text-xs font-normal text-slate-400">±{ksPosterior.std.toFixed(2)}</span>
          </div>
          <div className="text-xs font-mono text-slate-500 dark:text-slate-400 mt-1">
            95% CI [{ksPosterior.ci95Low.toFixed(2)}, {ksPosterior.ci95High.toFixed(2)}]
          </div>
        </div>
      </div>

      {/* Main Split: Per-Node Posterior Distributions + Convergence / Ks */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 items-stretch">
        {/* Left 8 cols: Posterior Credible Interval Forest Plot */}
        <div className="xl:col-span-8 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-md flex flex-col">
          <div className="px-4 py-3 border-b border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                Per-Region Posterior Excitability Distributions q(x0 | Y)
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
                Thick bar = ±1σ posterior · Thin bar = 95% credible interval · Dashed lines mark PZ (-2.14) and EZ (-1.88) thresholds
              </p>
            </div>
            <button
              type="button"
              onClick={onApplyPosteriorToSim}
              className="px-3 py-1.5 text-xs font-medium rounded border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 hover:bg-slate-100 dark:hover:bg-slate-700 text-slate-800 dark:text-slate-200 cursor-pointer whitespace-nowrap"
            >
              Load Posterior into Simulator
            </button>
          </div>

          <div className="p-4 space-y-2.5 flex-1">
            {/* Axis Header */}
            <div className="flex items-center gap-3 text-[11px] font-mono text-slate-500 dark:text-slate-400 pb-1">
              <div className="w-28 shrink-0">Region</div>
              <div className="flex-1 relative h-4">
                <span className="absolute left-0">-2.95 (HZ)</span>
                <span style={{ left: `${toPct(-2.14)}%` }} className="absolute -translate-x-1/2 text-amber-600 dark:text-amber-400">
                  -2.14
                </span>
                <span style={{ left: `${toPct(-1.88)}%` }} className="absolute -translate-x-1/2 text-rose-600 dark:text-rose-400">
                  -1.88 (EZ)
                </span>
                <span className="absolute right-0">-1.30</span>
              </div>
              <div className="w-32 shrink-0 text-right">Posterior (μ ± σ)</div>
            </div>

            {nodePosteriors.map((post) => {
              const region = regions[post.regionId];
              const meanPct = toPct(post.mean);
              const low95 = toPct(post.ci95Low);
              const high95 = toPct(post.ci95High);
              const low1s = toPct(post.mean - post.std);
              const high1s = toPct(post.mean + post.std);
              const truePct = toPct(region.trueX0);

              const barColor =
                post.inferredZone === 'EZ'
                  ? 'bg-rose-600 dark:bg-rose-500'
                  : post.inferredZone === 'PZ'
                    ? 'bg-amber-500 dark:bg-amber-400'
                    : 'bg-blue-600 dark:bg-cyan-400';

              return (
                <div
                  key={post.regionId}
                  onClick={() => onSelectNode(post.regionId)}
                  className="flex items-center gap-3 py-1 px-1 rounded hover:bg-slate-50 dark:hover:bg-slate-800/40 cursor-pointer"
                >
                  <div className="w-28 shrink-0 flex items-center justify-between text-xs">
                    <span className="font-mono font-semibold text-slate-900 dark:text-slate-100">
                      {post.code}
                    </span>
                    <span className="text-[10px] font-mono text-slate-500 dark:text-slate-400">
                      {post.hasElectrode ? 'SEEG' : 'Unobs'}
                    </span>
                  </div>

                  <div className="flex-1 relative h-6 bg-slate-100 dark:bg-slate-800/70 rounded-xs">
                    {/* Threshold vertical markers */}
                    <div
                      style={{ left: `${toPct(-2.14)}%` }}
                      className="absolute top-0 bottom-0 w-px border-l border-dashed border-amber-400 dark:border-amber-600"
                    />
                    <div
                      style={{ left: `${toPct(-1.88)}%` }}
                      className="absolute top-0 bottom-0 w-px border-l border-dashed border-rose-500 dark:border-rose-600"
                    />

                    {/* 95% Credible Interval whisker */}
                    <div
                      style={{ left: `${low95}%`, width: `${Math.max(0.5, high95 - low95)}%` }}
                      className="absolute top-1/2 -translate-y-1/2 h-0.5 bg-slate-400 dark:bg-slate-500"
                    />

                    {/* +-1 sigma dense interval */}
                    <div
                      style={{ left: `${low1s}%`, width: `${Math.max(1, high1s - low1s)}%` }}
                      className={`absolute top-1/2 -translate-y-1/2 h-2.5 rounded-xs opacity-80 ${barColor}`}
                    />

                    {/* Posterior Mean dot */}
                    <div
                      style={{ left: `${meanPct}%` }}
                      className="absolute top-1/2 -translate-x-1/2 -translate-y-1/2 w-2.5 h-2.5 rounded-full bg-slate-950 dark:bg-white border border-white dark:border-slate-950"
                    />

                    {/* Reference Ground-Truth diamond */}
                    <div
                      style={{ left: `${truePct}%` }}
                      title={`Reference x0 = ${region.trueX0.toFixed(2)}`}
                      className="absolute top-1/2 -translate-x-1/2 -translate-y-1/2 w-2 h-2 rotate-45 border border-slate-700 dark:border-slate-200 bg-transparent"
                    />
                  </div>

                  <div className="w-32 shrink-0 text-right font-mono tabular-nums text-xs text-slate-800 dark:text-slate-200">
                    {post.mean.toFixed(2)} ± {post.std.toFixed(2)}{' '}
                    <span
                      className={
                        post.inferredZone === 'EZ'
                          ? 'text-rose-600 dark:text-rose-400 font-semibold'
                          : post.inferredZone === 'PZ'
                            ? 'text-amber-600 dark:text-amber-400 font-semibold'
                            : 'text-slate-500 dark:text-slate-400'
                      }
                    >
                      {post.inferredZone}
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Right 4 cols: EKI Convergence & Global Ks Posterior */}
        <div className="xl:col-span-4 flex flex-col gap-4">
          <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-md p-4 space-y-3">
            <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Ensemble Kalman Convergence
            </h3>
            <svg viewBox="0 0 240 120" className="w-full h-32 bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 rounded">
              {(() => {
                const maxRmse = Math.max(0.25, ...iterations.map((it) => it.rmseEnvelope));
                const ptsRmse = iterations
                  .map((it, idx) => {
                    const x = 18 + (idx / Math.max(1, iterations.length - 1)) * 204;
                    const y = 102 - (it.rmseEnvelope / maxRmse) * 84;
                    return `${x},${y}`;
                  })
                  .join(' ');
                const ptsR2 = iterations
                  .map((it, idx) => {
                    const x = 18 + (idx / Math.max(1, iterations.length - 1)) * 204;
                    const y = 102 - Math.max(0, Math.min(1, it.r2Fit)) * 84;
                    return `${x},${y}`;
                  })
                  .join(' ');
                return (
                  <>
                    <line x1="18" y1="102" x2="222" y2="102" className="stroke-slate-300 dark:stroke-slate-700" strokeWidth="0.7" />
                    <polyline points={ptsRmse} fill="none" stroke="#f59e0b" strokeWidth="2" />
                    <polyline points={ptsR2} fill="none" stroke="#2563eb" strokeWidth="2" />
                  </>
                );
              })()}
            </svg>
            <div className="flex items-center justify-between text-xs text-slate-500 dark:text-slate-400">
              <span className="inline-flex items-center gap-1.5">
                <span className="w-3 h-0.5 bg-blue-600 inline-block" /> Fit R²
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="w-3 h-0.5 bg-amber-500 inline-block" /> Feature RMSE
              </span>
            </div>
          </div>

          <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-md p-4 space-y-3 flex-1">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                Coupling Posterior q(Ks | Y)
              </h3>
              <span className="font-mono tabular-nums text-xs text-slate-600 dark:text-slate-300">
                {ksPosterior.mean.toFixed(2)} ± {ksPosterior.std.toFixed(2)}
              </span>
            </div>
            <div className="h-28 flex items-end gap-1 pt-2 px-2 bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 rounded">
              {ksCounts.map((count, idx) => (
                <div
                  key={idx}
                  style={{ height: `${Math.max(4, (count / maxKsCount) * 100)}%` }}
                  className="flex-1 bg-blue-600/80 dark:bg-cyan-400/80 rounded-t-xs"
                  title={`Bin ${idx + 1}: ${count} particles`}
                />
              ))}
            </div>
            <div className="flex justify-between text-[11px] font-mono text-slate-500 dark:text-slate-400">
              <span>-1.50</span>
              <span>-0.82</span>
              <span>-0.15</span>
            </div>
          </div>
        </div>
      </div>

      {/* Comparison Table */}
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-md overflow-hidden">
        <div className="px-4 py-3 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between">
          <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
            VEP Hypothesis vs Clinician Evaluation Matrix
          </h3>
          <span className="text-xs text-slate-500 dark:text-slate-400">
            Clinician EZ: {agreement.clinicianEZ.join(', ') || 'None'} · VEP EZ: {agreement.flaggedEZ.join(', ') || 'None'}
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="bg-slate-50 dark:bg-slate-800/60 text-slate-600 dark:text-slate-300 border-b border-slate-200 dark:border-slate-800">
              <tr>
                <th className="py-2.5 px-4 font-semibold">Region</th>
                <th className="py-2.5 px-3 font-semibold">Coverage</th>
                <th className="py-2.5 px-3 font-semibold text-right">Posterior μ ± σ</th>
                <th className="py-2.5 px-3 font-semibold text-right">95% Credible Int.</th>
                <th className="py-2.5 px-3 font-semibold text-right">P(EZ)</th>
                <th className="py-2.5 px-3 font-semibold">VEP Zone</th>
                <th className="py-2.5 px-3 font-semibold">Clinician</th>
                <th className="py-2.5 px-4 font-semibold">Uncertainty Regime</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {nodePosteriors.map((p) => {
                const clin = regions[p.regionId].clinicianZone;
                return (
                  <tr
                    key={p.regionId}
                    onClick={() => onSelectNode(p.regionId)}
                    className="hover:bg-slate-50 dark:hover:bg-slate-800/40 cursor-pointer"
                  >
                    <td className="py-2 px-4 font-medium text-slate-900 dark:text-slate-100">
                      <span className="font-mono font-semibold mr-2">{p.code}</span>
                      <span className="text-slate-500 dark:text-slate-400">{p.name}</span>
                    </td>
                    <td className="py-2 px-3 font-mono text-slate-600 dark:text-slate-300">
                      {p.hasElectrode ? 'Observed' : 'Unobserved'}
                    </td>
                    <td className="py-2 px-3 text-right font-mono tabular-nums text-slate-900 dark:text-slate-100">
                      {p.mean.toFixed(2)} ± {p.std.toFixed(2)}
                    </td>
                    <td className="py-2 px-3 text-right font-mono tabular-nums text-slate-600 dark:text-slate-400">
                      [{p.ci95Low.toFixed(2)}, {p.ci95High.toFixed(2)}]
                    </td>
                    <td className="py-2 px-3 text-right font-mono tabular-nums text-slate-900 dark:text-slate-100">
                      {(p.probEZ * 100).toFixed(0)}%
                    </td>
                    <td
                      className={`py-2 px-3 font-mono font-semibold ${
                        p.inferredZone === 'EZ'
                          ? 'text-rose-600 dark:text-rose-400'
                          : p.inferredZone === 'PZ'
                            ? 'text-amber-600 dark:text-amber-400'
                            : 'text-emerald-600 dark:text-emerald-400'
                      }`}
                    >
                      {p.inferredZone}
                    </td>
                    <td className="py-2 px-3 font-mono text-slate-700 dark:text-slate-300">{clin}</td>
                    <td
                      className={`py-2 px-4 font-medium ${
                        p.uncertaintyLevel === 'High (Thin Data)'
                          ? 'text-amber-600 dark:text-amber-400'
                          : 'text-slate-600 dark:text-slate-400'
                      }`}
                    >
                      {p.uncertaintyLevel}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
