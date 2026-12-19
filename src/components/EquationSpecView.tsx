import React from 'react';
import { EpileptorParams } from '../engine/epileptor';

interface EquationSpecViewProps {
  params: EpileptorParams;
  selectedNodeCode: string;
  selectedNodeX0: number;
}

export const EquationSpecView: React.FC<EquationSpecViewProps> = ({
  params,
  selectedNodeCode,
  selectedNodeX0,
}) => {
  return (
    <div className="max-w-5xl space-y-6">
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-md p-6 space-y-4">
        <div>
          <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
            01. Shared Dynamical Rule — TVB 6-State Epileptor (epileptor.py)
          </h2>
          <p className="text-sm text-slate-600 dark:text-slate-400 mt-1">
            Every node <span className="font-mono">i</span> on the structural connectome runs the identical 6-variable differential equation system (Jirsa et al., 2014; Proix et al., 2014), parameterized by region-specific excitability{' '}
            <span className="font-mono font-semibold text-slate-900 dark:text-slate-100">
              x0[{selectedNodeCode}] = {selectedNodeX0.toFixed(2)}
            </span>
            .
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {/* Population 1 */}
          <div className="border border-slate-200 dark:border-slate-800 rounded p-4 bg-slate-50 dark:bg-slate-950 space-y-2">
            <div className="text-xs font-semibold text-slate-800 dark:text-slate-200">
              Layer 1 · Population 1 (Fast Spike-and-Burst)
            </div>
            <pre className="text-xs font-mono text-slate-800 dark:text-slate-200 whitespace-pre-wrap leading-relaxed">
{`dx1/dt = tt * (y1 - f1(x1, x2, z) - z + Iext + Kvf * c_pop1)
dy1/dt = tt * (c - d * x1^2 - y1)

f1 = a*x1^3 - b*x1^2                 if x1 < 0
f1 = -(slope - x2 + 0.6*(z - 4)^2)*x1  if x1 >= 0`}
            </pre>
            <div className="text-[11px] font-mono text-slate-500 dark:text-slate-400 pt-1">
              Active: a={params.a}, b={params.b}, c={params.c}, d={params.d}, Iext={params.Iext.toFixed(2)}, Kvf={params.Kvf.toFixed(2)}
            </div>
          </div>

          {/* Energy / Permittivity */}
          <div className="border border-slate-200 dark:border-slate-800 rounded p-4 bg-slate-50 dark:bg-slate-950 space-y-2">
            <div className="text-xs font-semibold text-slate-800 dark:text-slate-200">
              Layer 2 · Slow Energy / Permittivity Clock (z)
            </div>
            <pre className="text-xs font-mono text-slate-800 dark:text-slate-200 whitespace-pre-wrap leading-relaxed">
{`dz/dt = tt * r * (4*(x1 - x0_i) - z - barrier(z) + Ks * c_pop1)

barrier(z) = 0.1 * z^7   if z < 0 else 0
c_pop1_i   = sum_j W_ij * (x1_j - x1_i)`}
            </pre>
            <div className="text-[11px] font-mono text-slate-500 dark:text-slate-400 pt-1">
              Active: r={params.r.toFixed(5)}, Ks={params.Ks.toFixed(2)}, x0_critical ≈ -2.05
            </div>
          </div>

          {/* Population 2 */}
          <div className="border border-slate-200 dark:border-slate-800 rounded p-4 bg-slate-50 dark:bg-slate-950 space-y-2">
            <div className="text-xs font-semibold text-slate-800 dark:text-slate-200">
              Layer 3 · Population 2 (Spike-and-Wave Oscillator)
            </div>
            <pre className="text-xs font-mono text-slate-800 dark:text-slate-200 whitespace-pre-wrap leading-relaxed">
{`dx2/dt = tt * (-y2 + x2 - x2^3 + Iext2 + 0.002*g - 0.3*(z - 3.5) + Kf*c_pop2)
dy2/dt = (tt / tau) * (-y2 + f2(x2))

f2 = 0                   if x2 < -0.25
f2 = a2 * (x2 + 0.25)    if x2 >= -0.25`}
            </pre>
            <div className="text-[11px] font-mono text-slate-500 dark:text-slate-400 pt-1">
              Active: Iext2={params.Iext2.toFixed(2)}, tau={params.tau}, a2={params.a2}, Kf={params.Kf.toFixed(2)}
            </div>
          </div>

          {/* Filter g */}
          <div className="border border-slate-200 dark:border-slate-800 rounded p-4 bg-slate-50 dark:bg-slate-950 space-y-2">
            <div className="text-xs font-semibold text-slate-800 dark:text-slate-200">
              Layer 4 · Slow Filter &amp; SEEG Observable (g, LFP)
            </div>
            <pre className="text-xs font-mono text-slate-800 dark:text-slate-200 whitespace-pre-wrap leading-relaxed">
{`dg/dt  = tt * (-0.01 * (g - 0.1 * x1))
LFP_i  = -x1_i(t) + x2_i(t) + eps_obs(t)`}
            </pre>
            <div className="text-[11px] font-mono text-slate-500 dark:text-slate-400 pt-1">
              Integrator: Stochastic Heun (dt = 0.05, noise σ = {params.noiseStd.toFixed(3)})
            </div>
          </div>
        </div>
      </div>

      {/* Bayesian Inference Layer */}
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-md p-6 space-y-3">
        <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
          02. Bayesian Parameter Inference (Graph-Localized Ensemble Kalman Inversion)
        </h2>
        <p className="text-sm text-slate-600 dark:text-slate-400">
          Instead of fitting deterministic point parameters, the twin maintains an ensemble of{' '}
          <span className="font-mono">M</span> particles over{' '}
          <span className="font-mono">θ = [x0_1, …, x0_N, Ks]</span>. At each iteration, particles are evaluated through the full vectorized Epileptor simulator and updated using augmented Bayesian Kalman covariances localized by 1-hop and 2-hop structural connectivity weights <span className="font-mono">W</span>.
        </p>
        <pre className="text-xs font-mono bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 rounded p-4 text-slate-800 dark:text-slate-200 whitespace-pre-wrap leading-relaxed">
{`Prior:       x0_i ~ N(-2.22, 0.38^2),   Ks ~ N(-0.82, 0.22^2)
Features:    y_obs = [early_envelope, mean_envelope, ictal_duty] for observed electrodes O
Localization: C_tg[i, j] *= min(1, 0.72 * W_ij + 0.18 * (W^2)_ij)
Update:      θ^(m)_{k+1} = θ^(m)_k + K_loc * ([y_obs; μ_0] + η^(m) - [G(θ^(m)_k); θ^(m)_k])`}
        </pre>
      </div>
    </div>
  );
};
