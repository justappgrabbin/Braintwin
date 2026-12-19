import React, { useState } from 'react';
import { ChevronDown, ChevronRight, RotateCcw } from 'lucide-react';
import { DEFAULT_EPILEPTOR_PARAMS, EpileptorParams, classifyX0 } from '../engine/epileptor';
import { BrainRegion } from '../engine/patients';
import { InferenceConfig, NodePosterior } from '../engine/bayesianInference';

interface LeftControlPanelProps {
  params: EpileptorParams;
  onChangeParams: (next: EpileptorParams) => void;
  regions: BrainRegion[];
  selectedNodeId: number;
  onSelectNode: (id: number) => void;
  activeX0: number[];
  onChangeNodeX0: (id: number, x0: number) => void;
  onToggleElectrode: (id: number) => void;
  onApplyPosteriorToSim: () => void;
  selectedPosterior: NodePosterior | null;
  hasInference: boolean;
  inferenceConfig: InferenceConfig;
  onChangeInferenceConfig: (next: InferenceConfig) => void;
}

interface ParamSliderProps {
  label: string;
  symbol: string;
  value: number;
  min: number;
  max: number;
  step: number;
  decimals?: number;
  onChange: (val: number) => void;
}

const ParamSlider: React.FC<ParamSliderProps> = ({
  label,
  symbol,
  value,
  min,
  max,
  step,
  decimals = 2,
  onChange,
}) => (
  <div className="space-y-1">
    <div className="flex items-center justify-between text-xs">
      <span className="text-slate-600 dark:text-slate-300 truncate pr-2">
        <span className="font-mono font-medium text-slate-900 dark:text-slate-100 mr-1.5">{symbol}</span>
        {label}
      </span>
      <span className="font-mono tabular-nums text-slate-900 dark:text-slate-100 font-medium shrink-0">
        {value.toFixed(decimals)}
      </span>
    </div>
    <input
      type="range"
      min={min}
      max={max}
      step={step}
      value={value}
      onChange={(e) => onChange(parseFloat(e.target.value))}
      className="precision-slider w-full bg-slate-200 dark:bg-slate-700"
      aria-label={`${symbol} ${label}`}
    />
  </div>
);

export const LeftControlPanel: React.FC<LeftControlPanelProps> = ({
  params,
  onChangeParams,
  regions,
  selectedNodeId,
  onSelectNode,
  activeX0,
  onChangeNodeX0,
  onToggleElectrode,
  onApplyPosteriorToSim,
  selectedPosterior,
  hasInference,
  inferenceConfig,
  onChangeInferenceConfig,
}) => {
  const [openSections, setOpenSections] = useState({
    node: true,
    epileptor: true,
    bayes: false,
  });

  const toggle = (key: keyof typeof openSections) =>
    setOpenSections((prev) => ({ ...prev, [key]: !prev[key] }));

  const region = regions[selectedNodeId];
  const nodeX0 = activeX0[selectedNodeId] ?? -2.2;
  const nodeZone = classifyX0(nodeX0);

  return (
    <aside className="w-full lg:w-[320px] shrink-0 border-b lg:border-b-0 lg:border-r border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 overflow-y-auto">
      {/* Section 1: Selected Region Inspector */}
      <div className="border-b border-slate-200 dark:border-slate-800">
        <button
          type="button"
          onClick={() => toggle('node')}
          className="w-full px-4 py-3 flex items-center justify-between text-left hover:bg-slate-50 dark:hover:bg-slate-800/50 transition-colors cursor-pointer"
        >
          <span className="text-xs font-semibold tracking-wide text-slate-800 dark:text-slate-200">
            Region Parameter Inspector
          </span>
          {openSections.node ? (
            <ChevronDown className="w-4 h-4 text-slate-400" />
          ) : (
            <ChevronRight className="w-4 h-4 text-slate-400" />
          )}
        </button>

        {openSections.node && region && (
          <div className="px-4 pb-4 space-y-3.5">
            <div>
              <label
                htmlFor="region-select"
                className="block text-[11px] font-medium text-slate-500 dark:text-slate-400 mb-1"
              >
                Selected Brain Region
              </label>
              <select
                id="region-select"
                value={selectedNodeId}
                onChange={(e) => onSelectNode(Number(e.target.value))}
                className="w-full text-xs font-medium bg-slate-50 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 rounded px-2.5 py-2 text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-blue-500"
              >
                {regions.map((r) => (
                  <option key={r.id} value={r.id}>
                    {r.code} — {r.name}
                  </option>
                ))}
              </select>
            </div>

            <div className="flex items-center justify-between text-xs text-slate-600 dark:text-slate-400">
              <span>
                {region.lobe} · Clinician: <strong className="text-slate-900 dark:text-slate-100">{region.clinicianZone}</strong>
              </span>
              <span
                className={`font-mono font-semibold ${
                  nodeZone === 'EZ'
                    ? 'text-rose-600 dark:text-rose-400'
                    : nodeZone === 'PZ'
                      ? 'text-amber-600 dark:text-amber-400'
                      : 'text-emerald-600 dark:text-emerald-400'
                }`}
              >
                Active: {nodeZone}
              </span>
            </div>

            <ParamSlider
              label="Excitability"
              symbol="x0"
              value={nodeX0}
              min={-2.8}
              max={-1.35}
              step={0.02}
              decimals={2}
              onChange={(val) => onChangeNodeX0(selectedNodeId, val)}
            />

            <div className="flex items-center justify-between pt-1">
              <span className="text-xs text-slate-600 dark:text-slate-300">SEEG Depth Electrode</span>
              <button
                type="button"
                onClick={() => onToggleElectrode(selectedNodeId)}
                className={`px-2.5 py-1 text-xs font-medium rounded border transition-colors cursor-pointer whitespace-nowrap ${
                  region.hasElectrode
                    ? 'bg-blue-50 dark:bg-cyan-950/50 border-blue-200 dark:border-cyan-700 text-blue-700 dark:text-cyan-300'
                    : 'bg-slate-100 dark:bg-slate-800 border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-400'
                }`}
              >
                {region.hasElectrode ? 'Implanted (Observed)' : 'Unobserved'}
              </button>
            </div>

            {selectedPosterior && (
              <div className="pt-2 border-t border-slate-100 dark:border-slate-800 space-y-1.5">
                <div className="flex items-center justify-between text-xs">
                  <span className="text-slate-500 dark:text-slate-400">Posterior q(x0 | Y)</span>
                  <span className="font-mono tabular-nums font-semibold text-slate-900 dark:text-slate-100">
                    {selectedPosterior.mean.toFixed(2)} ± {selectedPosterior.std.toFixed(2)}
                  </span>
                </div>
                <div className="flex items-center justify-between text-[11px] text-slate-500 dark:text-slate-400 font-mono tabular-nums">
                  <span>95% CI [{selectedPosterior.ci95Low.toFixed(2)}, {selectedPosterior.ci95High.toFixed(2)}]</span>
                  <span>P(EZ) {(selectedPosterior.probEZ * 100).toFixed(0)}%</span>
                </div>
              </div>
            )}

            {hasInference && (
              <button
                type="button"
                onClick={onApplyPosteriorToSim}
                className="w-full py-1.5 px-3 text-xs font-medium rounded border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 hover:bg-slate-100 dark:hover:bg-slate-700 text-slate-700 dark:text-slate-200 transition-colors cursor-pointer"
              >
                Load Posterior Mean into Simulator
              </button>
            )}
          </div>
        )}
      </div>

      {/* Section 2: Shared TVB Epileptor Constants */}
      <div className="border-b border-slate-200 dark:border-slate-800">
        <button
          type="button"
          onClick={() => toggle('epileptor')}
          className="w-full px-4 py-3 flex items-center justify-between text-left hover:bg-slate-50 dark:hover:bg-slate-800/50 transition-colors cursor-pointer"
        >
          <span className="text-xs font-semibold tracking-wide text-slate-800 dark:text-slate-200">
            Shared Epileptor Dynamics
          </span>
          {openSections.epileptor ? (
            <ChevronDown className="w-4 h-4 text-slate-400" />
          ) : (
            <ChevronRight className="w-4 h-4 text-slate-400" />
          )}
        </button>

        {openSections.epileptor && (
          <div className="px-4 pb-4 space-y-3">
            <ParamSlider
              label="Permittivity Coupling"
              symbol="Ks"
              value={params.Ks}
              min={-1.5}
              max={0.0}
              step={0.02}
              onChange={(Ks) => onChangeParams({ ...params, Ks })}
            />
            <ParamSlider
              label="Fast Pop 1 Coupling"
              symbol="Kvf"
              value={params.Kvf}
              min={0.0}
              max={0.5}
              step={0.01}
              onChange={(Kvf) => onChangeParams({ ...params, Kvf })}
            />
            <ParamSlider
              label="Pop 2 Coupling"
              symbol="Kf"
              value={params.Kf}
              min={0.0}
              max={0.4}
              step={0.01}
              onChange={(Kf) => onChangeParams({ ...params, Kf })}
            />
            <ParamSlider
              label="Slow Rate (z)"
              symbol="r"
              value={params.r}
              min={0.0003}
              max={0.0018}
              step={0.00005}
              decimals={5}
              onChange={(r) => onChangeParams({ ...params, r })}
            />
            <ParamSlider
              label="External Drive 1"
              symbol="Iext"
              value={params.Iext}
              min={2.6}
              max={3.6}
              step={0.02}
              onChange={(Iext) => onChangeParams({ ...params, Iext })}
            />
            <ParamSlider
              label="External Drive 2"
              symbol="Iext2"
              value={params.Iext2}
              min={0.1}
              max={0.9}
              step={0.01}
              onChange={(Iext2) => onChangeParams({ ...params, Iext2 })}
            />
            <ParamSlider
              label="Stochastic Noise"
              symbol="σ"
              value={params.noiseStd}
              min={0.0}
              max={0.08}
              step={0.002}
              decimals={3}
              onChange={(noiseStd) => onChangeParams({ ...params, noiseStd })}
            />

            <button
              type="button"
              onClick={() => onChangeParams({ ...DEFAULT_EPILEPTOR_PARAMS })}
              className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-500 hover:text-slate-800 dark:text-slate-400 dark:hover:text-slate-200 cursor-pointer pt-1"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Reset TVB Constants
            </button>
          </div>
        )}
      </div>

      {/* Section 3: Bayesian Inference Hyperparameters */}
      <div>
        <button
          type="button"
          onClick={() => toggle('bayes')}
          className="w-full px-4 py-3 flex items-center justify-between text-left hover:bg-slate-50 dark:hover:bg-slate-800/50 transition-colors cursor-pointer"
        >
          <span className="text-xs font-semibold tracking-wide text-slate-800 dark:text-slate-200">
            Bayesian Ensemble Settings
          </span>
          {openSections.bayes ? (
            <ChevronDown className="w-4 h-4 text-slate-400" />
          ) : (
            <ChevronRight className="w-4 h-4 text-slate-400" />
          )}
        </button>

        {openSections.bayes && (
          <div className="px-4 pb-4 space-y-3">
            <ParamSlider
              label="Ensemble Particles"
              symbol="M"
              value={inferenceConfig.ensembleSize}
              min={16}
              max={36}
              step={2}
              decimals={0}
              onChange={(ensembleSize) =>
                onChangeInferenceConfig({ ...inferenceConfig, ensembleSize })
              }
            />
            <ParamSlider
              label="EKI Iterations"
              symbol="K"
              value={inferenceConfig.maxIterations}
              min={3}
              max={7}
              step={1}
              decimals={0}
              onChange={(maxIterations) =>
                onChangeInferenceConfig({ ...inferenceConfig, maxIterations })
              }
            />
            <ParamSlider
              label="Likelihood Noise"
              symbol="σ_obs"
              value={inferenceConfig.obsNoiseSigma}
              min={0.08}
              max={0.30}
              step={0.01}
              onChange={(obsNoiseSigma) =>
                onChangeInferenceConfig({ ...inferenceConfig, obsNoiseSigma })
              }
            />
          </div>
        )}
      </div>
    </aside>
  );
};
