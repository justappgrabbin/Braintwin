import React, { useEffect, useMemo, useState } from 'react';
import { Moon, Pause, Play, RotateCcw, Sun } from 'lucide-react';
import {
  EpileptorParams,
  SimulationResult,
  simulateEpileptorNetwork,
} from './engine/epileptor';
import {
  BrainRegion,
  ObservedRecording,
  PATIENT_PRESETS,
  PatientPreset,
  generatePatientObservations,
} from './engine/patients';
import {
  InferenceConfig,
  InferenceResult,
  runBayesianInference,
} from './engine/bayesianInference';
import { TopBar, WorkspaceTab } from './components/TopBar';
import { LeftControlPanel } from './components/LeftControlPanel';
import { ConnectomeCanvas } from './components/ConnectomeCanvas';
import { PhasePortraitPanel } from './components/PhasePortraitPanel';
import { MultiChannelTray } from './components/MultiChannelTray';
import { InferenceView } from './components/InferenceView';
import { ElectrodeFitView } from './components/ElectrodeFitView';
import { EquationSpecView } from './components/EquationSpecView';

const SIM_DURATION = 1600;
const SIM_DT = 0.05;
const SIM_STRIDE = 32;

export default function App() {
  const [darkMode, setDarkMode] = useState<boolean>(() => {
    try {
      return localStorage.getItem('epileptor-twin-theme') === 'dark';
    } catch {
      return false;
    }
  });

  useEffect(() => {
    document.documentElement.classList.toggle('dark', darkMode);
    try {
      localStorage.setItem('epileptor-twin-theme', darkMode ? 'dark' : 'light');
    } catch {
      // Ignore storage quota errors
    }
  }, [darkMode]);

  const [activeTab, setActiveTab] = useState<WorkspaceTab>('network');
  const [presetId, setPresetId] = useState<string>(PATIENT_PRESETS[0].id);

  const activePreset: PatientPreset = useMemo(
    () => PATIENT_PRESETS.find((p) => p.id === presetId) ?? PATIENT_PRESETS[0],
    [presetId]
  );

  // Editable twin state initialized from selected preset
  const [regions, setRegions] = useState<BrainRegion[]>(() =>
    activePreset.regions.map((r) => ({ ...r }))
  );
  const [weights, setWeights] = useState<number[][]>(() =>
    activePreset.weights.map((row) => [...row])
  );
  const [params, setParams] = useState<EpileptorParams>(() => ({ ...activePreset.params }));
  const [activeX0, setActiveX0] = useState<number[]>(() =>
    activePreset.regions.map((r) => r.trueX0)
  );
  const [selectedNodeId, setSelectedNodeId] = useState<number>(0);

  const [observed, setObserved] = useState<ObservedRecording>(() =>
    generatePatientObservations(activePreset, SIM_DURATION, SIM_DT, SIM_STRIDE).observed
  );

  const [inferenceConfig, setInferenceConfig] = useState<InferenceConfig>({
    ensembleSize: 24,
    maxIterations: 5,
    obsNoiseSigma: 0.14,
    duration: SIM_DURATION,
    dt: 0.06,
    seed: 77,
  });

  const [inferenceResult, setInferenceResult] = useState<InferenceResult | null>(null);
  const [isInferring, setIsInferring] = useState(false);
  const [progressText, setProgressText] = useState<string | null>(null);

  // Playback state
  const [isPlaying, setIsPlaying] = useState(true);
  const [playbackSpeed, setPlaybackSpeed] = useState<number>(2);
  const [sampleIdx, setSampleIdx] = useState<number>(0);

  // Switch patient preset cleanly
  const handleSelectPreset = (nextId: string) => {
    const next = PATIENT_PRESETS.find((p) => p.id === nextId) ?? PATIENT_PRESETS[0];
    setPresetId(nextId);
    setRegions(next.regions.map((r) => ({ ...r })));
    setWeights(next.weights.map((row) => [...row]));
    setParams({ ...next.params });
    setActiveX0(next.regions.map((r) => r.trueX0));
    const gen = generatePatientObservations(next, SIM_DURATION, SIM_DT, SIM_STRIDE);
    setObserved(gen.observed);
    setInferenceResult(null);
    setSampleIdx(0);
    setIsPlaying(true);
    const firstEZ = next.regions.find((r) => r.clinicianZone === 'EZ');
    setSelectedNodeId(firstEZ ? firstEZ.id : 0);
  };

  // Run forward Epileptor network simulation whenever active parameters or graph change
  const simResult: SimulationResult = useMemo(() => {
    return simulateEpileptorNetwork({
      x0: activeX0,
      weights,
      params,
      duration: SIM_DURATION,
      dt: SIM_DT,
      sampleStride: SIM_STRIDE,
      seed: activePreset.seed,
    });
  }, [activeX0, weights, params, activePreset.seed]);

  const totalSamples = simResult.times.length;

  // Animation playback loop
  useEffect(() => {
    if (!isPlaying || activeTab !== 'network') return;
    let rafId = 0;
    let lastTs = performance.now();

    const tick = (now: number) => {
      const elapsed = now - lastTs;
      if (elapsed >= 28) {
        lastTs = now;
        setSampleIdx((prev) => (prev + playbackSpeed >= totalSamples ? 0 : prev + playbackSpeed));
      }
      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [isPlaying, playbackSpeed, totalSamples, activeTab]);

  const handleChangeNodeX0 = (id: number, x0Val: number) => {
    setActiveX0((prev) => prev.map((v, idx) => (idx === id ? x0Val : v)));
  };

  const handleToggleElectrode = (id: number) => {
    setRegions((prev) =>
      prev.map((r) => (r.id === id ? { ...r, hasElectrode: !r.hasElectrode } : r))
    );
    setObserved((prev) => ({
      ...prev,
      hasElectrode: prev.hasElectrode.map((v, idx) => (idx === id ? !v : v)),
    }));
  };

  const handleUpdateWeight = (i: number, j: number, nextWeight: number) => {
    setWeights((prev) =>
      prev.map((row, rIdx) =>
        row.map((val, cIdx) => {
          if ((rIdx === i && cIdx === j) || (rIdx === j && cIdx === i)) {
            return nextWeight;
          }
          return val;
        })
      )
    );
  };

  const handleRunInference = async () => {
    if (isInferring) return;
    setIsInferring(true);
    setProgressText(`Iter 1/${inferenceConfig.maxIterations}`);
    try {
      const result = await runBayesianInference(
        regions,
        weights,
        params,
        observed,
        inferenceConfig,
        (iter, total, metric) => {
          setProgressText(`Iter ${iter}/${total} · R² ${metric.r2Fit.toFixed(2)}`);
        }
      );
      setInferenceResult(result);
      if (activeTab === 'network') {
        setActiveTab('inference');
      }
    } finally {
      setIsInferring(false);
      setProgressText(null);
    }
  };

  const handleApplyPosteriorToSim = () => {
    if (!inferenceResult) return;
    setActiveX0(inferenceResult.nodePosteriors.map((n) => n.mean));
    setParams((prev) => ({ ...prev, Ks: inferenceResult.ksPosterior.mean }));
    setSampleIdx(0);
    setIsPlaying(true);
    setActiveTab('network');
  };

  const handleImportObservedEnvelope = (envelopes: Float64Array[], label: string) => {
    setObserved((prev) => ({
      ...prev,
      envelope: envelopes,
      sourceLabel: label,
    }));
    setInferenceResult(null);
  };

  const currentTime = simResult.times[sampleIdx] ?? 0;

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100">
      {/* Strict 3-Zone Top Bar */}
      <TopBar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        onRunInference={handleRunInference}
        isInferring={isInferring}
        progressText={progressText}
      />

      {/* Workspace Control Ribbon (below header) */}
      <div className="border-b border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 px-6 py-2 flex flex-wrap items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-3">
          <label htmlFor="patient-preset" className="text-xs font-medium text-slate-500 dark:text-slate-400">
            Patient Twin:
          </label>
          <select
            id="patient-preset"
            value={presetId}
            onChange={(e) => handleSelectPreset(e.target.value)}
            className="text-xs font-medium bg-slate-50 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 rounded px-2.5 py-1.5 text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-blue-500"
          >
            {PATIENT_PRESETS.map((p) => (
              <option key={p.id} value={p.id}>
                {p.code} — {p.title}
              </option>
            ))}
          </select>
          <span className="hidden xl:inline text-xs text-slate-500 dark:text-slate-400">
            {activePreset.subtitle}
          </span>
        </div>

        <div className="flex items-center gap-2">
          {/* Playback controls */}
          <button
            type="button"
            onClick={() => setIsPlaying((v) => !v)}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 hover:bg-slate-100 dark:hover:bg-slate-700 text-slate-800 dark:text-slate-100 cursor-pointer whitespace-nowrap"
          >
            {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
            {isPlaying ? 'Pause' : 'Play'}
          </button>

          <button
            type="button"
            onClick={() => setSampleIdx(0)}
            aria-label="Reset playback time"
            className="p-1.5 rounded border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 hover:bg-slate-100 dark:hover:bg-slate-700 text-slate-700 dark:text-slate-200 cursor-pointer"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>

          <div className="flex items-center gap-0.5 p-0.5 bg-slate-100 dark:bg-slate-800 rounded">
            {[1, 2, 4].map((spd) => (
              <button
                key={spd}
                type="button"
                onClick={() => setPlaybackSpeed(spd)}
                className={`px-2 py-1 text-[11px] font-mono rounded transition-colors cursor-pointer ${
                  playbackSpeed === spd
                    ? 'bg-white dark:bg-slate-900 text-slate-900 dark:text-slate-100 font-semibold'
                    : 'text-slate-500 dark:text-slate-400'
                }`}
              >
                {spd}x
              </button>
            ))}
          </div>

          <span className="text-xs font-mono tabular-nums text-slate-600 dark:text-slate-300 px-2 whitespace-nowrap">
            {currentTime.toFixed(0)} / {SIM_DURATION} ms
          </span>

          <button
            type="button"
            onClick={() => setDarkMode((d) => !d)}
            aria-label={darkMode ? 'Switch to light mode' : 'Switch to dark mode'}
            className="p-1.5 rounded border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 hover:bg-slate-100 dark:hover:bg-slate-700 text-slate-700 dark:text-slate-200 cursor-pointer"
          >
            {darkMode ? <Sun className="w-3.5 h-3.5" /> : <Moon className="w-3.5 h-3.5" />}
          </button>
        </div>
      </div>

      {/* Asymmetric Split Console */}
      <div className="flex-1 flex flex-col lg:flex-row min-h-0">
        <LeftControlPanel
          params={params}
          onChangeParams={setParams}
          regions={regions}
          selectedNodeId={selectedNodeId}
          onSelectNode={setSelectedNodeId}
          activeX0={activeX0}
          onChangeNodeX0={handleChangeNodeX0}
          onToggleElectrode={handleToggleElectrode}
          onApplyPosteriorToSim={handleApplyPosteriorToSim}
          selectedPosterior={inferenceResult?.nodePosteriors[selectedNodeId] ?? null}
          hasInference={inferenceResult !== null}
          inferenceConfig={inferenceConfig}
          onChangeInferenceConfig={setInferenceConfig}
        />

        <main className="flex-1 p-4 lg:p-5 overflow-y-auto space-y-4">
          {activeTab === 'network' && (
            <>
              <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 items-stretch">
                <div className="xl:col-span-7">
                  <ConnectomeCanvas
                    regions={regions}
                    weights={weights}
                    simResult={simResult}
                    sampleIdx={sampleIdx}
                    selectedNodeId={selectedNodeId}
                    onSelectNode={setSelectedNodeId}
                    onUpdateWeight={handleUpdateWeight}
                    posteriors={inferenceResult?.nodePosteriors ?? null}
                    activeX0={activeX0}
                  />
                </div>
                <div className="xl:col-span-5">
                  <PhasePortraitPanel
                    region={regions[selectedNodeId] ?? regions[0]}
                    simResult={simResult}
                    sampleIdx={sampleIdx}
                  />
                </div>
              </div>

              <MultiChannelTray
                regions={regions}
                simResult={simResult}
                sampleIdx={sampleIdx}
                onScrubSample={(idx) => {
                  setIsPlaying(false);
                  setSampleIdx(idx);
                }}
                selectedNodeId={selectedNodeId}
                onSelectNode={setSelectedNodeId}
              />
            </>
          )}

          {activeTab === 'inference' && (
            <InferenceView
              regions={regions}
              inferenceResult={inferenceResult}
              isInferring={isInferring}
              onRunInference={handleRunInference}
              onSelectNode={setSelectedNodeId}
              onApplyPosteriorToSim={handleApplyPosteriorToSim}
            />
          )}

          {activeTab === 'fit' && (
            <ElectrodeFitView
              regions={regions}
              weights={weights}
              params={params}
              observed={observed}
              simResult={simResult}
              inferenceResult={inferenceResult}
              onRunInference={handleRunInference}
              onImportObservedEnvelope={handleImportObservedEnvelope}
            />
          )}

          {activeTab === 'equations' && (
            <EquationSpecView
              params={params}
              selectedNodeCode={regions[selectedNodeId]?.code ?? 'L-HPC'}
              selectedNodeX0={activeX0[selectedNodeId] ?? -1.6}
            />
          )}
        </main>
      </div>
    </div>
  );
}
