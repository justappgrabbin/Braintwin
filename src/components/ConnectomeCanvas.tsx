import React, { useState } from 'react';
import { SimulationResult, classifyX0 } from '../engine/epileptor';
import { BrainRegion } from '../engine/patients';
import { NodePosterior } from '../engine/bayesianInference';

interface ConnectomeCanvasProps {
  regions: BrainRegion[];
  weights: number[][];
  simResult: SimulationResult;
  sampleIdx: number;
  selectedNodeId: number;
  onSelectNode: (id: number) => void;
  onUpdateWeight: (i: number, j: number, nextWeight: number) => void;
  posteriors: NodePosterior[] | null;
  activeX0: number[];
}

export const ConnectomeCanvas: React.FC<ConnectomeCanvasProps> = ({
  regions,
  weights,
  simResult,
  sampleIdx,
  selectedNodeId,
  onSelectNode,
  onUpdateWeight,
  posteriors,
  activeX0,
}) => {
  const [viewMode, setViewMode] = useState<'graph' | 'matrix'>('graph');
  const [showPosteriorHalos, setShowPosteriorHalos] = useState(true);
  const [hoveredEdge, setHoveredEdge] = useState<{ i: number; j: number; w: number } | null>(null);
  const [selectedPair, setSelectedPair] = useState<[number, number]>([0, 1]);

  const N = regions.length;
  const currentTime = simResult.times[sampleIdx] ?? 0;

  // Count currently firing nodes (x1 > -0.75)
  let activeSeizingCount = 0;
  for (let i = 0; i < N; i++) {
    if ((simResult.x1[i]?.[sampleIdx] ?? -1.6) > -0.75) {
      activeSeizingCount++;
    }
  }

  // Unique undirected structural edges for SVG rendering
  const edges: Array<{ i: number; j: number; w: number }> = [];
  for (let i = 0; i < N; i++) {
    for (let j = i + 1; j < N; j++) {
      const w = Math.max(weights[i][j], weights[j][i]);
      if (w > 0.02) {
        edges.push({ i, j, w });
      }
    }
  }

  const pairWeight = weights[selectedPair[0]]?.[selectedPair[1]] ?? 0;

  return (
    <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-md flex flex-col h-full min-h-[420px]">
      {/* Toolbar */}
      <div className="px-4 py-2.5 border-b border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
            Structural Connectome &amp; Propagation Field
          </h2>
          <span className="text-xs text-slate-500 dark:text-slate-400 font-mono tabular-nums">
            t = {currentTime.toFixed(1)} ms · Active: {activeSeizingCount}/{N}
          </span>
        </div>

        <div className="flex items-center gap-2">
          {posteriors && viewMode === 'graph' && (
            <button
              type="button"
              onClick={() => setShowPosteriorHalos((v) => !v)}
              className={`px-2.5 py-1 text-xs font-medium rounded border transition-colors cursor-pointer whitespace-nowrap ${
                showPosteriorHalos
                  ? 'bg-blue-50 dark:bg-cyan-950/60 border-blue-200 dark:border-cyan-700 text-blue-700 dark:text-cyan-300'
                  : 'bg-slate-50 dark:bg-slate-800 border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-400'
              }`}
            >
              Posterior Uncertainty Halos
            </button>
          )}
          <div className="flex items-center gap-1 p-0.5 bg-slate-100 dark:bg-slate-800 rounded">
            <button
              type="button"
              onClick={() => setViewMode('graph')}
              className={`px-2.5 py-1 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                viewMode === 'graph'
                  ? 'bg-white dark:bg-slate-900 text-slate-900 dark:text-slate-100 shadow-xs'
                  : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
              }`}
            >
              Anatomical Graph
            </button>
            <button
              type="button"
              onClick={() => setViewMode('matrix')}
              className={`px-2.5 py-1 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                viewMode === 'matrix'
                  ? 'bg-white dark:bg-slate-900 text-slate-900 dark:text-slate-100 shadow-xs'
                  : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
              }`}
            >
              Connectivity Matrix W
            </button>
          </div>
        </div>
      </div>

      {viewMode === 'graph' ? (
        <div className="relative flex-1 p-3 flex items-center justify-center bg-slate-50/50 dark:bg-slate-950/40">
          <svg
            viewBox="0 0 100 84"
            className="w-full h-full max-h-[430px] cursor-crosshair select-none"
            role="img"
            aria-label="Brain structural connectome network graph"
          >
            {/* Subtle axial brain hemisphere contour */}
            <path
              d="M 49,7 C 28,7 12,21 11,42 C 10,63 23,77 45,77 C 48,77 49,74 49,70 Z"
              className="fill-white/70 dark:fill-slate-900/60 stroke-slate-200 dark:stroke-slate-800"
              strokeWidth="0.45"
            />
            <path
              d="M 51,7 C 72,7 88,21 89,42 C 90,63 77,77 55,77 C 52,77 51,74 51,70 Z"
              className="fill-white/70 dark:fill-slate-900/60 stroke-slate-200 dark:stroke-slate-800"
              strokeWidth="0.45"
            />
            <line
              x1="50"
              y1="6"
              x2="50"
              y2="78"
              className="stroke-slate-200 dark:stroke-slate-800"
              strokeWidth="0.3"
              strokeDasharray="1.2 1.2"
            />

            {/* Hemisphere labels */}
            <text x="12" y="12" className="fill-slate-400 dark:fill-slate-500 text-[2.4px] font-mono">
              LEFT HEMISPHERE
            </text>
            <text x="72" y="12" className="fill-slate-400 dark:fill-slate-500 text-[2.4px] font-mono">
              RIGHT HEMISPHERE
            </text>

            {/* Structural Edges */}
            {edges.map(({ i, j, w }) => {
              const r1 = regions[i];
              const r2 = regions[j];
              const x1i = simResult.x1[i]?.[sampleIdx] ?? -1.6;
              const x1j = simResult.x1[j]?.[sampleIdx] ?? -1.6;
              const isPropagating = x1i > -0.8 || x1j > -0.8;
              const isConnectedToSelected = i === selectedNodeId || j === selectedNodeId;
              return (
                <line
                  key={`${i}-${j}`}
                  x1={r1.x}
                  y1={r1.y}
                  x2={r2.x}
                  y2={r2.y}
                  onMouseEnter={() => setHoveredEdge({ i, j, w })}
                  onMouseLeave={() => setHoveredEdge(null)}
                  onClick={() => {
                    setSelectedPair([i, j]);
                    setViewMode('matrix');
                  }}
                  stroke={
                    isPropagating
                      ? '#ef4444'
                      : isConnectedToSelected
                        ? '#2563eb'
                        : '#94a3b8'
                  }
                  strokeOpacity={isPropagating ? 0.35 + 0.55 * w : isConnectedToSelected ? 0.75 : 0.18 + 0.45 * w}
                  strokeWidth={0.35 + w * 1.35}
                  className="transition-colors cursor-pointer"
                />
              );
            })}

            {/* Brain Region Nodes */}
            {regions.map((region) => {
              const x1Val = simResult.x1[region.id]?.[sampleIdx] ?? -1.6;
              const isSeizing = x1Val > -0.75;
              const intensity = Math.max(0, Math.min(1, (x1Val + 1.65) / 1.85));
              const isSelected = region.id === selectedNodeId;
              const post = posteriors?.[region.id];
              const zone = post ? post.inferredZone : classifyX0(activeX0[region.id] ?? region.trueX0);

              const fillHex = isSeizing
                ? '#dc2626'
                : zone === 'EZ'
                  ? '#f97316'
                  : zone === 'PZ'
                    ? '#eab308'
                    : '#0ea5e9';

              return (
                <g
                  key={region.id}
                  transform={`translate(${region.x}, ${region.y})`}
                  onClick={() => onSelectNode(region.id)}
                  className="cursor-pointer"
                >
                  {/* Posterior epistemic uncertainty halo (std proportional radius) */}
                  {post && showPosteriorHalos && (
                    <circle
                      r={3.2 + post.std * 11.5}
                      fill="none"
                      stroke={post.std > 0.22 ? '#f59e0b' : '#38bdf8'}
                      strokeOpacity={post.std > 0.22 ? 0.6 : 0.35}
                      strokeWidth={0.35}
                      strokeDasharray={post.hasElectrode ? undefined : '1.1 0.8'}
                    />
                  )}

                  {/* Active seizure wave ring */}
                  {isSeizing && (
                    <circle
                      r={3.8 + intensity * 2.6}
                      fill="#ef4444"
                      fillOpacity={0.22}
                      stroke="#dc2626"
                      strokeWidth={0.3}
                    />
                  )}

                  {/* Selection ring */}
                  {isSelected && (
                    <circle
                      r={4.2}
                      fill="none"
                      stroke="#2563eb"
                      strokeWidth={0.55}
                    />
                  )}

                  {/* Main anatomical node */}
                  <circle
                    r={2.85}
                    fill={fillHex}
                    fillOpacity={isSeizing ? 1.0 : 0.85}
                    stroke="#ffffff"
                    strokeWidth={0.45}
                  />

                  {/* SEEG electrode marker (small crisp crosshair square if implanted) */}
                  {region.hasElectrode && (
                    <rect
                      x={-0.75}
                      y={-0.75}
                      width={1.5}
                      height={1.5}
                      fill="#ffffff"
                    />
                  )}

                  <text
                    y={5.4}
                    textAnchor="middle"
                    className="fill-slate-800 dark:fill-slate-200 text-[2.3px] font-mono font-semibold"
                  >
                    {region.code}
                  </text>
                </g>
              );
            })}
          </svg>

          {/* Corner HUD Legend & Probe */}
          <div className="absolute bottom-3 left-3 bg-white/95 dark:bg-slate-900/95 border border-slate-200 dark:border-slate-800 rounded px-3 py-1.5 text-[11px] text-slate-600 dark:text-slate-300 flex flex-wrap items-center gap-3">
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-red-600 inline-block" /> Ictal Firing
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-orange-500 inline-block" /> EZ
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-yellow-500 inline-block" /> PZ
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-sky-500 inline-block" /> HZ
            </span>
            <span className="text-slate-400">·</span>
            <span>White center = SEEG electrode</span>
            {posteriors && showPosteriorHalos && (
              <>
                <span className="text-slate-400">·</span>
                <span>Dashed ring = Thin-data uncertainty</span>
              </>
            )}
          </div>

          {hoveredEdge && (
            <div className="absolute top-3 right-3 bg-white/95 dark:bg-slate-900/95 border border-slate-200 dark:border-slate-800 rounded px-2.5 py-1 text-xs font-mono tabular-nums text-slate-800 dark:text-slate-200">
              Tract {regions[hoveredEdge.i].code} ↔ {regions[hoveredEdge.j].code}: W = {hoveredEdge.w.toFixed(2)} (click to edit)
            </div>
          )}
        </div>
      ) : (
        <div className="flex-1 p-4 flex flex-col gap-4 overflow-x-auto">
          <div className="flex flex-wrap items-center justify-between gap-4 bg-slate-50 dark:bg-slate-800/60 border border-slate-200 dark:border-slate-700 rounded px-3.5 py-2.5">
            <div className="text-xs text-slate-700 dark:text-slate-200">
              Editing tract weight:{' '}
              <span className="font-mono font-semibold">
                {regions[selectedPair[0]].code} ↔ {regions[selectedPair[1]].code}
              </span>
            </div>
            <div className="flex items-center gap-3">
              <input
                type="range"
                min={0}
                max={1}
                step={0.02}
                value={pairWeight}
                onChange={(e) =>
                  onUpdateWeight(selectedPair[0], selectedPair[1], parseFloat(e.target.value))
                }
                className="precision-slider w-40 bg-slate-200 dark:bg-slate-700"
                aria-label="Edit structural connectivity edge weight"
              />
              <span className="font-mono tabular-nums text-xs font-semibold w-10 text-right text-slate-900 dark:text-slate-100">
                {pairWeight.toFixed(2)}
              </span>
            </div>
          </div>

          <div className="overflow-x-auto">
            <div
              className="grid gap-[1px] bg-slate-200 dark:bg-slate-800 border border-slate-200 dark:border-slate-800 min-w-[520px]"
              style={{ gridTemplateColumns: `80px repeat(${N}, minmax(30px, 1fr))` }}
            >
              <div className="bg-slate-100 dark:bg-slate-900 p-1.5 text-[10px] font-mono text-slate-500">
                W_ij
              </div>
              {regions.map((r) => (
                <div
                  key={`col-${r.id}`}
                  className="bg-slate-100 dark:bg-slate-900 p-1 text-[10px] font-mono text-center text-slate-700 dark:text-slate-300 truncate"
                >
                  {r.code}
                </div>
              ))}

              {regions.map((rowReg, i) => (
                <React.Fragment key={`row-${rowReg.id}`}>
                  <div className="bg-slate-100 dark:bg-slate-900 px-2 py-1 text-[10px] font-mono font-medium text-slate-700 dark:text-slate-300 flex items-center">
                    {rowReg.code}
                  </div>
                  {regions.map((colReg, j) => {
                    const w = weights[i][j];
                    const isActivePair =
                      (selectedPair[0] === i && selectedPair[1] === j) ||
                      (selectedPair[0] === j && selectedPair[1] === i);
                    const bgAlpha = Math.min(1, w);
                    return (
                      <button
                        key={`cell-${i}-${j}`}
                        type="button"
                        disabled={i === j}
                        onClick={() => setSelectedPair([i, j])}
                        title={`${rowReg.code} ↔ ${colReg.code}: ${w.toFixed(2)}`}
                        style={{
                          backgroundColor:
                            i === j
                              ? undefined
                              : w > 0
                                ? `rgba(37, 99, 235, ${0.08 + 0.82 * bgAlpha})`
                                : undefined,
                        }}
                        className={`h-7 text-[10px] font-mono tabular-nums flex items-center justify-center transition-colors ${
                          i === j
                            ? 'bg-slate-200 dark:bg-slate-800 text-slate-400 cursor-default'
                            : w > 0.55
                              ? 'text-white cursor-pointer'
                              : 'bg-white dark:bg-slate-950 text-slate-600 dark:text-slate-400 cursor-pointer'
                        } ${isActivePair ? 'ring-2 ring-amber-500 z-10' : ''}`}
                      >
                        {i === j ? '—' : w > 0 ? w.toFixed(2) : ''}
                      </button>
                    );
                  })}
                </React.Fragment>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
