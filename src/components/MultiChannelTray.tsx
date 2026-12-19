import React, { useState } from 'react';
import { SimulationResult } from '../engine/epileptor';
import { BrainRegion } from '../engine/patients';

interface MultiChannelTrayProps {
  regions: BrainRegion[];
  simResult: SimulationResult;
  sampleIdx: number;
  onScrubSample: (idx: number) => void;
  selectedNodeId: number;
  onSelectNode: (id: number) => void;
}

export const MultiChannelTray: React.FC<MultiChannelTrayProps> = ({
  regions,
  simResult,
  sampleIdx,
  onScrubSample,
  selectedNodeId,
  onSelectNode,
}) => {
  const [channelVar, setChannelVar] = useState<'lfp' | 'z'>('lfp');
  const [showAllChannels, setShowAllChannels] = useState(false);

  const times = simResult.times;
  const totalSamples = times.length;
  const maxTime = times[totalSamples - 1] ?? 1800;

  // Prioritize selected node + active seizing nodes + observed nodes
  const rankedRegions = [...regions].sort((a, b) => {
    if (a.id === selectedNodeId) return -1;
    if (b.id === selectedNodeId) return 1;
    const durDiff = (simResult.seizureDuration[b.id] ?? 0) - (simResult.seizureDuration[a.id] ?? 0);
    if (Math.abs(durDiff) > 20) return durDiff;
    return Number(b.hasElectrode) - Number(a.hasElectrode);
  });

  const visibleRegions = showAllChannels ? regions : rankedRegions.slice(0, 6);
  const stride = Math.max(1, Math.floor(totalSamples / 280));
  const playheadPct = totalSamples > 1 ? (sampleIdx / (totalSamples - 1)) * 100 : 0;

  const handleSvgClick = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    onScrubSample(Math.round(frac * (totalSamples - 1)));
  };

  return (
    <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-md flex flex-col">
      {/* Tray Header */}
      <div className="px-4 py-2 border-b border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <h3 className="text-xs font-semibold tracking-wide text-slate-900 dark:text-slate-100">
            Multi-Channel SEEG &amp; Permittivity Telemetry
          </h3>
          <span className="text-xs font-mono tabular-nums text-slate-500 dark:text-slate-400">
            Window: 0–{maxTime.toFixed(0)} ms · Click waveform to scrub
          </span>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setShowAllChannels((v) => !v)}
            className="px-2.5 py-1 text-xs font-medium rounded border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 text-slate-700 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-700 cursor-pointer whitespace-nowrap"
          >
            {showAllChannels ? 'Top 6 Active Channels' : `All ${regions.length} Channels`}
          </button>

          <div className="flex items-center gap-1 p-0.5 bg-slate-100 dark:bg-slate-800 rounded">
            <button
              type="button"
              onClick={() => setChannelVar('lfp')}
              className={`px-2.5 py-1 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                channelVar === 'lfp'
                  ? 'bg-white dark:bg-slate-900 text-slate-900 dark:text-slate-100 shadow-xs'
                  : 'text-slate-600 dark:text-slate-400'
              }`}
            >
              LFP (-x1 + x2)
            </button>
            <button
              type="button"
              onClick={() => setChannelVar('z')}
              className={`px-2.5 py-1 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                channelVar === 'z'
                  ? 'bg-white dark:bg-slate-900 text-slate-900 dark:text-slate-100 shadow-xs'
                  : 'text-slate-600 dark:text-slate-400'
              }`}
            >
              Permittivity (z)
            </button>
          </div>
        </div>
      </div>

      {/* Stacked Channels */}
      <div className="divide-y divide-slate-100 dark:divide-slate-800/80 max-h-[260px] overflow-y-auto">
        {visibleRegions.map((region) => {
          const series = channelVar === 'lfp' ? simResult.lfp[region.id] : simResult.z[region.id];
          const minVal = channelVar === 'lfp' ? -1.8 : 2.3;
          const maxVal = channelVar === 'lfp' ? 2.6 : 4.5;
          const span = maxVal - minVal;

          let path = '';
          for (let i = 0; i < totalSamples; i += stride) {
            const x = ((i / Math.max(1, totalSamples - 1)) * 1000).toFixed(1);
            const norm = Math.max(0, Math.min(1, ((series?.[i] ?? 0) - minVal) / span));
            const y = (34 - norm * 30).toFixed(1);
            path += (i === 0 ? 'M' : 'L') + `${x},${y} `;
          }

          const isSelected = region.id === selectedNodeId;
          const isSeizingNow = (simResult.x1[region.id]?.[sampleIdx] ?? -1.6) > -0.75;
          const onset = simResult.onsetTimes[region.id];

          return (
            <div
              key={region.id}
              className={`flex items-center gap-3 px-4 py-1.5 ${
                isSelected ? 'bg-blue-50/60 dark:bg-cyan-950/25' : ''
              }`}
            >
              <button
                type="button"
                onClick={() => onSelectNode(region.id)}
                className="w-36 shrink-0 text-left flex items-center justify-between gap-2 cursor-pointer group"
              >
                <span
                  className={`font-mono text-xs font-semibold ${
                    isSelected
                      ? 'text-blue-700 dark:text-cyan-400'
                      : 'text-slate-800 dark:text-slate-200 group-hover:text-blue-600'
                  }`}
                >
                  {region.code}
                </span>
                <span className="text-[11px] font-mono tabular-nums text-slate-500 dark:text-slate-400">
                  {onset >= 0 ? `${onset.toFixed(0)}ms` : 'Quiet'}
                </span>
              </button>

              <div className="relative flex-1 h-9">
                <svg
                  viewBox="0 0 1000 36"
                  preserveAspectRatio="none"
                  onClick={handleSvgClick}
                  className="w-full h-full cursor-crosshair"
                  role="img"
                  aria-label={`${region.code} ${channelVar} trace`}
                >
                  <line
                    x1="0"
                    y1="18"
                    x2="1000"
                    y2="18"
                    className="stroke-slate-200 dark:stroke-slate-800"
                    strokeWidth="0.8"
                  />
                  <path
                    d={path}
                    fill="none"
                    stroke={
                      isSeizingNow
                        ? '#dc2626'
                        : channelVar === 'lfp'
                          ? '#2563eb'
                          : '#d97706'
                    }
                    strokeWidth="1.5"
                  />
                  <line
                    x1={playheadPct * 10}
                    y1="0"
                    x2={playheadPct * 10}
                    y2="36"
                    stroke="#0f172a"
                    className="dark:stroke-slate-200"
                    strokeWidth="1.4"
                    strokeOpacity="0.65"
                  />
                </svg>
              </div>

              <div className="w-20 shrink-0 text-right font-mono tabular-nums text-xs text-slate-700 dark:text-slate-300">
                {(series?.[sampleIdx] ?? 0).toFixed(2)}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
