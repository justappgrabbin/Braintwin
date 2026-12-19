import React from 'react';
import { SimulationResult } from '../engine/epileptor';
import { BrainRegion } from '../engine/patients';

interface PhasePortraitPanelProps {
  region: BrainRegion;
  simResult: SimulationResult;
  sampleIdx: number;
}

export const PhasePortraitPanel: React.FC<PhasePortraitPanelProps> = ({
  region,
  simResult,
  sampleIdx,
}) => {
  const id = region.id;
  const x1Arr = simResult.x1[id];
  const y1Arr = simResult.y1[id];
  const zArr = simResult.z[id];
  const x2Arr = simResult.x2[id];
  const y2Arr = simResult.y2[id];
  const gArr = simResult.g[id];

  const curX1 = x1Arr?.[sampleIdx] ?? -1.6;
  const curY1 = y1Arr?.[sampleIdx] ?? -11.8;
  const curZ = zArr?.[sampleIdx] ?? 3.2;
  const curX2 = x2Arr?.[sampleIdx] ?? -0.65;
  const curY2 = y2Arr?.[sampleIdx] ?? 0.0;
  const curG = gArr?.[sampleIdx] ?? -0.16;

  // Map (x1 in [-2.5, 1.5], z in [2.4, 4.6]) to SVG [12..188] x [118..12]
  const mapX1 = (v: number) => 14 + ((Math.max(-2.4, Math.min(1.5, v)) + 2.4) / 3.9) * 174;
  const mapZ = (v: number) => 116 - ((Math.max(2.4, Math.min(4.6, v)) - 2.4) / 2.2) * 104;

  // Map (x2 in [-1.6, 1.4], g in [-0.3, 0.15])
  const mapX2 = (v: number) => 14 + ((Math.max(-1.6, Math.min(1.4, v)) + 1.6) / 3.0) * 174;
  const mapG = (v: number) => 116 - ((Math.max(-0.28, Math.min(0.16, v)) + 0.28) / 0.44) * 104;

  const totalLen = x1Arr?.length ?? 0;
  const stride = Math.max(1, Math.floor(totalLen / 360));

  let fullPathXZ = '';
  let activePathXZ = '';
  let fullPathX2G = '';
  let activePathX2G = '';

  for (let i = 0; i < totalLen; i += stride) {
    const px = mapX1(x1Arr[i]).toFixed(1);
    const pz = mapZ(zArr[i]).toFixed(1);
    fullPathXZ += (i === 0 ? 'M' : 'L') + `${px},${pz} `;
    if (i <= sampleIdx) {
      activePathXZ += (i === 0 ? 'M' : 'L') + `${px},${pz} `;
    }

    const px2 = mapX2(x2Arr[i]).toFixed(1);
    const pg = mapG(gArr[i]).toFixed(1);
    fullPathX2G += (i === 0 ? 'M' : 'L') + `${px2},${pg} `;
    if (i <= sampleIdx) {
      activePathX2G += (i === 0 ? 'M' : 'L') + `${px2},${pg} `;
    }
  }

  const onset = simResult.onsetTimes[id];
  const duration = simResult.seizureDuration[id] ?? 0;

  return (
    <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-md flex flex-col h-full">
      <div className="px-4 py-2.5 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between gap-2">
        <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100 truncate">
          4-Subsystem Phase Portrait · {region.code}
        </h2>
        <span className="text-xs font-mono tabular-nums text-slate-500 dark:text-slate-400 shrink-0">
          {onset >= 0 ? `Onset ${onset.toFixed(0)} ms · Dur ${duration.toFixed(0)} ms` : 'Interictal Resting'}
        </span>
      </div>

      <div className="p-3.5 space-y-3 flex-1 flex flex-col justify-between">
        {/* Phase Plane 1: Fast (x1) vs Slow Energy (z) */}
        <div className="space-y-1">
          <div className="flex items-center justify-between text-[11px] text-slate-500 dark:text-slate-400">
            <span>Fast-Slow Cycle (x1 vs Energy z)</span>
            <span className="font-mono tabular-nums">
              x1={curX1.toFixed(2)}, z={curZ.toFixed(2)}
            </span>
          </div>
          <svg
            viewBox="0 0 200 128"
            className="w-full h-36 bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 rounded cursor-crosshair"
            role="img"
            aria-label="Epileptor x1 versus z phase portrait"
          >
            {/* Reference gridlines */}
            <line x1="14" y1="64" x2="188" y2="64" className="stroke-slate-200 dark:stroke-slate-800" strokeWidth="0.5" strokeDasharray="2 2" />
            <line x1={mapX1(-0.75)} y1="12" x2={mapX1(-0.75)} y2="116" className="stroke-rose-300 dark:stroke-rose-900" strokeWidth="0.6" strokeDasharray="2 2" />
            <text x={mapX1(-0.75) + 2} y="20" className="fill-rose-500 text-[5px] font-mono">
              Ictal Threshold
            </text>

            <path d={fullPathXZ} fill="none" className="stroke-slate-300 dark:stroke-slate-700" strokeWidth="0.9" />
            <path d={activePathXZ} fill="none" className="stroke-blue-600 dark:stroke-cyan-400" strokeWidth="1.4" />
            <circle cx={mapX1(curX1)} cy={mapZ(curZ)} r="3.2" className="fill-rose-600 stroke-white dark:stroke-slate-950" strokeWidth="1" />
          </svg>
        </div>

        {/* Phase Plane 2: Spike-and-Wave (x2) vs Slow Filter (g) */}
        <div className="space-y-1">
          <div className="flex items-center justify-between text-[11px] text-slate-500 dark:text-slate-400">
            <span>Pop 2 vs Slow Filter (x2 vs g)</span>
            <span className="font-mono tabular-nums">
              x2={curX2.toFixed(2)}, g={curG.toFixed(3)}
            </span>
          </div>
          <svg
            viewBox="0 0 200 128"
            className="w-full h-32 bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 rounded cursor-crosshair"
            role="img"
            aria-label="Epileptor x2 versus g phase portrait"
          >
            <line x1="14" y1="64" x2="188" y2="64" className="stroke-slate-200 dark:stroke-slate-800" strokeWidth="0.5" strokeDasharray="2 2" />
            <path d={fullPathX2G} fill="none" className="stroke-slate-300 dark:stroke-slate-700" strokeWidth="0.9" />
            <path d={activePathX2G} fill="none" className="stroke-amber-600 dark:stroke-amber-400" strokeWidth="1.3" />
            <circle cx={mapX2(curX2)} cy={mapG(curG)} r="3.0" className="fill-amber-600 stroke-white dark:stroke-slate-950" strokeWidth="1" />
          </svg>
        </div>

        {/* 6-State Variable Tabular Readout */}
        <div className="grid grid-cols-2 gap-2 pt-1 text-xs">
          <div className="p-2 rounded bg-slate-50 dark:bg-slate-800/60 border border-slate-200 dark:border-slate-800">
            <div className="text-[11px] text-slate-500 dark:text-slate-400">01. Pop 1 (Fast)</div>
            <div className="font-mono tabular-nums font-semibold text-slate-900 dark:text-slate-100 mt-0.5">
              x1: {curX1.toFixed(2)} · y1: {curY1.toFixed(1)}
            </div>
          </div>
          <div className="p-2 rounded bg-slate-50 dark:bg-slate-800/60 border border-slate-200 dark:border-slate-800">
            <div className="text-[11px] text-slate-500 dark:text-slate-400">02. Energy Clock</div>
            <div className="font-mono tabular-nums font-semibold text-slate-900 dark:text-slate-100 mt-0.5">
              z: {curZ.toFixed(3)}
            </div>
          </div>
          <div className="p-2 rounded bg-slate-50 dark:bg-slate-800/60 border border-slate-200 dark:border-slate-800">
            <div className="text-[11px] text-slate-500 dark:text-slate-400">03. Pop 2 (Wave)</div>
            <div className="font-mono tabular-nums font-semibold text-slate-900 dark:text-slate-100 mt-0.5">
              x2: {curX2.toFixed(2)} · y2: {curY2.toFixed(2)}
            </div>
          </div>
          <div className="p-2 rounded bg-slate-50 dark:bg-slate-800/60 border border-slate-200 dark:border-slate-800">
            <div className="text-[11px] text-slate-500 dark:text-slate-400">04. Slow Filter</div>
            <div className="font-mono tabular-nums font-semibold text-slate-900 dark:text-slate-100 mt-0.5">
              g: {curG.toFixed(4)}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
