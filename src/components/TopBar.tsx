import React from 'react';

export type WorkspaceTab = 'network' | 'inference' | 'fit' | 'equations';

interface TopBarProps {
  activeTab: WorkspaceTab;
  onSelectTab: (tab: WorkspaceTab) => void;
  onRunInference: () => void;
  isInferring: boolean;
  progressText: string | null;
}

const NAV_ITEMS: Array<{ id: WorkspaceTab; label: string }> = [
  { id: 'network', label: 'Network & Dynamics' },
  { id: 'inference', label: 'Bayesian Inference' },
  { id: 'fit', label: 'Electrode Fit' },
  { id: 'equations', label: 'Equation Spec' },
];

export const TopBar: React.FC<TopBarProps> = ({
  activeTab,
  onSelectTab,
  onRunInference,
  isInferring,
  progressText,
}) => {
  return (
    <header className="h-14 border-b border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 px-6 flex items-center justify-between gap-8 shrink-0">
      {/* Zone 1: Single-element brand wordmark */}
      <a
        href="#top"
        onClick={(e) => {
          e.preventDefault();
          onSelectTab('network');
        }}
        className="text-base font-semibold tracking-tight text-slate-900 dark:text-slate-100 whitespace-nowrap shrink-0"
      >
        Epileptor Twin
      </a>

      {/* Zone 2: 4 single-line text navigation links */}
      <nav className="flex items-center gap-6 overflow-x-auto" aria-label="Primary Workspace">
        {NAV_ITEMS.map((item) => {
          const isActive = activeTab === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onSelectTab(item.id)}
              className={`py-1 text-sm font-medium transition-colors whitespace-nowrap shrink-0 border-b-2 ${
                isActive
                  ? 'text-blue-600 dark:text-cyan-400 border-blue-600 dark:border-cyan-400'
                  : 'text-slate-600 dark:text-slate-400 border-transparent hover:text-slate-900 dark:hover:text-slate-200'
              }`}
            >
              {item.label}
            </button>
          );
        })}
      </nav>

      {/* Zone 3: 1 primary CTA */}
      <div className="flex items-center shrink-0">
        <button
          type="button"
          onClick={onRunInference}
          disabled={isInferring}
          className="px-4 py-2 text-xs font-semibold rounded bg-blue-600 hover:bg-blue-700 disabled:bg-blue-400 dark:bg-cyan-500 dark:hover:bg-cyan-400 dark:disabled:bg-cyan-700 text-white dark:text-slate-950 transition-colors whitespace-nowrap shrink-0 cursor-pointer disabled:cursor-wait tabular-nums"
        >
          {isInferring ? progressText ?? 'Inferring...' : 'Run Inference'}
        </button>
      </div>
    </header>
  );
};
