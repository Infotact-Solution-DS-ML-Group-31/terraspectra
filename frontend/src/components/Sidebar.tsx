import React from 'react';
import { clsx } from 'clsx';
import {
  LayoutDashboard,
  Database,
  LineChart,
  Layers,
  ClipboardList,
  Microscope,
  ScanLine,
  Boxes,
  Upload,
  Cpu,
  Grid3X3,
  History,
  Activity,
  Map,
} from 'lucide-react';
import type { ViewId } from '../types/api';

interface NavItem {
  id: ViewId;
  label: string;
  icon: React.ReactNode;
}

const NAV_ITEMS: NavItem[] = [
  { id: 'overview', label: 'Overview', icon: <LayoutDashboard size={18} /> },
  { id: 'dataset-explorer', label: 'Dataset Explorer', icon: <Database size={18} /> },
  { id: 'spectral-analytics', label: 'Spectral Analytics', icon: <LineChart size={18} /> },
  { id: 'roi-comparison', label: 'ROI Comparison', icon: <Layers size={18} /> },
  { id: 'pca-analysis', label: 'PCA Analysis', icon: <ScanLine size={18} /> },
  { id: 'clustering', label: 'Exploratory Clustering', icon: <Boxes size={18} /> },
  { id: 'quality-reports', label: 'Quality & Reports', icon: <ClipboardList size={18} /> },
  { id: 'dataset-upload', label: 'Dataset Upload', icon: <Upload size={18} /> },
  { id: 'model-explorer', label: 'Model Explorer', icon: <Cpu size={18} /> },
  { id: 'spatial-intelligence', label: 'Spatial Intelligence', icon: <Grid3X3 size={18} /> },
  { id: 'temporal-intelligence', label: 'Temporal Intelligence', icon: <History size={18} /> },
  { id: 'disease-prediction', label: 'Disease Prediction', icon: <Activity size={18} /> },
  { id: 'gis-dashboard', label: 'GIS Dashboard', icon: <Map size={18} /> },
];

interface SidebarProps {
  activeView: ViewId;
  onNavigate: (id: ViewId) => void;
  backendStatus: 'healthy' | 'degraded' | 'unknown';
}

export const Sidebar: React.FC<SidebarProps> = ({
  activeView,
  onNavigate,
  backendStatus,
}) => {
  const statusColor = {
    healthy: 'bg-emerald-500',
    degraded: 'bg-amber-500',
    unknown: 'bg-slate-500',
  }[backendStatus];

  return (
    <aside className="flex h-full w-12 shrink-0 flex-col border-r border-slate-800 bg-slate-900/80 backdrop-blur sm:w-56">
      {/* Logo */}
      <div className="flex items-center justify-center gap-2.5 border-b border-slate-800 py-5 sm:justify-start sm:px-4">
        <Microscope size={22} className="shrink-0 text-cyan-400" aria-hidden="true" />
        <div className="sr-only sm:not-sr-only">
          <span className="block text-sm font-bold tracking-tight text-slate-100">
            TerraSpectra
          </span>
          <span className="block text-[10px] font-medium uppercase tracking-widest text-slate-500">
            Hyperspectral Analytics
          </span>
        </div>
      </div>

      {/* Nav */}
      <nav aria-label="Main navigation" className="flex-1 space-y-0.5 overflow-y-auto px-1 py-4 sm:px-2">
        {NAV_ITEMS.map((item) => (
          <button
            key={item.id}
            type="button"
            title={item.label}
            aria-current={activeView === item.id ? 'page' : undefined}
            onClick={() => onNavigate(item.id)}
            className={clsx(
              'flex w-full items-center justify-center gap-2.5 rounded-md py-2 text-sm font-medium transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-cyan-400 sm:justify-start sm:px-3',
              activeView === item.id
                ? 'bg-cyan-500/15 text-cyan-300'
                : 'text-slate-400 hover:bg-slate-800 hover:text-slate-200'
            )}
          >
            <span aria-hidden="true" className={activeView === item.id ? 'text-cyan-400' : 'text-slate-500'}>
              {item.icon}
            </span>
            <span className="sr-only sm:not-sr-only">{item.label}</span>
          </button>
        ))}
      </nav>

      {/* Backend health pill */}
      <div className="border-t border-slate-800 py-3 sm:px-4">
        <div className="flex items-center justify-center gap-2 sm:justify-start" title={`Backend ${backendStatus}`}>
          <span className={clsx('h-2 w-2 rounded-full', statusColor)} />
          <span className="sr-only text-xs capitalize text-slate-500 sm:not-sr-only">
            Backend {backendStatus}
          </span>
        </div>
        <p className="mt-0.5 hidden text-[10px] text-slate-600 sm:block">FastAPI · port 8000</p>
      </div>
    </aside>
  );
};
