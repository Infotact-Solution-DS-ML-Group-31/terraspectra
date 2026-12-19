import { lazy, Suspense, useEffect, useRef, useState } from 'react';
import { Sidebar } from './components/Sidebar';
import { OverviewView } from './views/OverviewView';
import { DatasetExplorerView } from './views/DatasetExplorerView';
import { QualityReportsView } from './views/QualityReportsView';
import { DatasetUploadView } from './views/DatasetUploadView';
import { api } from './api/client';
import type { ViewId } from './types/api';

const SpectralAnalyticsView = lazy(() => import('./views/SpectralAnalyticsView').then((module) => ({ default: module.SpectralAnalyticsView })));
const RoiComparisonView = lazy(() => import('./views/RoiComparisonView').then((module) => ({ default: module.RoiComparisonView })));
const PcaAnalysisView = lazy(() => import('./views/PcaAnalysisView').then((module) => ({ default: module.PcaAnalysisView })));
const ClusteringView = lazy(() => import('./views/ClusteringView').then((module) => ({ default: module.ClusteringView })));
const ModelExplorerView = lazy(() => import('./views/ModelExplorerView').then((module) => ({ default: module.ModelExplorerView })));
const DiseasePredictionView = lazy(() => import('./views/DiseasePredictionView'));
const GisDashboardView = lazy(() => import('./views/GisDashboardView').then((module) => ({ default: module.GisDashboardView })));
const SpatialIntelligenceView = lazy(() => import('./views/SpatialIntelligenceView'));
const TemporalIntelligenceView = lazy(() => import('./views/TemporalIntelligenceView'));

const linkedViews: readonly ViewId[] = ['spatial-intelligence', 'temporal-intelligence', 'gis-dashboard'];
const viewFromHash = () => linkedViews.find((view) => window.location.hash === `#${view}`);

function App() {
  const [activeView, setActiveView] = useState<ViewId>(() => viewFromHash() ?? 'overview');
  const [backendStatus, setBackendStatus] = useState<'healthy' | 'degraded' | 'unknown'>('unknown');
  const main = useRef<HTMLElement>(null);
  const previousView = useRef(activeView);

  useEffect(() => {
    api.health()
      .then((h) => setBackendStatus(h.status))
      .catch(() => setBackendStatus('degraded'));
  }, []);

  useEffect(() => {
    if (linkedViews.includes(activeView) || linkedViews.includes(previousView.current)) {
      main.current?.scrollTo(0, 0);
    }
    previousView.current = activeView;
  }, [activeView]);

  useEffect(() => {
    function followHash() {
      setActiveView((current) => viewFromHash() ?? (linkedViews.includes(current) ? 'overview' : current));
    }
    window.addEventListener('hashchange', followHash);
    return () => window.removeEventListener('hashchange', followHash);
  }, []);

  function navigate(view: ViewId) {
    if (linkedViews.includes(view) && viewFromHash() !== view) {
      window.history.pushState(null, '', `#${view}`);
    } else if (!linkedViews.includes(view) && viewFromHash()) {
      window.history.pushState(null, '', window.location.pathname + window.location.search);
    }
    setActiveView(view);
  }

  function renderView() {
    switch (activeView) {
      case 'overview':
        return <OverviewView />;
      case 'dataset-explorer':
        return <DatasetExplorerView />;
      case 'spectral-analytics':
        return <SpectralAnalyticsView />;
      case 'roi-comparison':
        return <RoiComparisonView />;
      case 'quality-reports':
        return <QualityReportsView />;
      case 'pca-analysis':
        return <PcaAnalysisView />;
      case 'clustering':
        return <ClusteringView />;
      case 'dataset-upload':
        return <DatasetUploadView />;
      case 'model-explorer':
        return <ModelExplorerView />;
      case 'spatial-intelligence':
        return <SpatialIntelligenceView />;
      case 'temporal-intelligence':
        return <TemporalIntelligenceView />;
      case 'disease-prediction':
        return <DiseasePredictionView />;
      case 'gis-dashboard':
        return <GisDashboardView />;
      default:
        return <OverviewView />;
    }
  }

  return (
    <div className="flex h-dvh overflow-hidden bg-slate-950">
      <Sidebar
        activeView={activeView}
        onNavigate={navigate}
        backendStatus={backendStatus}
      />
      <main ref={main} className="min-w-0 flex-1 overflow-y-auto">
        <div className="min-h-full px-3 py-4 sm:px-8 sm:py-8">
          <Suspense fallback={<div className="text-sm text-slate-400">Loading view...</div>}>
            {renderView()}
          </Suspense>
        </div>
      </main>
    </div>
  );
}

export default App;
