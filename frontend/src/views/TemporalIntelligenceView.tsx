import { useEffect, useState } from 'react';
import { History, ShieldAlert } from 'lucide-react';
import { loadTemporalEvidence, loadTemporalFrame, temporalError } from '../api/temporalDemoEvidence';
import { Card } from '../components/Card';
import { ErrorBanner } from '../components/ErrorBanner';
import { LoadingState } from '../components/LoadingState';
import type { TemporalObservation } from '../types/temporalDemo';
import { DayControls, HistoricalMask, SpectralProgression } from './temporal/TemporalHistory';
import { ProjectionChart, ProjectionEvaluation } from './temporal/TemporalProjectionEvidence';

type Evidence = Awaited<ReturnType<typeof loadTemporalEvidence>>;
type Frame = { observation: TemporalObservation } | { error: string };

function Retry({ label, onRetry }: { label: string; onRetry: () => void }) {
  return <button type="button" onClick={onRetry} className="mt-3 rounded-md border border-slate-700 px-3 py-2 text-sm text-slate-100 hover:bg-slate-800 focus-visible:outline focus-visible:outline-cyan-400">{label}</button>;
}

function TemporalEvidence({ evidence }: { evidence: Evidence }) {
  const { timeline, projection, evaluation } = evidence;
  const [index, setIndex] = useState(0);
  const [frames, setFrames] = useState<Partial<Record<number, Frame>>>({});
  const [attempt, setAttempt] = useState(0);
  const day = timeline.historical_days[index];
  const frame = frames[day];

  useEffect(() => {
    const controller = new AbortController();
    for (const requestedDay of timeline.historical_days) {
      void loadTemporalFrame(requestedDay, timeline, controller.signal).then((observation) => {
        if (!controller.signal.aborted) setFrames((current) => ({ ...current, [requestedDay]: { observation } }));
      }).catch((error: unknown) => {
        if (!controller.signal.aborted) setFrames((current) => ({ ...current, [requestedDay]: { error: temporalError(error) } }));
      });
    }
    return () => controller.abort();
  }, [timeline, attempt]);

  function retryFrames() {
    setFrames({});
    setAttempt((current) => current + 1);
  }

  const history = new Map<number, TemporalObservation>();
  for (const historicalDay of timeline.historical_days) {
    const historicalFrame = frames[historicalDay];
    if (historicalFrame && 'observation' in historicalFrame) history.set(historicalDay, historicalFrame.observation);
  }
  const selectedObservation = history.get(day);
  const [height, width] = timeline.scene_shape_hwc;
  const overview = [
    ['Historical observations', `${timeline.historical_days.length} · Every ${timeline.observation_interval_days} days`],
    ['Scene dimensions', `${height} × ${width} pixels`],
    ['Spectral bands', `${timeline.spectral_band_count} bands`],
    ['Projection horizons', `${timeline.projection_horizons_days.join(', ')} days`],
  ];

  return (
    <>
      <section aria-labelledby="temporal-overview-heading" className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 id="temporal-overview-heading" className="text-xl font-semibold">Sequence overview</h2>
          <a className="text-sm text-cyan-300 underline underline-offset-4 focus-visible:outline focus-visible:outline-cyan-400" href="#gis-dashboard">GIS Dashboard</a>
        </div>
        <Card className="space-y-3 sm:p-5">
          <p className="break-words text-sm text-slate-300">{timeline.sequence_id} · Seed {timeline.seed} · One aligned generated scene</p>
          <dl className="grid grid-cols-2 gap-2 lg:grid-cols-4">
            {overview.map(([label, value]) => <div key={label} className="min-w-0 rounded-md border border-slate-800 bg-slate-950/60 p-3">
              <dt className="text-xs text-slate-400">{label}</dt><dd className="mt-1 text-sm font-semibold text-cyan-200">{value}</dd>
            </div>)}
          </dl>
        </Card>
      </section>

      <section aria-labelledby="temporal-history-heading" className="min-w-0 space-y-3">
        <h2 id="temporal-history-heading" className="text-xl font-semibold">Historical timeline</h2>
        <DayControls timeline={timeline} index={index} onSelect={setIndex} />
        {selectedObservation ? <HistoricalMask observation={selectedObservation} /> : frame && 'error' in frame ? (
          <div>
            <div role="alert"><ErrorBanner message={`Day ${day} · ${frame.error}`} /></div>
            <Retry label="Retry historical observations" onRetry={retryFrames} />
          </div>
        ) : <div role="status"><LoadingState message={`Loading simulation day ${day}…`} /></div>}
      </section>

      {selectedObservation && <SpectralProgression observation={selectedObservation} />}
      <ProjectionChart timeline={timeline} projection={projection} evaluation={evaluation} history={history}
        failed={Object.values(frames).some((item) => item && 'error' in item)} onRetry={retryFrames} />
      <ProjectionEvaluation evaluation={evaluation} />
      <Card>
        <h2 className="font-semibold text-slate-100">Scientific scope</h2>
        <p className="mt-2 text-sm leading-relaxed text-slate-300">
          This sequence supplies procedural historical masks and a scalar simulated-stress projection. Spatial Intelligence shows synthetic classifier results.
          Model Explorer includes real VINIoT spectral evaluation. GIS Dashboard measures thresholded spectral anomalies on supported rasters.
          Public disease inference remains unavailable.
        </p>
        <details className="mt-3 border-t border-slate-800 pt-3 text-xs text-slate-300">
          <summary className="cursor-pointer focus-visible:outline focus-visible:outline-cyan-400">Experiment limitations</summary>
          <ul className="mt-2 list-disc space-y-1 pl-5">{timeline.limitations.map((item) => <li key={item}>{item}</li>)}</ul>
        </details>
      </Card>
    </>
  );
}

export default function TemporalIntelligenceView() {
  const [attempt, setAttempt] = useState(0);
  const [state, setState] = useState<{ evidence: Evidence } | { error: string }>();

  useEffect(() => {
    const controller = new AbortController();
    void loadTemporalEvidence(controller.signal).then((evidence) => {
      if (!controller.signal.aborted) setState({ evidence });
    }).catch((error: unknown) => {
      if (!controller.signal.aborted) setState({ error: temporalError(error) });
    });
    return () => controller.abort();
  }, [attempt]);

  return (
    <div className="mx-auto max-w-screen-2xl space-y-5 sm:space-y-6">
      <header>
        <h1 className="flex items-center gap-2.5 text-2xl font-bold tracking-tight sm:text-3xl">
          <History className="size-6 shrink-0 text-cyan-400" aria-hidden="true" /> Temporal Intelligence
        </h1>
        <p className="mt-1 text-sm text-slate-400">Weekly hyperspectral observations and a 21-day simulated stress projection.</p>
      </header>
      <aside aria-label="Scientific limitation" className="sticky top-0 z-20 flex items-start gap-2 rounded-lg border border-amber-500/40 bg-[#211b16] p-3 text-xs leading-relaxed text-amber-100 shadow-md shadow-slate-950/70 sm:gap-3 sm:px-4 sm:text-sm">
        <ShieldAlert size={18} className="mt-0.5 shrink-0 text-amber-400" aria-hidden="true" />
        <p><strong>Synthetic demonstration only.</strong> Historical scenes are generated observations. Temporal projections estimate a simulated stress indicator and are not validated fungal disease forecasts or treatment recommendations.</p>
      </aside>
      {!state ? <div role="status"><LoadingState message="Loading verified temporal evidence…" /></div> : 'error' in state ? (
        <div>
          <div role="alert"><ErrorBanner message={state.error} /></div>
          <Retry label="Retry temporal evidence" onRetry={() => { setState(undefined); setAttempt((current) => current + 1); }} />
        </div>
      ) : <TemporalEvidence evidence={state.evidence} />}
    </div>
  );
}
