import { useEffect, useState } from 'react';
import { FlaskConical, ShieldAlert } from 'lucide-react';
import { loadSpatialDemo, spatialDemoError } from '../api/spatialDemoEvidence';
import { Card } from '../components/Card';
import { ErrorBanner } from '../components/ErrorBanner';
import { LoadingState } from '../components/LoadingState';
import type { SpatialDemoEvaluation, SpatialDemoMap } from '../types/spatialDemo';
import { SpatialModelComparison, SpatialModelEvaluation } from './spatial/SpatialModelEvidence';
import { EvidenceRetry, SpatialPatchMap } from './spatial/SpatialPatchMap';

const splitLabels = { train: 'Training', validation: 'Validation', test: 'Test' } as const;

type EvidenceState = { phase: 'loading' }
  | { phase: 'ready'; evaluation: SpatialDemoEvaluation; map: SpatialDemoMap }
  | { phase: 'error'; message: string };

function ExperimentOverview({ evidence }: { evidence: SpatialDemoEvaluation }) {
  const { configuration: config } = evidence;
  const [height, width, bands] = config.scene_shape_hwc;
  const memory = evidence.peak_process_working_set_bytes;
  const facts = [
    ['Experiment ID', evidence.experiment_id],
    ['Dataset provenance', config.data_provenance === 'synthetic_only' ? 'Generated synthetic data' : config.data_provenance],
    ['Spectral bands', bands.toLocaleString()],
    ['Scene (H × W)', `${height} × ${width} pixels`],
    ['Patch (H × W)', `${config.patch_size} × ${config.patch_size} pixels`],
    ['Experiment seed', config.seed.toLocaleString()],
    ['Total runtime', `${evidence.total_seconds.toFixed(2)} s`],
    ['Peak process memory', memory == null ? 'Unavailable' : `${(memory / 1024 ** 2).toFixed(2)} MiB`],
  ];
  return (
    <section aria-labelledby="spatial-overview-heading" className="space-y-3">
      <h2 id="spatial-overview-heading" className="text-xl font-semibold">Experiment overview</h2>
      <Card className="space-y-4 sm:p-5">
        <dl className="grid grid-cols-2 gap-2 xl:grid-cols-4">
          {facts.map(([label, value]) => (
            <div key={label} className="min-w-0 rounded-md border border-slate-800 bg-slate-950/70 p-2.5 sm:p-3">
              <dt className="text-xs text-slate-400">{label}</dt>
              <dd className="mt-1 break-words text-sm font-semibold text-slate-100">{value}</dd>
            </div>
          ))}
        </dl>
        <div className="grid gap-3 lg:grid-cols-2 lg:items-start">
          <div className="text-sm leading-relaxed text-slate-300">
            <p>{config.generator}</p>
            <p className="mt-2"><span className="font-medium text-slate-100">Evaluation unit</span> · {evidence.evaluation_unit}</p>
          </div>
          <table className="w-full text-left text-sm tabular-nums">
            <caption className="sr-only">Synthetic scene and patch counts by partition</caption>
            <thead className="bg-slate-800/70 text-xs text-slate-300">
              <tr><th scope="col" className="p-2">Partition</th><th scope="col" className="p-2 text-right">Scenes</th><th scope="col" className="p-2 text-right">Patches</th></tr>
            </thead>
            <tbody>
              {(Object.keys(splitLabels) as (keyof typeof splitLabels)[]).map((split) => (
                <tr key={split} className="border-t border-slate-800">
                  <th scope="row" className="p-2 font-medium">{splitLabels[split]}</th>
                  <td className="p-2 text-right text-cyan-200">{evidence.partitions[split].scene_count.toLocaleString()}</td>
                  <td className="p-2 text-right text-cyan-200">{evidence.partitions[split].patch_count.toLocaleString()}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </section>
  );
}

function ScientificScope({ limitations }: { limitations: string[] }) {
  return (
    <section aria-labelledby="spatial-scope-heading" className="space-y-3">
      <h2 id="spatial-scope-heading" className="text-xl font-semibold">Scientific scope</h2>
      <Card className="space-y-4 sm:p-5">
        <dl className="grid gap-3 text-sm sm:grid-cols-2">
          <div><dt className="font-semibold text-slate-100">Synthetic spatial patch classification</dt><dd className="text-slate-400">Generated hyperspectral scenes in Spatial Intelligence.</dd></div>
          <div><dt className="font-semibold text-slate-100">VINIoT mean-spectrum evaluation</dt><dd className="text-slate-400">Real specimen spectra evaluated separately in Model Explorer.</dd></div>
          <div><dt className="font-semibold text-slate-100">Restricted VINIoT specimen replay</dt><dd className="text-slate-400">Experimental replay for saved specimens in Disease Prediction.</dd></div>
          <div><dt className="font-semibold text-slate-100">Public disease inference</dt><dd className="text-slate-400">Disabled.</dd></div>
        </dl>
        {limitations.length > 0 && (
          <details className="border-t border-slate-800 pt-3 text-xs text-slate-300">
            <summary className="cursor-pointer rounded-sm font-medium focus-visible:outline focus-visible:outline-cyan-400">Limitations from the experiment record</summary>
            <ul className="mt-2 list-disc space-y-1 pl-5">{limitations.map((item) => <li key={item}>{item}</li>)}</ul>
          </details>
        )}
      </Card>
    </section>
  );
}

export default function SpatialIntelligenceView() {
  const [attempt, setAttempt] = useState(0);
  const [state, setState] = useState<EvidenceState>({ phase: 'loading' });

  useEffect(() => {
    const controller = new AbortController();
    loadSpatialDemo(controller.signal)
      .then((evidence) => {
        if (!controller.signal.aborted) setState({ phase: 'ready', ...evidence });
      })
      .catch((error: unknown) => {
        if (!controller.signal.aborted) setState({ phase: 'error', message: spatialDemoError(error) });
      });
    return () => controller.abort();
  }, [attempt]);

  function retry() {
    setState({ phase: 'loading' });
    setAttempt((current) => current + 1);
  }

  return (
    <div className="mx-auto max-w-screen-2xl space-y-5 sm:space-y-6">
      <header>
        <h1 className="flex items-center gap-2.5 text-2xl font-bold tracking-tight sm:text-3xl">
          <FlaskConical className="size-6 shrink-0 text-cyan-400" aria-hidden="true" /> Spatial Intelligence
        </h1>
        <p className="mt-1 text-sm text-slate-400">Hyperspectral patch classification with a 3D-CNN, a Vision Transformer and a hybrid model.</p>
      </header>
      <aside aria-label="Scientific limitation" className="sticky top-0 z-20 flex items-start gap-2 rounded-lg border border-amber-500/40 bg-[#211b16] p-3 text-xs leading-relaxed text-amber-100 shadow-md shadow-slate-950/70 sm:gap-3 sm:px-4 sm:text-sm">
        <ShieldAlert size={18} className="mt-0.5 shrink-0 text-amber-400" aria-hidden="true" />
        <p><strong>Synthetic experiment only.</strong> These results demonstrate spatial hyperspectral classification software and do not establish real crop disease accuracy, validated disease segmentation or a 21-day disease forecast.</p>
      </aside>
      {state.phase === 'loading' && <div role="status"><LoadingState message="Loading verified experiment evidence…" /></div>}
      {state.phase === 'error' && (
        <div className="space-y-3">
          <div role="alert"><ErrorBanner message={state.message} /></div>
          <EvidenceRetry onRetry={retry}>Retry evidence</EvidenceRetry>
        </div>
      )}
      {state.phase === 'ready' && (
        <>
          <ExperimentOverview evidence={state.evaluation} />
          <SpatialModelComparison evidence={state.evaluation} />
          <SpatialModelEvaluation evidence={state.evaluation} />
          <SpatialPatchMap map={state.map} architecture={state.evaluation.models.hybrid.architecture} />
        </>
      )}
      <ScientificScope limitations={state.phase === 'ready' ? state.evaluation.limitations : []} />
    </div>
  );
}
