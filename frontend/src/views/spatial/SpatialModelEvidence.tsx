import { useState } from 'react';
import {
  Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts';
import { Card } from '../../components/Card';
import {
  SPATIAL_MODEL_IDS, type SpatialClass, type SpatialDemoEvaluation, type SpatialEvaluatedMetrics, type SpatialModelId,
} from '../../types/spatialDemo';

const modelLabels = {
  cnn3d: 'Compact 3D-CNN',
  vit: 'Compact Vision Transformer',
  hybrid: 'Hybrid 3D-CNN + ViT',
} satisfies Record<SpatialModelId, string>;

export const classLabels = { simulated_normal: 'Simulated normal', simulated_stress: 'Simulated stress' } as const;

export function percent(value: number | null | undefined): string {
  return value == null ? 'Unavailable' : `${(value * 100).toFixed(2)}%`;
}

const metricColumns: { label: string; read: (metrics: SpatialEvaluatedMetrics) => number }[] = [
  { label: 'Accuracy', read: (metrics) => metrics.accuracy },
  { label: 'Balanced accuracy', read: (metrics) => metrics.balanced_accuracy },
  { label: 'Macro precision', read: (metrics) => metrics.precision_macro },
  { label: 'Macro recall', read: (metrics) => metrics.recall_macro },
  { label: 'Macro F1', read: (metrics) => metrics.f1_macro },
  { label: 'Simulated-stress recall', read: (metrics) => metrics.per_class.simulated_stress.recall },
];

const tick = { fill: '#94a3b8', fontSize: 11 };
const tooltipStyle = { background: '#151e2e', border: '1px solid #475569', borderRadius: 8, color: '#e2e8f0' };
const rateTick = (value: number) => `${Math.round(value * 100)}%`;
const cell = 'px-2 py-2.5 sm:px-3';
const dataRow = 'border-t border-slate-800 text-slate-200';
const chartPercent = (value: number) => percent(value);

export function SpatialModelComparison({ evidence }: { evidence: SpatialDemoEvaluation }) {
  const baseline = evidence.majority_baseline.metrics;
  const rows = [
    { label: 'Majority-class baseline', short: 'Majority', metrics: baseline, model: null },
    ...SPATIAL_MODEL_IDS.map((id) => ({
      label: modelLabels[id], short: { cnn3d: '3D-CNN', vit: 'ViT', hybrid: 'Hybrid' }[id],
      metrics: evidence.models[id].metrics, model: evidence.models[id],
    })),
  ];
  const chartData = rows.map(({ short, metrics }) => ({
    model: short, accuracy: metrics.accuracy, balanced: metrics.balanced_accuracy, macroF1: metrics.f1_macro,
  }));
  const vitMatchesBaseline = metricColumns.every(({ read }) => read(evidence.models.vit.metrics) === read(baseline));
  const vitAtOrBelowBaseline = metricColumns.every(({ read }) => read(evidence.models.vit.metrics) <= read(baseline));
  const hybridF1 = evidence.models.hybrid.metrics.f1_macro;
  const cnnF1 = evidence.models.cnn3d.metrics.f1_macro;

  return (
    <section aria-labelledby="spatial-comparison-heading" className="space-y-3">
      <h2 id="spatial-comparison-heading" className="text-xl font-semibold">Model comparison</h2>
      <Card className="space-y-4 sm:p-5">
        <div className="text-sm leading-relaxed text-slate-300">
          <p>{evidence.evaluation_methodology}</p>
          <ul className="mt-2 list-disc space-y-1 pl-5 text-cyan-200">
            {vitAtOrBelowBaseline && (
              <li>{vitMatchesBaseline
                ? 'The ViT matched the majority-class baseline across the reported test metrics.'
                : 'The ViT did not outperform the majority-class baseline on the reported test metrics.'}</li>
            )}
            {hybridF1 <= cnnF1 && (
              <li>{hybridF1 === cnnF1
                ? `The hybrid tied the 3D-CNN on macro F1 (${percent(cnnF1)}).`
                : `The hybrid scored lower on macro F1 than the 3D-CNN (${percent(hybridF1)} versus ${percent(cnnF1)}).`}</li>
            )}
          </ul>
        </div>
        <figure className="min-w-0">
          <figcaption className="mb-2 text-sm font-medium text-slate-200">Held-out patch scores</figcaption>
          <div className="h-60 overflow-hidden" aria-hidden="true">
            <ResponsiveContainer width="100%" height="100%" minWidth={0}>
              <BarChart data={chartData} margin={{ top: 8, right: 4, left: 0, bottom: 0 }}>
                <CartesianGrid stroke="#1e293b" vertical={false} />
                <XAxis dataKey="model" interval={0} tick={tick} tickLine={false} />
                <YAxis width={38} domain={[0, 1]} tickFormatter={rateTick} tick={tick} tickLine={false} />
                <Tooltip formatter={chartPercent} contentStyle={tooltipStyle} cursor={{ fill: '#1e293b' }} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Bar dataKey="accuracy" name="Accuracy" fill="#22d3ee" radius={[3, 3, 0, 0]} maxBarSize={36} isAnimationActive={false} />
                <Bar dataKey="balanced" name="Balanced accuracy" fill="#34d399" radius={[3, 3, 0, 0]} maxBarSize={36} isAnimationActive={false} />
                <Bar dataKey="macroF1" name="Macro F1" fill="#c4b5fd" radius={[3, 3, 0, 0]} maxBarSize={36} isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </figure>
        <div role="region" aria-label="Scrollable model comparison table" tabIndex={0} className="overflow-x-auto rounded-md focus-visible:outline focus-visible:outline-2 focus-visible:outline-cyan-400">
          <table className="w-full min-w-[730px] text-left text-xs tabular-nums">
            <caption className="sr-only">Held-out test metrics and training details by model</caption>
            <thead className="bg-slate-800/70 text-slate-300">
              <tr>
                <th scope="col" className={cell}>Model</th>
                {metricColumns.map(({ label }) => <th key={label} scope="col" className={cell}>{label}</th>)}
                <th scope="col" className={cell}>Parameters</th>
                <th scope="col" className={cell}>Selected epoch</th>
                <th scope="col" className={cell}>Training time</th>
              </tr>
            </thead>
            <tbody>
              {rows.map(({ label, metrics, model }) => (
                <tr key={label} className={dataRow}>
                  <th scope="row" className={`${cell} font-medium`}>{label}</th>
                  {metricColumns.map(({ label, read }) => <td key={label} className={cell}>{percent(read(metrics))}</td>)}
                  <td className={cell}>{model?.parameter_count.toLocaleString() ?? 'Unavailable'}</td>
                  <td className={cell}>{model?.selected_epoch ?? 'Unavailable'}</td>
                  <td className={cell}>{model ? `${model.training_seconds.toFixed(2)} s` : 'Unavailable'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </section>
  );
}

function PerClassEvaluation({ metrics, order }: { metrics: SpatialEvaluatedMetrics; order: SpatialClass[] }) {
  return (
    <div className="grid min-w-0 gap-3 xl:grid-cols-[0.85fr_1.15fr]">
      <Card className="min-w-0">
        <h3 className="font-semibold text-slate-100">Confusion matrix</h3>
        <p className="mt-1 text-xs text-slate-400">Actual classes are rows. Predicted classes are columns.</p>
        <table className="mt-3 w-full text-left text-xs tabular-nums">
          <caption className="sr-only">Confusion matrix of held-out synthetic patches</caption>
          <thead className="text-slate-300">
            <tr><td />{order.map((name) => <th key={name} scope="col" className={cell}>{classLabels[name]}</th>)}</tr>
          </thead>
          <tbody>
            {order.map((name, row) => (
              <tr key={name} className={dataRow}>
                <th scope="row" className={cell}>{classLabels[name]}</th>
                {order.map((predicted, col) => (
                  <td key={predicted} className={`${cell} ${row === col ? 'bg-cyan-500/10 text-cyan-200' : ''}`}>
                    {metrics.confusion_matrix[row][col]}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </Card>
      <Card className="min-w-0">
        <h3 className="font-semibold text-slate-100">Per-class metrics</h3>
        <div role="region" aria-label="Scrollable per-class metrics table" tabIndex={0} className="mt-2 overflow-x-auto rounded-md focus-visible:outline focus-visible:outline-2 focus-visible:outline-cyan-400">
          <table className="w-full min-w-[335px] text-left text-xs tabular-nums">
            <caption className="sr-only">Per-class metrics and predicted patch counts</caption>
            <thead className="text-slate-300">
              <tr>{['Class', 'Precision', 'Recall', 'F1', 'Support', 'Predicted'].map((item) => <th key={item} className={cell} scope="col">{item}</th>)}</tr>
            </thead>
            <tbody>
              {order.map((name) => {
                const row = metrics.per_class[name];
                return (
                  <tr key={name} className={dataRow}>
                    <th scope="row" className={cell}>{classLabels[name]}</th>
                    <td className={cell}>{percent(row.precision)}</td>
                    <td className={cell}>{percent(row.recall)}</td>
                    <td className={cell}>{percent(row.f1)}</td>
                    <td className={cell}>{row.support}</td>
                    <td className={cell}>{metrics.predicted_class_counts[name]}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}

function TrainingHistory({ model }: { model: SpatialDemoEvaluation['models'][SpatialModelId] }) {
  const { history, selected_epoch: selectedEpoch } = model;
  return (
    <Card className="min-w-0">
      <h3 className="font-semibold text-slate-100">Training history</h3>
      {!history.length ? <p className="mt-2 text-sm text-slate-400">Training curves unavailable.</p> : (
        <>
          <p className="mt-1 text-xs text-slate-400">The dashed line marks the selected checkpoint at epoch {selectedEpoch}. Horizontal axes show epoch number.</p>
          <div className="mt-3 grid gap-3 lg:grid-cols-2">
            {(['loss', 'f1'] as const).map((kind) => (
              <figure key={kind} className="min-w-0">
                <figcaption className="text-sm text-slate-200">{kind === 'loss' ? 'Training and validation loss' : 'Validation macro F1'}</figcaption>
                <div className="h-48 overflow-hidden" aria-hidden="true">
                  <ResponsiveContainer width="100%" height="100%" minWidth={0}>
                    <LineChart data={history} margin={{ top: 8, right: 10, left: 0, bottom: 0 }}>
                      <CartesianGrid stroke="#1e293b" vertical={false} />
                      <XAxis dataKey="epoch" tick={tick} tickLine={false} />
                      <YAxis width={40} tick={tick} tickLine={false} domain={kind === 'f1' ? [0, 1] : [0, 'auto']}
                        tickFormatter={kind === 'f1' ? rateTick : undefined} />
                      <Tooltip contentStyle={tooltipStyle} labelFormatter={(epoch) => `Epoch ${epoch}`}
                        formatter={kind === 'f1' ? chartPercent : (value: number) => value.toFixed(4)} />
                      <ReferenceLine x={selectedEpoch} stroke="#fbbf24" strokeWidth={2} strokeDasharray="4 4" />
                      {kind === 'loss' ? (
                        <>
                          <Line dataKey="train_loss" name="Training" stroke="#22d3ee" strokeWidth={2} dot={false} isAnimationActive={false} />
                          <Line dataKey="validation_loss" name="Validation" stroke="#c4b5fd" strokeWidth={2} dot={false} isAnimationActive={false} />
                          <Legend wrapperStyle={{ fontSize: 12 }} />
                        </>
                      ) : <Line dataKey="validation_f1_macro" name="Validation macro F1" stroke="#34d399" strokeWidth={2} dot={false} isAnimationActive={false} />}
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </figure>
            ))}
          </div>
          <details className="mt-3 border-t border-slate-800 pt-3 text-xs text-slate-300">
            <summary className="cursor-pointer rounded-sm font-medium focus-visible:outline focus-visible:outline-cyan-400">View epoch data</summary>
            <div role="region" aria-label="Scrollable epoch data table" tabIndex={0} className="mt-2 overflow-x-auto rounded-md focus-visible:outline focus-visible:outline-cyan-400">
              <table className="w-full min-w-[295px] text-left tabular-nums">
                <caption className="sr-only">Training history by epoch</caption>
                <thead><tr>{['Epoch', 'Training loss', 'Validation loss', 'Validation macro F1'].map((col) => <th key={col} className={cell} scope="col">{col}</th>)}</tr></thead>
                <tbody>
                  {history.map((row) => (
                    <tr key={row.epoch} className={dataRow}>
                      <th scope="row" className={cell}>{row.epoch}{row.epoch === selectedEpoch && ' (selected)'}</th>
                      <td className={cell}>{row.train_loss.toFixed(4)}</td>
                      <td className={cell}>{row.validation_loss.toFixed(4)}</td>
                      <td className={cell}>{percent(row.validation_f1_macro)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </details>
        </>
      )}
    </Card>
  );
}

export function SpatialModelEvaluation({ evidence }: { evidence: SpatialDemoEvaluation }) {
  const [id, setId] = useState<SpatialModelId>('cnn3d');
  const model = evidence.models[id];
  const order = [evidence.class_mapping['0'], evidence.class_mapping['1']];
  return (
    <section aria-labelledby="spatial-evaluation-heading" className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 id="spatial-evaluation-heading" className="text-xl font-semibold">Model evaluation</h2>
        <label className="flex min-w-0 flex-wrap items-center gap-2 text-sm text-slate-300">
          Architecture
          <select value={id} onChange={(event) => {
            const selected = SPATIAL_MODEL_IDS.find((option) => option === event.target.value);
            if (selected) setId(selected);
          }} className="max-w-full rounded-md border border-slate-700 bg-slate-900 px-2 py-2 text-slate-100 focus-visible:outline focus-visible:outline-cyan-400">
            {SPATIAL_MODEL_IDS.map((option) => <option key={option} value={option}>{modelLabels[option]}</option>)}
          </select>
        </label>
      </div>
      <Card>
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h3 className="font-semibold text-slate-100">{modelLabels[id]}</h3>
          <p className="break-all font-mono text-xs text-slate-400">{model.architecture}</p>
        </div>
        <dl className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-3 xl:grid-cols-6">
          {metricColumns.map(({ label, read }) => (
            <div key={label} className="rounded-md border border-slate-800 bg-slate-950/60 p-2.5">
              <dt className="text-xs text-slate-400">{label}</dt>
              <dd className="mt-1 font-mono text-base font-semibold text-cyan-200">{percent(read(model.metrics))}</dd>
            </div>
          ))}
        </dl>
        <p className="mt-3 text-xs text-slate-300">
          Selected epoch {model.selected_epoch} · Checkpoint validation macro F1 {percent(model.selected_validation_f1_macro)} · Test loss {model.test_loss.toFixed(4)}
        </p>
      </Card>
      <PerClassEvaluation metrics={model.metrics} order={order} />
      <TrainingHistory model={model} />
    </section>
  );
}
