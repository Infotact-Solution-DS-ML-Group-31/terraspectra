import React, { useEffect, useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../api/client';
import type { ModelEntry, ModelEvaluation, ModelMetrics, ModelStatus } from '../types/api';

const selectionKey = (model: ModelEntry) => `${model.model_id}::${model.model_version ?? ''}`;
type ScalarMetric = Exclude<keyof NonNullable<ModelEvaluation['metrics']>, 'per_class'>;
const metricLabels: Array<[ScalarMetric, string]> = [
  ['accuracy', 'Accuracy'],
  ['balanced_accuracy', 'Balanced accuracy'],
  ['precision', 'Precision'],
  ['recall', 'Recall'],
  ['f1', 'F1 score'],
  ['macro_precision', 'Macro precision'],
  ['macro_recall', 'Macro recall'],
  ['macro_f1', 'Macro F1'],
  ['roc_auc', 'ROC-AUC'],
];

function MetricValue({ value }: { value: number | null | undefined }) {
  return <>{typeof value === 'number' ? `${(value * 100).toFixed(2)}%` : 'Not evaluated'}</>;
}

function ConfusionMatrixTable({
  matrix,
  labels,
  title,
  subtitle,
}: {
  matrix: number[][];
  labels: string[];
  title: string;
  subtitle?: string;
}) {
  const total = matrix.reduce((acc, row) => acc + row.reduce((rAcc, v) => rAcc + v, 0), 0);
  return (
    <div className="mt-4 overflow-x-auto">
      <div className="mb-2 flex flex-wrap items-baseline justify-between gap-2">
        <h4 className="text-sm text-slate-300">{title}</h4>
        <span className="text-xs text-slate-500">
          {subtitle ? `${subtitle} · ` : ''}{total} predictions
        </span>
      </div>
      <table className="text-center text-xs">
        <thead>
          <tr>
            <th className="p-2 text-slate-500">Actual / predicted</th>
            {labels.map((label) => (
              <th key={label} className="p-2 text-slate-400">{label}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, i) => (
            <tr key={labels[i] ?? i}>
              <th className="p-2 text-left text-slate-400">{labels[i] ?? i}</th>
              {row.map((count, j) => (
                <td
                  key={j}
                  className="min-w-16 rounded border border-slate-900 p-2 text-slate-100"
                  style={{
                    backgroundColor: `rgba(14, 165, 233, ${
                      Math.max(...row, 1) ? 0.08 + (0.6 * count) / Math.max(...row, 1) : 0.08
                    })`,
                  }}
                >
                  {count}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function PerClassTable({ perClass, title }: { perClass: Record<string, Record<string, number | null>>; title: string }) {
  if (!Object.keys(perClass).length) return null;
  return (
    <div className="mt-4 overflow-x-auto">
      <h4 className="mb-2 text-sm text-slate-300">{title}</h4>
      <table className="w-full text-left text-xs">
        <thead className="text-slate-500">
          <tr>
            <th className="p-2">Class</th>
            <th className="p-2">Precision</th>
            <th className="p-2">Recall</th>
            <th className="p-2">F1</th>
          </tr>
        </thead>
        <tbody>
          {Object.entries(perClass).map(([name, values]) => (
            <tr key={name} className="border-t border-slate-800 text-slate-300">
              <td className="p-2">{name}</td>
              <td className="p-2"><MetricValue value={values.precision} /></td>
              <td className="p-2"><MetricValue value={values.recall} /></td>
              <td className="p-2"><MetricValue value={values.f1} /></td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function SeedMacroF1Tooltip({
  active,
  payload,
  label,
}: {
  active?: boolean;
  payload?: Array<{ value?: number }>;
  label?: string | number;
}) {
  if (!active || !payload?.length) return null;
  return (
    <div className="rounded-md border border-slate-700 bg-slate-900 px-3 py-2 text-xs shadow-lg">
      <p className="font-mono text-slate-300">Seed {label}</p>
      <p className="font-mono text-cyan-300">Macro F1: {Number(payload[0].value ?? 0).toFixed(2)}%</p>
    </div>
  );
}

function CurveChart({ curves }: { curves: Record<string, number[]> }) {
  const series = Object.entries(curves).filter(([, values]) => values.length > 1);
  if (!series.length) return null;
  return (
    <div className="rounded-lg border border-slate-800 bg-slate-950/50 p-4">
      <h3 className="text-sm font-medium text-slate-200">Recorded training curves</h3>
      <div className="mt-3 space-y-3">
        {series.map(([name, values]) => {
          const low = Math.min(...values);
          const high = Math.max(...values);
          const spread = high - low || 1;
          const points = values.map((value, index) => {
            const x = (index / (values.length - 1)) * 100;
            const y = 34 - ((value - low) / spread) * 28;
            return `${x},${y}`;
          }).join(' ');
          return (
            <div key={name} className="grid grid-cols-[7rem_1fr] items-center gap-3">
              <span className="truncate text-xs text-slate-400">{name}</span>
              <svg viewBox="0 0 100 40" className="h-10 w-full" role="img" aria-label={`${name} recorded curve`}>
                <polyline points={points} fill="none" stroke="#38bdf8" strokeWidth="2" vectorEffect="non-scaling-stroke" />
              </svg>
            </div>
          );
        })}
      </div>
      <p className="mt-2 text-[11px] text-slate-500">Values shown are recorded artifact evidence, not recomputed.</p>
    </div>
  );
}

export const ModelExplorerView: React.FC = () => {
  const [models, setModels] = useState<ModelEntry[]>([]);
  const [status, setStatus] = useState<ModelStatus | null>(null);
  const [selectedKey, setSelectedKey] = useState('');
  const [loadedEvaluation, setEvaluation] = useState<ModelEvaluation | null>(null);
  const [selectedSeed, setSelectedSeed] = useState<number>(42);
  const [loading, setLoading] = useState(true);
  const [detailLoading, setDetailLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [detailError, setDetailError] = useState<string | null>(null);
  const [familyFilter, setFamilyFilter] = useState('all');
  const [trainingFilter, setTrainingFilter] = useState('all');
  const [validationFilter, setValidationFilter] = useState('all');

  useEffect(() => {
    let active = true;
    Promise.all([api.listModels(), api.getModelStatus()])
      .then(([registry, registryStatus]) => {
        if (!active) return;
        setModels(registry);
        setStatus(registryStatus);
        setSelectedKey((current) => current || (registry[0] ? selectionKey(registry[0]) : ''));
      })
      .catch((caught: unknown) => {
        if (active) setError(caught instanceof Error ? caught.message : 'Could not load models');
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => { active = false; };
  }, []);

  const families = useMemo(
    () => [...new Set(models.map((model) => model.model_family ?? model.architecture_type))].sort(),
    [models],
  );
  const filteredModels = useMemo(() => models.filter((model) => {
    const family = model.model_family ?? model.architecture_type;
    const familyMatch = familyFilter === 'all' || family === familyFilter;
    const trainingMatch = trainingFilter === 'all' || model.training_status === trainingFilter;
    const validationMatch = validationFilter === 'all' || model.validation_status === validationFilter;
    return familyMatch && trainingMatch && validationMatch;
  }), [familyFilter, models, trainingFilter, validationFilter]);
  const selectedModel = models.find((model) => selectionKey(model) === selectedKey) ?? null;

  useEffect(() => {
    if (!filteredModels.some((model) => selectionKey(model) === selectedKey)) {
      setSelectedKey(filteredModels[0] ? selectionKey(filteredModels[0]) : '');
    }
  }, [filteredModels, selectedKey]);

  useEffect(() => {
    if (!selectedModel) {
      setEvaluation(null);
      setSelectedSeed(42);
      return;
    }
    let active = true;
    setEvaluation(null);
    setSelectedSeed(42);
    setDetailLoading(true);
    setDetailError(null);
    api.getModelEvaluation(selectedModel.model_id, selectedModel.model_version ?? undefined)
      .then((result) => {
        if (!active) return;
        setEvaluation(result);
        const seeds = result.evaluation_seeds ?? [];
        if (seeds.length > 0) {
          setSelectedSeed(seeds.includes(42) ? 42 : seeds[0]);
        }
      })
      .catch((caught: unknown) => {
        if (active) {
          setEvaluation(null);
          setDetailError(caught instanceof Error ? caught.message : 'Could not load evaluation evidence');
        }
      })
      .finally(() => { if (active) setDetailLoading(false); });
    return () => { active = false; };
  }, [selectedModel?.model_id, selectedModel?.model_version]);

  const evaluation =
  selectedModel &&
  loadedEvaluation &&
  loadedEvaluation.model_id === selectedModel.model_id &&
  loadedEvaluation.model_version === selectedModel.model_version
    ? loadedEvaluation
    : null;

const metrics = evaluation?.metrics;
  const isRepeatedSeed =
    evaluation?.aggregation_method === 'mean_seed_pooled_metrics' &&
    Boolean(evaluation.evaluation_seeds?.length);
  const activeSeedKey = String(selectedSeed);
  const activeSeedMetrics: ModelMetrics | null =
    isRepeatedSeed && evaluation?.seed_metrics ? (evaluation.seed_metrics[activeSeedKey] ?? null) : null;
  const activeSeedMatrix: number[][] | null =
    isRepeatedSeed && evaluation?.seed_confusion_matrices
      ? (evaluation.seed_confusion_matrices[activeSeedKey] ?? null)
      : null;
  const seedChartData = useMemo(() => {
    if (!isRepeatedSeed || !evaluation?.evaluation_seeds || !evaluation.seed_metrics) return [];
    return evaluation.evaluation_seeds.map((seed) => ({
      seed: String(seed),
      macroF1Pct: Number((((evaluation.seed_metrics?.[String(seed)]?.macro_f1 ?? 0) * 100)).toFixed(2)),
    }));
  }, [evaluation, isRepeatedSeed]);

  return (
    <section className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold text-slate-100">Model Explorer</h1>
        <p className="mt-1 text-sm text-slate-400">
          Inspect registered architectures, trusted artifacts, provenance and recorded evaluation evidence.
          Synthetic and unvalidated models cannot run public disease inference.
        </p>
      </div>

      {error && <div role="alert" className="rounded-md border border-red-800 bg-red-950/40 p-3 text-sm text-red-300">Model registry unavailable: {error}</div>}
      {loading && <div className="rounded-lg border border-slate-800 bg-slate-900 p-5 text-sm text-slate-400">Loading model registry…</div>}

      {!loading && !error && status && (
        <div className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-6">
          {[
            ['Model families', status.model_family_count],
            ['Real trained', status.trained_model_count],
            ['Real evaluated', status.evaluated_model_count],
            ['Eligible real models', status.eligible_trained_model_count],
            ['Synthetic', status.synthetic_model_count],
            ['Unavailable artifacts', status.unavailable_model_count],
            ['Invalid manifests', status.invalid_manifest_count],
          ].map(([label, value]) => (
            <div key={label} className="rounded-lg border border-slate-800 bg-slate-900 p-3">
              <p className="text-xs text-slate-500">{label}</p>
              <p className="mt-1 text-xl font-semibold text-slate-100">{value}</p>
            </div>
          ))}
        </div>
      )}

      {!loading && !error && models.length === 0 && (
        <div className="rounded-lg border border-slate-800 bg-slate-900 p-6 text-sm text-slate-400">
          No models or model manifests are registered.
        </div>
      )}

      {!loading && !error && models.length > 0 && (
        <div className="grid gap-5 xl:grid-cols-[minmax(18rem,0.8fr)_minmax(0,1.8fr)]">
          <div className="space-y-3">
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
              <label className="text-xs text-slate-400">
                Model family
                <select value={familyFilter} onChange={(event) => setFamilyFilter(event.target.value)} className="mt-1 w-full rounded border border-slate-700 bg-slate-900 p-2 text-sm text-slate-200">
                  <option value="all">All families</option>
                  {families.map((family) => <option key={family} value={family}>{family}</option>)}
                </select>
              </label>
              <label className="text-xs text-slate-400">
                Training status
                <select value={trainingFilter} onChange={(event) => setTrainingFilter(event.target.value)} className="mt-1 w-full rounded border border-slate-700 bg-slate-900 p-2 text-sm text-slate-200">
                  <option value="all">All training statuses</option>
                  {[...new Set(models.map((model) => model.training_status))].sort().map((value) => <option key={value} value={value}>{value.replace(/_/g, ' ')}</option>)}
                </select>
              </label>
              <label className="text-xs text-slate-400">
                Validation status
                <select value={validationFilter} onChange={(event) => setValidationFilter(event.target.value)} className="mt-1 w-full rounded border border-slate-700 bg-slate-900 p-2 text-sm text-slate-200">
                  <option value="all">All validation statuses</option>
                  {[...new Set(models.map((model) => model.validation_status))].sort().map((value) => <option key={value} value={value}>{value.replace(/_/g, ' ')}</option>)}
                </select>
              </label>
            </div>
            <div className="space-y-2" aria-label="Registered models">
              {filteredModels.map((model) => (
                <button
                  type="button"
                  key={selectionKey(model)}
                  onClick={() => setSelectedKey(selectionKey(model))}
                  className={`w-full rounded-lg border p-3 text-left transition ${selectedKey === selectionKey(model) ? 'border-sky-600 bg-sky-950/30' : 'border-slate-800 bg-slate-900 hover:border-slate-600'}`}
                >
                  <span className="flex items-start justify-between gap-2">
                    <span className="font-medium text-slate-100">{model.display_name}</span>
                    <span className="rounded-full bg-slate-800 px-2 py-1 text-[10px] text-slate-300">{model.availability_status.replace(/_/g, ' ')}</span>
                  </span>
                  <span className="mt-2 block text-xs text-slate-500">
                    {model.model_family ?? model.architecture_type}
                    {model.model_version ? ` · v${model.model_version}` : ''}
                    {' · '}                    {model.training_status.replace(/_/g, ' ')}
                  </span>
                </button>
              ))}
              {filteredModels.length === 0 && <p className="rounded-lg border border-slate-800 p-4 text-sm text-slate-500">No models match these filters.</p>}
            </div>
          </div>

          {selectedModel && (
            <div className="space-y-4">
              <article className="rounded-lg border border-slate-800 bg-slate-900 p-5">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <h2 className="text-lg font-semibold text-slate-100">{selectedModel.display_name}</h2>
                    <p className="mt-1 text-xs text-slate-400">
                      {selectedModel.model_id}{selectedModel.model_version ? ` · version ${selectedModel.model_version}` : ''}
                    </p>
                  </div>
                  <span className="rounded-full border border-amber-800 px-3 py-1 text-xs text-amber-300">
                    Public inference: unavailable
                  </span>
                </div>

                <div className="mt-4 grid gap-4 md:grid-cols-2">
                  <section>
                    <h3 className="text-sm font-medium text-slate-200">Architecture and inputs</h3>
                    <dl className="mt-2 space-y-2 text-xs">
                      <div className="flex justify-between gap-3"><dt className="text-slate-500">Architecture</dt><dd className="text-right text-slate-300">{selectedModel.architecture_type}</dd></div>
                      {selectedModel.parameter_count !== null && <div className="flex justify-between gap-3"><dt className="text-slate-500">Parameters</dt><dd className="text-slate-300">{selectedModel.parameter_count.toLocaleString()}</dd></div>}
                      <div className="flex justify-between gap-3"><dt className="text-slate-500">Input dimensions</dt><dd className="text-right text-slate-300">{(selectedModel.input_dimensions ?? selectedModel.expected_spectral_dimensions)?.join(' × ') ?? 'Not specified'}</dd></div>
                      <div className="flex justify-between gap-3"><dt className="text-slate-500">Spectral bands</dt><dd className="text-slate-300">{selectedModel.required_spectral_bands ?? 'Not specified'}</dd></div>
                      <div className="flex justify-between gap-3"><dt className="text-slate-500">Verified wavelengths</dt><dd className="text-slate-300">{selectedModel.verified_wavelengths_required === null || selectedModel.verified_wavelengths_required === undefined ? 'Not specified' : selectedModel.verified_wavelengths_required ? 'Required' : 'Not required'}</dd></div>
                      <div className="flex justify-between gap-3"><dt className="text-slate-500">Measurement units</dt><dd className="text-right text-slate-300">{selectedModel.measurement_units ?? 'Unavailable'}</dd></div>
                      <div className="flex justify-between gap-3"><dt className="text-slate-500">Calibration</dt><dd className="text-right text-slate-300">{selectedModel.calibration_requirements?.join(', ') ?? 'Unavailable'}</dd></div>
                      <div className="flex justify-between gap-3"><dt className="text-slate-500">Preprocessing</dt><dd className="text-right text-slate-300">{selectedModel.required_preprocessing.join(', ') || 'Not specified'}</dd></div>
                    </dl>
                    <pre className="mt-3 max-h-40 overflow-auto rounded bg-slate-950 p-3 text-[11px] text-slate-400">{JSON.stringify(selectedModel.architecture_config, null, 2)}</pre>
                    <p className="mt-2 text-xs text-slate-500">Framework: {selectedModel.framework ?? 'Unavailable'}{selectedModel.framework_version ? ` ${selectedModel.framework_version}` : ''}</p>
                  </section>

                  <section>
                    <h3 className="text-sm font-medium text-slate-200">Training provenance and artifact</h3>
                    <dl className="mt-2 space-y-2 text-xs">
                      <div className="flex justify-between gap-3"><dt className="text-slate-500">Dataset</dt><dd className="text-right text-slate-300">{selectedModel.training_dataset_id ?? 'Unavailable'}</dd></div>
                      <div className="flex justify-between gap-3"><dt className="text-slate-500">Provenance</dt><dd className="text-right text-slate-300">{selectedModel.dataset_provenance ?? 'Unavailable'}</dd></div>
                      <div className="flex justify-between gap-3"><dt className="text-slate-500">Artifact</dt><dd className="text-slate-300">{selectedModel.artifact_availability}</dd></div>
                      <div className="flex justify-between gap-3"><dt className="text-slate-500">Checksum</dt><dd className="text-slate-300">{selectedModel.artifact_checksum_status}</dd></div>
                      {selectedModel.artifact_checksum_sha256 && <div className="break-all text-[10px] text-slate-500">SHA-256: {selectedModel.artifact_checksum_sha256}</div>}
                      <div className="flex justify-between gap-3"><dt className="text-slate-500">Validation</dt><dd className="text-slate-300">{selectedModel.validation_status.replace(/_/g, ' ')}</dd></div>
                      <div className="flex justify-between gap-3"><dt className="text-slate-500">Classes</dt><dd className="text-right text-slate-300">{selectedModel.disease_classes?.join(', ') ?? 'Unavailable'}</dd></div>
                      <div className="flex justify-between gap-3"><dt className="text-slate-500">Training samples</dt><dd className="text-slate-300">{selectedModel.training_sample_count ?? 'Unavailable'}</dd></div>
                      <div className="flex justify-between gap-3"><dt className="text-slate-500">Evaluation protocol</dt><dd className="text-right text-slate-300">{selectedModel.evaluation_protocol ?? 'Unavailable'}</dd></div>
                      <div className="flex justify-between gap-3"><dt className="text-slate-500">Biological group counts</dt><dd className="text-right text-slate-300">{selectedModel.biological_group_counts ? JSON.stringify(selectedModel.biological_group_counts) : 'Unavailable'}</dd></div>
                    </dl>
                    <pre className="mt-3 max-h-40 overflow-auto rounded bg-slate-950 p-3 text-[11px] text-slate-400">{JSON.stringify(selectedModel.preprocessing_config, null, 2)}</pre>
                  </section>
                </div>
              </article>

              <article className="rounded-lg border border-slate-800 bg-slate-900 p-5">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <h3 className="font-medium text-slate-100">
                    {isRepeatedSeed ? 'Repeated-seed evaluation evidence' : 'Evaluation evidence'}
                  </h3>
                  {evaluation?.evaluation_sample_count != null && (
                    <span className="text-xs text-slate-500">
                      {evaluation.evaluation_sample_count} unique specimens ·{' '}
                      {isRepeatedSeed && evaluation.evaluation_seed_count
                        ? `${evaluation.evaluation_seed_count} seeds · ${evaluation.evaluation_prediction_count ?? ''} repeated predictions · `
                        : ''}
                      {evaluation.independent_biological_group_count ?? 'Unknown'} independent biological groups
                    </span>
                  )}
                </div>
                {detailLoading && <p className="mt-3 text-sm text-slate-400">Loading evaluation…</p>}
                {detailError && <p role="alert" className="mt-3 text-sm text-red-300">Evaluation unavailable: {detailError}</p>}
                {!detailLoading && !detailError && (
                  <>
                    {evaluation && (
                      <p className="mt-2 text-xs text-slate-500">
                        Dataset: {evaluation.dataset_id ?? 'Unavailable'} · Domain: {evaluation.dataset_domain ?? 'Unavailable'} · Protocol: {evaluation.protocol ?? 'Unavailable'}
                        {isRepeatedSeed ? ` · Aggregation: ${evaluation.aggregation_method}` : ''}
                      </p>
                    )}
                    {!metrics && <p className="mt-3 rounded bg-slate-950 p-3 text-sm text-slate-400">{evaluation?.reason ?? 'Not evaluated'}</p>}
                    {metrics && evaluation?.synthetic_metrics_are_not_reported && (
                      <p className="mt-3 rounded border border-violet-900 bg-violet-950/30 p-3 text-xs text-violet-200">
                        Synthetic fixture metrics — software/UI verification only; not agricultural performance evidence.
                      </p>
                    )}
                    {isRepeatedSeed && (
                      <div className="mt-3 rounded border border-amber-800/70 bg-amber-950/25 p-3 text-xs text-amber-200">
{evaluation?.evaluation_sample_count ?? 'Unknown'} unique candidate specimens evaluated across{' '}
{evaluation?.evaluation_seed_count ?? 'Unknown'} random seeds, producing{' '}
{evaluation?.evaluation_prediction_count ?? 'Unknown'} repeated predictions.
Repeated predictions do not represent independent biological samples.                      </div>
                    )}
                    {isRepeatedSeed && (
                      <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-4">
                        <div className="rounded bg-slate-950 p-3">
                          <p className="text-[11px] text-slate-500">Unique specimens</p>
                          <p className="mt-1 text-sm font-medium text-slate-200">{evaluation?.evaluation_sample_count ?? 'Unavailable'}</p>
                        </div>
                        <div className="rounded bg-slate-950 p-3">
                          <p className="text-[11px] text-slate-500">Evaluation seeds</p>
                          <p className="mt-1 text-sm font-medium text-slate-200">{evaluation?.evaluation_seed_count ?? 'Unavailable'}</p>
                        </div>
                        <div className="rounded bg-slate-950 p-3">
                          <p className="text-[11px] text-slate-500">Repeated predictions</p>
                          <p className="mt-1 text-sm font-medium text-slate-200">{evaluation?.evaluation_prediction_count ?? 'Unavailable'}</p>
                        </div>
                        <div className="rounded bg-slate-950 p-3">
                          <p className="text-[11px] text-slate-500">Seed Macro F1 SD</p>
                          <p className="mt-1 text-sm font-medium text-amber-300">
                            {typeof evaluation?.seed_macro_f1_std === 'number'
                              ? `± ${(evaluation.seed_macro_f1_std * 100).toFixed(2)} pp`
                              : 'Unavailable'}
                          </p>
                        </div>
                      </div>
                    )}
                    <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-3">
                      {metricLabels.map(([key, label]) => (
                        <div key={key} className="rounded bg-slate-950 p-3">
                          <p className="text-[11px] text-slate-500">
{isRepeatedSeed
  ? `Mean ${label.toLowerCase()} (${evaluation?.evaluation_seed_count ?? 'Unknown'} seeds)`
  : label}                          </p>
                          <p className="mt-1 text-sm font-medium text-slate-200"><MetricValue value={metrics?.[key]} /></p>
                        </div>
                      ))}
                    </div>
                    {metrics?.per_class && (
                      <PerClassTable
                        perClass={metrics.per_class}
                        title={isRepeatedSeed ? 'Mean per-class metrics across seeds' : 'Per-class metrics'}
                      />
                    )}
                    {evaluation?.confusion_matrix && evaluation.confusion_matrix_labels && (
                      <ConfusionMatrixTable
                        matrix={evaluation.confusion_matrix}
                        labels={evaluation.confusion_matrix_labels}
                        title="Confusion matrix · actual rows, predicted columns"
                      />
                    )}

                    {isRepeatedSeed && evaluation?.evaluation_seeds && (
                      <div className="mt-5 space-y-4 border-t border-slate-800 pt-4">
                        <div className="flex flex-wrap items-center justify-between gap-3">
                          <div>
                            <h4 className="text-sm font-medium text-slate-200">Per-seed evaluation analysis</h4>
                            <p className="text-xs text-slate-500">
                              Inspect individual predefined random seeds (default seed 42).
                            </p>
                          </div>
                          <div className="flex flex-wrap gap-2" role="group" aria-label="Evaluation seed selector">
                            {evaluation.evaluation_seeds.map((seed) => {
                              const active = selectedSeed === seed;
                              return (
                                <button
                                  key={seed}
                                  type="button"
                                  aria-pressed={active}
                                  onClick={() => setSelectedSeed(seed)}
                                  className={`rounded-md border px-3 py-1.5 text-xs font-medium transition focus:outline-none focus:ring-2 focus:ring-cyan-500 ${
                                    active
                                      ? 'border-cyan-500 bg-cyan-950/50 text-cyan-200'
                                      : 'border-slate-700 bg-slate-950 text-slate-300 hover:border-slate-500'
                                  }`}
                                >
                                  Seed {seed}
                                </button>
                              );
                            })}
                          </div>
                        </div>

                        {seedChartData.length > 0 && (
                          <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-4">
                            <h5 className="mb-2 text-xs font-medium text-slate-300">
                              Macro F1 (%) across predefined seeds
                            </h5>
                            <div className="h-44 w-full">
                              <ResponsiveContainer width="100%" height="100%">
                                <BarChart data={seedChartData} margin={{ top: 8, right: 16, left: 0, bottom: 4 }}>
                                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                                  <XAxis dataKey="seed" stroke="#94a3b8" tick={{ fontSize: 12 }} />
                                  <YAxis domain={[0, 100]} stroke="#94a3b8" tick={{ fontSize: 11 }} unit="%" />
                                  <Tooltip content={<SeedMacroF1Tooltip />} />
                                  <Bar dataKey="macroF1Pct" name="Macro F1 (%)" fill="#22d3ee" radius={[4, 4, 0, 0]} />
                                </BarChart>
                              </ResponsiveContainer>
                            </div>
                          </div>
                        )}

                        {activeSeedMetrics && (
                          <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-5">
                            {(
                              [
                                ['accuracy', 'Accuracy'],
                                ['balanced_accuracy', 'Balanced accuracy'],
                                ['macro_precision', 'Macro precision'],
                                ['macro_recall', 'Macro recall'],
                                ['macro_f1', 'Macro F1'],
                              ] as Array<[ScalarMetric, string]>
                            ).map(([key, label]) => (
                              <div key={key} className="rounded bg-slate-950 p-3">
                                <p className="text-[11px] text-slate-500">Seed {selectedSeed} · {label}</p>
                                <p className="mt-1 text-sm font-medium text-slate-200">
                                  <MetricValue value={activeSeedMetrics[key]} />
                                </p>
                              </div>
                            ))}
                          </div>
                        )}

                        {activeSeedMatrix && evaluation.confusion_matrix_labels && (
                          <ConfusionMatrixTable
                            matrix={activeSeedMatrix}
                            labels={evaluation.confusion_matrix_labels}
                            title={`Seed ${selectedSeed} confusion matrix · actual rows, predicted columns`}
                            subtitle={`Seed ${selectedSeed}`}
                          />
                        )}

                        {activeSeedMetrics?.per_class && (
                          <PerClassTable
                            perClass={activeSeedMetrics.per_class}
                            title={`Seed ${selectedSeed} per-class metrics`}
                          />
                        )}
                      </div>
                    )}

                    {evaluation?.training_curves && <div className="mt-4"><CurveChart curves={evaluation.training_curves} /></div>}
                  </>
                )}
              </article>

              <article className="rounded-lg border border-amber-900/70 bg-amber-950/20 p-5">
                <h3 className="font-medium text-amber-200">Inference eligibility</h3>
                <p className="mt-1 text-xs text-slate-400">Public disease inference remains disabled independently of artifact availability.</p>
                <ul className="mt-3 list-disc space-y-1 pl-5 text-xs text-amber-100/90">
                  {(selectedModel.eligibility_rejection_reasons.length
                    ? selectedModel.eligibility_rejection_reasons
                    : ['Public real-model inference is not enabled.']).map((reason) => <li key={reason}>{reason}</li>)}
                </ul>
                {status?.invalid_manifests.map((item) => (
                  <p key={`${item.manifest}:${item.error}`} className="mt-3 text-xs text-red-300">
                    Invalid manifest {item.manifest}: {item.error}
                  </p>
                ))}
              </article>
            </div>
          )}
        </div>
      )}
    </section>
  );
};
