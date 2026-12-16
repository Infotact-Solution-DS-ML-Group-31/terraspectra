
import React, {
  useEffect,
  useMemo,
  useRef,
  useState,
} from 'react';

import {
  AlertTriangle,
  CheckCircle2,
  FlaskConical,
  Loader2,
  Play,
  RefreshCw,
  Search,
  ShieldCheck,
} from 'lucide-react';

import {
  BarChart,
  Bar,
  CartesianGrid,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  ReferenceLine,
} from 'recharts';

import { api } from '../api/client';

import type {
  ExperimentalDatasetStatus,
  ExperimentalModelSummary,
  ExperimentalSpecimenSummary,
  ExperimentalPredictionResult,
  VINIoTLabel,
} from '../types/api';


const LABELS: VINIoTLabel[] = [
  'non',
  'oui',
  'sain',
];

const panelClass =
  'rounded-lg border border-slate-800 bg-slate-900 p-5';

const inputClass =
  'w-full rounded-md border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-200 focus:border-emerald-500 focus:outline-none disabled:opacity-50';

const labelClass =
  'mb-2 block text-xs font-medium text-slate-400';


function errorMessage(error: unknown): string {
  return error instanceof Error
    ? error.message
    : 'An unexpected error occurred.';
}


function Metric({
  label,
  value,
}: {
  label: string;
  value: React.ReactNode;
}) {
  return (
    <div className="rounded-lg border border-slate-800 bg-slate-900 p-4">
      <p className="text-xs text-slate-400">{label}</p>

      <p className="mt-2 text-xl font-semibold text-slate-100">
        {value}
      </p>
    </div>
  );
}


function Detail({
  label,
  value,
}: {
  label: string;
  value: React.ReactNode;
}) {
  return (
    <div className="min-w-0">
      <p className="text-xs text-slate-500">{label}</p>

      <div className="mt-1 break-words text-sm text-slate-200">
        {value}
      </div>
    </div>
  );
}


function ScoreVisualization({
  result,
}: {
  result: ExperimentalPredictionResult;
}) {
  if (!result.scores) {
    return (
      <div className="rounded-md border border-slate-800 bg-slate-950 p-4 text-sm text-slate-400">
        This Dummy Classifier baseline does not return
        class probabilities or decision scores.
      </div>
    );
  }

  const scores = result.scores;

  const probabilities =
    result.score_type === 'uncalibrated_class_probabilities';

  const chartData = LABELS.map((label) => ({
    label,
    value: probabilities
      ? scores[label] * 100
      : scores[label],
  }));

  return (
    <div className="space-y-4">
      <div>
        <h3 className="font-medium text-slate-200">
          {probabilities
            ? 'Uncalibrated class probabilities'
            : 'SVM decision scores'}
        </h3>

        <p className="mt-1 text-xs text-slate-400">
          {probabilities
            ? 'These probabilities are not calibrated diagnostic confidence.'
            : 'Decision scores may be negative or exceed one. They are not probabilities.'}
        </p>
      </div>

      {probabilities ? (
        <div className="space-y-4">
          {LABELS.map((label) => {
            const value = scores[label] * 100;

            return (
              <div key={label}>
                <div className="mb-2 flex justify-between text-sm">
                  <span className="font-medium text-slate-300">
                    {label}
                  </span>

                  <span className="font-mono text-slate-200">
                    {value.toFixed(2)}%
                  </span>
                </div>

                <div className="h-3 overflow-hidden rounded-full bg-slate-800">
                  <div
                    className="h-full rounded-full bg-sky-500"
                    style={{
                      width: `${Math.max(0, Math.min(100, value))}%`,
                    }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      ) : (
        <div className="h-64 w-full min-w-0">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData}>
              <CartesianGrid
                stroke="#334155"
                strokeDasharray="3 3"
              />

              <XAxis
                dataKey="label"
                stroke="#94a3b8"
                tick={{ fontSize: 12 }}
              />

              <YAxis
                stroke="#94a3b8"
                tick={{ fontSize: 12 }}
              />

              <Tooltip
  cursor={{
    fill: '#334155',
    opacity: 0.3,
  }}
  contentStyle={{
    backgroundColor: '#0f172a',
    border: '1px solid #334155',
    borderRadius: '8px',
    color: '#e2e8f0',
  }}
  formatter={(value: number) => [
    value.toFixed(6),
    'Decision score',
  ]}
/>

              <ReferenceLine
                y={0}
                stroke="#94a3b8"
              />

              <Bar
                dataKey="value"
                fill="#38bdf8"
                radius={[4, 4, 0, 0]}
                isAnimationActive={false}
              />
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}

      <div className="grid grid-cols-3 gap-2">
        {LABELS.map((label) => (
          <div
            key={label}
            className="rounded-md border border-slate-800 bg-slate-950 p-3"
          >
            <p className="text-xs text-slate-400">
              {label}
            </p>

            <p className="mt-1 font-mono text-sm text-slate-200">
              {probabilities
                ? `${(scores[label] * 100).toFixed(2)}%`
                : scores[label].toFixed(6)}
            </p>
          </div>
        ))}
      </div>
    </div>
  );
}


function PredictionResult({
  result,
}: {
  result: ExperimentalPredictionResult;
}) {
  const preprocessing = Object.entries(
    result.preprocessing_config,
  ).filter(([key, value]) =>
    key !== 'feature_columns'
    && key !== 'feature_sha256'
    && (
      typeof value === 'string'
      || typeof value === 'number'
      || typeof value === 'boolean'
    ),
  );

  return (
    <div className="space-y-6">
      <div className={panelClass}>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="text-lg font-semibold text-slate-100">
            Experimental prediction result
          </h2>

          <span className={
            result.matches_recorded_label
              ? 'rounded-full bg-emerald-950 px-3 py-1 text-xs text-emerald-300'
              : 'rounded-full bg-amber-950 px-3 py-1 text-xs text-amber-300'
          }>
            {result.matches_recorded_label
              ? 'Recorded label match'
              : 'Recorded label mismatch'}
          </span>
        </div>

        <p className="mt-2 text-xs text-slate-400">
          {result.model_family === 'spectral_mlp' ? 'Spectral MLP · PyTorch CPU'
            : result.model_family === 'spectral_cnn1d' ? 'Spectral 1D-CNN · PyTorch CPU'
              : 'Classical classifier'}
        </p>
        <p className="mt-2 break-all text-xs text-slate-400">
          {result.model_id} · v{result.model_version}
        </p>

        <div className="mt-5 grid grid-cols-2 gap-3">
          <div className="rounded-lg border border-sky-800/50 bg-sky-950/20 p-4">
            <p className="text-xs text-sky-300">
              Predicted class
            </p>

            <p className="mt-2 text-3xl font-semibold text-slate-100">
              {result.predicted_class}
            </p>
          </div>

          <div className="rounded-lg border border-slate-700 bg-slate-950 p-4">
            <p className="text-xs text-slate-400">
              Recorded class
            </p>

            <p className="mt-2 text-3xl font-semibold text-slate-100">
              {result.recorded_label}
            </p>
          </div>
        </div>

        <div className="mt-4 rounded-md bg-slate-950 p-3 text-xs leading-relaxed text-slate-400">
          Label agreement is reported for this training specimen only.
          It is not an independent accuracy measurement.
          Original class labels are preserved without assigning
          unverified disease meanings.
        </div>

        <div className="mt-6">
          <ScoreVisualization result={result} />
        </div>
      </div>

      <div className={panelClass}>
        <h2 className="font-semibold text-slate-200">
          Execution details
        </h2>

        <div className="mt-4 grid grid-cols-2 gap-4">
          <Detail
            label="Specimen"
            value={result.specimen_id}
          />

          <Detail
            label="Vineyard"
            value={result.plot}
          />

          <Detail
            label="Variety"
            value={result.variety}
          />

          <Detail
            label="Input features"
            value={result.input_feature_count}
          />

          <Detail
            label="Numerical execution time"
            value={`${result.inference_duration_ms.toFixed(3)} ms`}
          />

          <Detail
            label="Artifact format"
            value={result.artifact_format}
          />

          <Detail
            label="Included in model training"
            value="Yes"
          />

          <Detail
            label="Independent evaluation"
            value="No"
          />

          <Detail
            label="Validation status"
            value="Not validated"
          />

          <Detail
            label="Public inference eligibility"
            value="Disabled"
          />
        </div>

        <p className="mt-4 text-xs text-slate-500">
          Numerical duration excludes artifact loading,
          dataset verification and network overhead.
        </p>

        <h3 className="mt-6 text-sm font-semibold text-slate-300">
          Fitted preprocessing
        </h3>

        <div className="mt-3 grid grid-cols-2 gap-4">
          {preprocessing.map(([key, value]) => (
            <Detail
              key={key}
              label={key.replace(/_/g, ' ')}
              value={String(value)}
            />
          ))}
        </div>

        <details className="mt-6 rounded-md border border-slate-800 bg-slate-950 p-3">
          <summary className="cursor-pointer text-sm font-medium text-slate-300">
            Reproducibility and integrity details
          </summary>

          <div className="mt-4 space-y-4">
            {[
              ['Result ID', result.result_id],
              ['Artifact SHA-256', result.artifact_checksum_sha256],
              ['Manifest SHA-256', result.manifest_sha256],
              ['Feature dataset SHA-256', result.feature_dataset_sha256],
              ['Specimen feature SHA-256', result.specimen_feature_sha256],
              ['Source DOI', result.source_doi],
              ['Execution mode', result.execution_mode],
              ['Created at', result.created_at],
            ].map(([label, value]) => (
              <Detail
                key={label}
                label={label}
                value={
                  <span className="break-all font-mono text-xs">
                    {value}
                  </span>
                }
              />
            ))}
          </div>
        </details>
      </div>

      <div className="rounded-lg border border-amber-800/50 bg-amber-950/20 p-5">
        <h2 className="flex items-center gap-2 font-semibold text-amber-300">
          <AlertTriangle size={18} />
          Scientific limitations
        </h2>

        <ul className="mt-3 list-disc space-y-2 pl-5 text-sm text-slate-300">
          {result.warnings.map((warning, index) => (
            <li key={index}>{warning}</li>
          ))}
        </ul>
      </div>
    </div>
  );
}


export const DiseasePredictionView: React.FC = () => {
  const [dataset, setDataset] =
    useState<ExperimentalDatasetStatus | null>(null);

  const [models, setModels] =
    useState<ExperimentalModelSummary[]>([]);

  const [specimens, setSpecimens] =
    useState<ExperimentalSpecimenSummary[]>([]);

  const [modelId, setModelId] = useState('');
  const [specimenId, setSpecimenId] = useState('');

  const [search, setSearch] = useState('');
  const [labelFilter, setLabelFilter] = useState('all');
  const [plotFilter, setPlotFilter] = useState('all');
  const [varietyFilter, setVarietyFilter] = useState('all');

  const [acknowledged, setAcknowledged] = useState(false);

  const [loading, setLoading] = useState(true);
  const [predicting, setPredicting] = useState(false);

  const [loadError, setLoadError] =
    useState<string | null>(null);

  const [predictionError, setPredictionError] =
    useState<string | null>(null);

  const [result, setResult] =
    useState<ExperimentalPredictionResult | null>(null);

  const [refreshKey, setRefreshKey] = useState(0);

  const mounted = useRef(false);
  const requestInFlight = useRef(false);
  const predictionGeneration = useRef(0);

  useEffect(() => {
    mounted.current = true;

    return () => {
      mounted.current = false;
      predictionGeneration.current += 1;
    };
  }, []);

  useEffect(() => {
    let active = true;

    async function loadExperiment() {
      predictionGeneration.current += 1;
      setLoading(true);
      setLoadError(null);
      setPredictionError(null);
      setResult(null);
      setAcknowledged(false);
      setDataset(null);
      setModels([]);
      setSpecimens([]);
      setModelId('');
      setSpecimenId('');

      try {
        const datasetStatus =
          await api.getExperimentalDatasetStatus();

        if (!active) return;

        setDataset(datasetStatus);

        if (
          !datasetStatus.available
          || !datasetStatus.integrity_verified
        ) {
          return;
        }

        const [modelList, specimenList] =
          await Promise.all([
            api.listExperimentalModels(),
            api.listExperimentalSpecimens(),
          ]);

        if (!active) return;

        setModels(modelList);
        setSpecimens(specimenList);

        const defaultModel = modelList.find(
          (model) =>
            model.model_id ===
            'viniot-logistic-regression-optimized-fitted',
        ) ?? modelList[0];

        setModelId(defaultModel?.model_id ?? '');

        setSpecimenId('');
      } catch (error: unknown) {
        if (active) {
          setLoadError(errorMessage(error));
        }
      } finally {
        if (active) setLoading(false);
      }
    }

    void loadExperiment();

    return () => {
      active = false;
    };
  }, [refreshKey]);

  const plots = useMemo(
    () => [...new Set(
      specimens.map((item) => item.plot),
    )].sort(),
    [specimens],
  );

  const varieties = useMemo(
    () => [...new Set(
      specimens.map((item) => item.variety),
    )].sort(),
    [specimens],
  );

  const filteredSpecimens = useMemo(() => {
    const query = search.trim().toLowerCase();

    return specimens.filter((item) => {
      const searchMatch =
        !query
        || [
          item.specimen_id,
          item.plot,
          item.variety,
          item.original_label,
        ].some((value) =>
          value.toLowerCase().includes(query),
        );

      return (
        searchMatch
        && (
          labelFilter === 'all'
          || item.original_label === labelFilter
        )
        && (
          plotFilter === 'all'
          || item.plot === plotFilter
        )
        && (
          varietyFilter === 'all'
          || item.variety === varietyFilter
        )
      );
    });
  }, [
    specimens,
    search,
    labelFilter,
    plotFilter,
    varietyFilter,
  ]);

  const selectedModel = models.find(
    (model) => model.model_id === modelId,
  );

  const selectedSpecimen = filteredSpecimens.find(
    (specimen) => specimen.specimen_id === specimenId,
  );

  useEffect(() => {
    if (
      specimenId
      && !filteredSpecimens.some(
        (item) => item.specimen_id === specimenId,
      )
    ) {
      setSpecimenId('');
      setAcknowledged(false);
      predictionGeneration.current += 1;
      setResult(null);
      setPredictionError(null);
    }
  }, [filteredSpecimens, specimenId]);

  const ready = Boolean(
    dataset?.available
    && dataset.integrity_verified
    && !loading
    && !loadError
    && models.length > 0
    && specimens.length > 0,
  );

  const canPredict = Boolean(
    ready
    && selectedModel?.artifact_verified
    && selectedModel.research_only
    && !selectedModel.public_inference_eligible
    && selectedSpecimen
    && acknowledged
    && !predicting,
  );

  function clearPrediction() {
    predictionGeneration.current += 1;
    setResult(null);
    setPredictionError(null);
  }

  function resetFilters() {
    setAcknowledged(false);
    setSearch('');
    setLabelFilter('all');
    setPlotFilter('all');
    setVarietyFilter('all');
    setSpecimenId('');
    clearPrediction();
  }

  async function runPrediction() {
    if (
      !canPredict
      || !selectedModel
      || !selectedSpecimen
      || requestInFlight.current
    ) {
      return;
    }

    requestInFlight.current = true;
    const generation = ++predictionGeneration.current;
    const isCurrent = () => mounted.current
      && predictionGeneration.current === generation;

    setPredicting(true);
    setPredictionError(null);
    setResult(null);

    try {
      const prediction =
        await api.predictExperimental({
          model_id: selectedModel.model_id,
          model_version: selectedModel.model_version,
          specimen_id: selectedSpecimen.specimen_id,
          acknowledge_research_only: true,
        });

      if (!isCurrent()) return;

      if (
        !prediction
        || prediction.model_family !== selectedModel.model_family
        || prediction.artifact_format !== selectedModel.artifact_format
        || prediction.dataset_id !== dataset?.dataset_id
        || prediction.source_doi !== dataset?.source_doi
        || prediction.input_feature_count !== selectedSpecimen.spectral_features
        || prediction.plot !== selectedSpecimen.plot
        || prediction.variety !== selectedSpecimen.variety
        || prediction.verified_wavelengths !== false
        || prediction.verified_measurement_units !== false
        || prediction.verified_calibration !== false
        || prediction.model_id !== selectedModel.model_id
        || prediction.model_version !== selectedModel.model_version
        || prediction.specimen_id !== selectedSpecimen.specimen_id
        || prediction.recorded_label !== selectedSpecimen.original_label
        || prediction.artifact_checksum_sha256
          !== selectedModel.artifact_checksum_sha256
        || prediction.feature_dataset_sha256 !== dataset?.feature_sha256
        || prediction.research_only !== true
        || prediction.independent_evaluation !== false
        || prediction.public_inference_eligible !== false
        || prediction.diagnostic_use_permitted !== false
        || prediction.included_in_final_training !== true
        || prediction.synthetic_data !== false
        || prediction.execution_mode !== 'viniot_training_specimen_replay'
        || prediction.validation_status !== 'not_validated'
      ) {
        throw new Error(
          'The response does not satisfy the restricted experimental policy.',
        );
      }

      const scores = prediction.scores;
      const expectedScoreType = selectedModel.model_family === 'dummy_classifier'
        ? null
        : selectedModel.model_family === 'rbf_svm'
          ? 'decision_scores'
          : 'uncalibrated_class_probabilities';
      if (
        !LABELS.includes(prediction.predicted_class)
        || prediction.matches_recorded_label !== (prediction.predicted_class === prediction.recorded_label)
        || prediction.score_type !== expectedScoreType
        || !Number.isFinite(prediction.inference_duration_ms)
        || prediction.inference_duration_ms < 0
        || (expectedScoreType === null
          ? scores !== null
          : !scores || Object.keys(scores).length !== LABELS.length
            || LABELS.some((label) => !Number.isFinite(scores[label])))
        || (expectedScoreType === 'uncalibrated_class_probabilities' && scores !== null
          && (LABELS.some((label) => scores[label] < 0 || scores[label] > 1)
            || Math.abs(LABELS.reduce((total, label) => total + scores[label], 0) - 1) > 1e-6))
      ) {
        throw new Error('The response contains invalid experimental scores or labels.');
      }

      if (isCurrent()) {
        setResult(prediction);
      }
    } catch (error: unknown) {
      if (isCurrent()) {
        setPredictionError(errorMessage(error));
      }
    } finally {
      requestInFlight.current = false;

      if (mounted.current) {
        setPredicting(false);
      }
    }
  }

  return (
    <section className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold text-slate-100">
            Disease Prediction
          </h1>

          <p className="mt-1 text-sm text-slate-400">
            VINIoT experimental grapevine spectral classification
          </p>
        </div>

        <button
          type="button"
          disabled={loading || predicting}
          onClick={() => {
            resetFilters();
            setRefreshKey((current) => current + 1);
          }}
          className="flex items-center gap-2 rounded-md border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-slate-300 hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-50"
        >
          <RefreshCw
            size={15}
            className={loading ? 'animate-spin' : ''}
          />

          Refresh data
        </button>
      </div>

      <div className="rounded-lg border border-amber-800/60 bg-amber-950/20 p-5">
        <h2 className="flex items-center gap-2 font-semibold text-amber-300">
          <AlertTriangle size={20} />

          Restricted research demonstration
        </h2>

        <p className="mt-2 text-sm leading-relaxed text-slate-300">
          These fitted models execute only on verified VINIoT
          training specimens. They are not independently validated
          and cannot be used for agricultural diagnosis,
          arbitrary dataset prediction or disease forecasting.
          Public scientific inference remains disabled.
        </p>
      </div>

      {loading && (
        <div className={panelClass}>
          <div className="flex items-center gap-3 text-sm text-slate-400">
            <Loader2
              size={20}
              className="animate-spin"
            />

            Verifying dataset and model availability...
          </div>
        </div>
      )}

      {loadError && (
        <div
          role="alert"
          className="rounded-lg border border-red-800 bg-red-950/30 p-4"
        >
          <h2 className="font-semibold text-red-300">
            Experimental workflow unavailable
          </h2>

          <p className="mt-2 break-words text-sm text-slate-300">
            {loadError}
          </p>

          <p className="mt-3 text-xs text-slate-400">
            Check backend connectivity, experimental API
            configuration and local artifact availability.
          </p>
        </div>
      )}

      {!loading && dataset && (
        <>
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            <Metric
              label="Verified models"
              value={models.length}
            />

            <Metric
              label="Training specimens"
              value={dataset.specimen_count}
            />

            <Metric
              label="Spectral features"
              value={dataset.spectral_features}
            />

            <Metric
              label="Dataset integrity"
              value={
                dataset.integrity_verified
                  ? <span className="text-emerald-400">Verified</span>
                  : <span className="text-amber-400">Unavailable</span>
              }
            />
          </div>

          <div className={panelClass}>
            <h2 className="flex items-center gap-2 font-semibold text-slate-200">
              <ShieldCheck
                size={19}
                className="text-emerald-400"
              />

              Dataset provenance
            </h2>

            <div className="mt-4 grid gap-4 sm:grid-cols-2">
              <Detail
                label="Dataset"
                value={dataset.dataset_name}
              />

              <Detail
                label="Source DOI"
                value={
                  <a
                    href={`https://doi.org/${dataset.source_doi}`}
                    target="_blank"
                    rel="noreferrer"
                    className="text-sky-400 hover:underline"
                  >
                    {dataset.source_doi}
                  </a>
                }
              />

              <Detail
                label="Class distribution"
                value={LABELS.map(
                  (label) =>
                    `${label}: ${dataset.class_counts[label] ?? 0}`,
                ).join(' · ')}
              />

              <Detail
                label="Public inference"
                value="Disabled"
              />
            </div>

            <p className="mt-4 text-xs leading-relaxed text-slate-400">
              {dataset.message}
            </p>
          </div>
        </>
      )}

      {!loading && !loadError && dataset && !ready && (
        <div className="rounded-lg border border-slate-700 bg-slate-900 p-5 text-sm text-slate-400">
          Verified experimental inputs are unavailable.
          Prediction remains disabled.
        </div>
      )}

      {ready && (
        <div className="grid items-start gap-6 xl:grid-cols-2">
          <div className={panelClass}>
            <h2 className="flex items-center gap-2 text-lg font-semibold text-slate-100">
              <FlaskConical
                size={20}
                className="text-emerald-400"
              />

              Configure experiment
            </h2>

            <fieldset
              disabled={predicting}
              className="mt-5 space-y-5 disabled:opacity-70"
            >
              <div>
                <label
                  htmlFor="experimental-model"
                  className={labelClass}
                >
                  Fitted experimental model
                </label>

                <select
                  id="experimental-model"
                  className={inputClass}
                  value={modelId}
                  onChange={(event) => {
                    setModelId(event.target.value);
                  setAcknowledged(false);
                    clearPrediction();
                  }}
                >
                  {(['Classical models', 'Spectral neural models'] as const).map((group) => {
                    const entries = models.filter((model) =>
                      (model.configuration === 'final_spectral') === (group === 'Spectral neural models'),
                    );
                    return entries.length > 0 ? (
                      <optgroup key={group} label={group}>
                        {entries.map((model) => (
                          <option key={model.model_id} value={model.model_id}>
                            {model.display_name}
                          </option>
                        ))}
                      </optgroup>
                    ) : null;
                  })}
                </select>

                {selectedModel && (
                  <div className="mt-3 rounded-md border border-slate-800 bg-slate-950 p-3">
                    <div className="flex items-center gap-2 text-xs text-emerald-400">
                      <CheckCircle2 size={14} />

                      Artifact integrity verified
                    </div>

                    <div className="mt-3 grid grid-cols-2 gap-3">
                      <Detail
                        label="Configuration"
                        value={selectedModel.configuration === 'final_spectral' ? 'Final spectral' : selectedModel.configuration}
                      />

                      <Detail
                        label="Training specimens"
                        value={selectedModel.training_sample_count}
                      />

                      <Detail
                        label="Artifact format"
                        value={selectedModel.artifact_format}
                      />

                      <Detail
                        label="Validation"
                        value="Not validated"
                      />
                    </div>
                  </div>
                )}
              </div>

              <div>
                <label
                  htmlFor="specimen-search"
                  className={labelClass}
                >
                  Search specimens
                </label>

                <div className="relative">
                  <Search
                    size={16}
                    className="absolute left-3 top-3 text-slate-500"
                  />

                  <input
                    id="specimen-search"
                    type="search"
                    placeholder="Specimen ID, vineyard or variety"
                    value={search}
                    className={`${inputClass} pl-9`}
                    onChange={(event) => {
                      setSearch(event.target.value);
                  setAcknowledged(false);
                      clearPrediction();
                    }}
                  />
                </div>
              </div>

              <div className="grid gap-3 sm:grid-cols-2">
                <div>
                  <label
                    htmlFor="label-filter"
                    className={labelClass}
                  >
                    Original label
                  </label>

                  <select
                    id="label-filter"
                    className={inputClass}
                    value={labelFilter}
                    onChange={(event) => {
                      setLabelFilter(event.target.value);
                    setAcknowledged(false);
                      clearPrediction();
                    }}
                  >
                    <option value="all">All labels</option>

                    {LABELS.map((label) => (
                      <option key={label} value={label}>
                        {label}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label
                    htmlFor="plot-filter"
                    className={labelClass}
                  >
                    Vineyard
                  </label>

                  <select
                    id="plot-filter"
                    className={inputClass}
                    value={plotFilter}
                    onChange={(event) => {
                      setPlotFilter(event.target.value);
                    setAcknowledged(false);
                      clearPrediction();
                    }}
                  >
                    <option value="all">All vineyards</option>

                    {plots.map((plot) => (
                      <option key={plot} value={plot}>
                        {plot}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              <div>
                <label
                  htmlFor="variety-filter"
                  className={labelClass}
                >
                  Grape variety
                </label>

                <select
                  id="variety-filter"
                  className={inputClass}
                  value={varietyFilter}
                  onChange={(event) => {
                    setVarietyFilter(event.target.value);
                  setAcknowledged(false);
                    clearPrediction();
                  }}
                >
                  <option value="all">All varieties</option>

                  {varieties.map((variety) => (
                    <option key={variety} value={variety}>
                      {variety}
                    </option>
                  ))}
                </select>
              </div>

              <div className="flex items-center justify-between">
                <span className="text-xs text-slate-400">
                  {filteredSpecimens.length} of {specimens.length} specimens
                </span>

                <button
                  type="button"
                  onClick={resetFilters}
                  className="text-xs text-sky-400 hover:underline"
                >
                  Reset filters
                </button>
              </div>

              <div>
                <label
                  htmlFor="experimental-specimen"
                  className={labelClass}
                >
                  Select training specimen
                </label>

                <select
                  id="experimental-specimen"
                  className={inputClass}
                  value={selectedSpecimen?.specimen_id ?? ''}
                  onChange={(event) => {
                    setSpecimenId(event.target.value);
                  setAcknowledged(false);
                    clearPrediction();
                  }}
                >
                  <option value="">
                    {filteredSpecimens.length
                      ? 'Choose a specimen'
                      : 'No matching specimens'}
                  </option>

                  {filteredSpecimens.map((specimen) => (
                    <option
                      key={specimen.specimen_id}
                      value={specimen.specimen_id}
                    >
                      {specimen.specimen_id} · {specimen.original_label}
                      {' · '}{specimen.variety}
                    </option>
                  ))}
                </select>
              </div>

              {selectedSpecimen && (
                <div className="rounded-md border border-slate-800 bg-slate-950 p-4">
                  <div className="grid grid-cols-2 gap-4">
                    <Detail
                      label="Recorded label"
                      value={selectedSpecimen.original_label}
                    />

                    <Detail
                      label="Vineyard"
                      value={selectedSpecimen.plot}
                    />

                    <Detail
                      label="Variety"
                      value={selectedSpecimen.variety}
                    />

                    <Detail
                      label="Source images"
                      value={selectedSpecimen.image_count}
                    />

                    <Detail
                      label="Spectral observations"
                      value={selectedSpecimen.spectral_observations.toLocaleString()}
                    />

                    <Detail
                      label="Input features"
                      value={selectedSpecimen.spectral_features}
                    />
                  </div>

                  <p className="mt-4 text-xs text-amber-400">
                    Included in final model training.
                  </p>
                </div>
              )}

              <label className="flex cursor-pointer items-start gap-3 rounded-md border border-amber-800/40 bg-amber-950/20 p-4">
                <input
                  type="checkbox"
                  checked={acknowledged}
                  className="mt-1 h-4 w-4 shrink-0 accent-emerald-500"
                  onChange={(event) => {
                    setAcknowledged(event.target.checked);
                    clearPrediction();
                  }}
                />

                <span className="text-xs leading-relaxed text-slate-300">
                  I acknowledge that this is a research-only replay
                  of a training specimen, not independent validation,
                  agricultural diagnosis or disease forecasting.
                </span>
              </label>
            </fieldset>

            <button
              type="button"
              disabled={!canPredict}
              onClick={() => void runPrediction()}
              className="mt-5 flex w-full items-center justify-center gap-2 rounded-md bg-emerald-600 px-4 py-3 text-sm font-semibold text-white hover:bg-emerald-500 disabled:cursor-not-allowed disabled:bg-slate-700 disabled:text-slate-400"
            >
              {predicting ? (
                <Loader2
                  size={17}
                  className="animate-spin"
                />
              ) : (
                <Play size={17} />
              )}

              {predicting
                ? 'Executing experimental prediction...'
                : 'Run experimental prediction'}
            </button>

            {predictionError && (
              <div
                role="alert"
                className="mt-4 rounded-md border border-red-800 bg-red-950/30 p-3 text-sm text-red-300"
              >
                {predictionError}
              </div>
            )}
          </div>

          <div
            className="min-w-0"
            aria-live="polite"
          >
            {result ? (
              <PredictionResult result={result} />
            ) : (
              <div className={`${panelClass} flex min-h-64 flex-col items-center justify-center text-center`}>
                {predicting ? (
                  <Loader2
                    size={36}
                    className="animate-spin text-emerald-400"
                  />
                ) : (
                  <FlaskConical
                    size={36}
                    className="text-slate-600"
                  />
                )}

                <h2 className="mt-4 font-medium text-slate-300">
                  {predicting
                    ? 'Running fitted model'
                    : 'No prediction result yet'}
                </h2>

                <p className="mt-2 max-w-sm text-sm text-slate-500">
                  {predicting
                    ? 'Verifying inputs and executing the fitted numerical classifier.'
                    : 'Select a verified model and training specimen, acknowledge the limitations and run the experiment.'}
                </p>
              </div>
            )}
          </div>
        </div>
      )}
    </section>
  );
};

export default DiseasePredictionView;
