import React, { useEffect, useState } from 'react';
import { api } from '../api/client';

type ModelEntry = {
  model_id: string;
  display_name: string;
  architecture_type: string;
  availability_status: string;
  training_status: string;
  evaluation_status: string;
  parameter_count: number | null;
  expected_spectral_dimensions: unknown[];
  limitations: string[];
};

export const ModelExplorerView: React.FC = () => {
  const [models, setModels] = useState<ModelEntry[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.listModels()
      .then((value) => setModels(value as ModelEntry[]))
      .catch((caught) => setError(caught instanceof Error ? caught.message : 'Could not load models'));
  }, []);

  return (
    <section className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold text-slate-100">Model Explorer</h1>
        <p className="mt-1 text-sm text-slate-400">Implemented architectures and actual availability are listed separately.</p>
      </div>
      {error && <div className="rounded-md border border-red-800 bg-red-950/40 p-3 text-sm text-red-300">{error}</div>}
      <div className="grid gap-4 md:grid-cols-2">
        {models.map((model) => (
          <article key={model.model_id} className="rounded-lg border border-slate-800 bg-slate-900 p-4">
            <div className="flex items-start justify-between gap-3">
              <h2 className="font-medium text-slate-100">{model.display_name}</h2>
              <span className="rounded-full bg-slate-800 px-2 py-1 text-[10px] text-slate-300">{model.availability_status}</span>
            </div>
            <dl className="mt-3 space-y-2 text-xs">
              <div className="flex justify-between"><dt className="text-slate-500">Architecture</dt><dd className="text-slate-300">{model.architecture_type}</dd></div>
              <div className="flex justify-between"><dt className="text-slate-500">Training</dt><dd className="text-slate-300">{model.training_status}</dd></div>
              <div className="flex justify-between"><dt className="text-slate-500">Evaluation</dt><dd className="text-slate-300">{model.evaluation_status}</dd></div>
              {model.parameter_count !== null && (
                <div className="flex justify-between"><dt className="text-slate-500">Parameters</dt><dd className="text-slate-300">{model.parameter_count.toLocaleString()}</dd></div>
              )}
            </dl>
            {model.limitations.length > 0 && (
              <p className="mt-3 border-t border-slate-800 pt-3 text-xs text-amber-300">{model.limitations.join(' ')}</p>
            )}
          </article>
        ))}
      </div>
    </section>
  );
};
