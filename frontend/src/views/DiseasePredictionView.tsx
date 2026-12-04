import React from 'react';

export const DiseasePredictionView: React.FC = () => (
  <section className="space-y-6">
    <div>
      <h1 className="text-2xl font-semibold text-slate-100">Disease Prediction</h1>
      <p className="mt-1 text-sm text-slate-400">Public disease inference remains disabled until real validated model evidence exists.</p>
    </div>
    <div className="rounded-lg border border-amber-800/60 bg-amber-950/20 p-5">
      <h2 className="text-base font-semibold text-amber-300">Prediction unavailable</h2>
      <p className="mt-2 text-sm text-slate-300">
        The repository lacks sufficient labelled biological observations and eligible real model artifacts.
        Synthetic checkpoints are isolated and cannot produce crop-disease predictions.
      </p>
      <button disabled className="mt-4 cursor-not-allowed rounded-md bg-slate-700 px-4 py-2 text-sm text-slate-400">
        Run prediction
      </button>
    </div>
  </section>
);
