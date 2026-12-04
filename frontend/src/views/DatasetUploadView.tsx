import React, { useRef, useState } from 'react';
import { api } from '../api/client';

type UploadResult = {
  upload_id: string;
  status: string;
  original_filename: string;
};

export const DatasetUploadView: React.FC = () => {
  const inputRef = useRef<HTMLInputElement>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<UploadResult | null>(null);
  const [metadata, setMetadata] = useState<Record<string, unknown> | null>(null);

  async function upload(file: File) {
    setBusy(true);
    setError(null);
    setResult(null);
    setMetadata(null);
    try {
      const uploaded = await api.uploadDataset(file) as UploadResult;
      setResult(uploaded);
      const validated = await api.getUploadMetadata(uploaded.upload_id) as Record<string, unknown>;
      setMetadata(validated);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'Upload failed');
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold text-slate-100">Dataset Upload and Validation</h1>
        <p className="mt-1 text-sm text-slate-400">Supported: NPZ, MAT, H5 and HDF5. Maximum upload size: 256 MB.</p>
      </div>
      <div
        onDragOver={(event) => event.preventDefault()}
        onDrop={(event) => {
          event.preventDefault();
          const file = event.dataTransfer.files[0];
          if (file) void upload(file);
        }}
        className="rounded-lg border border-dashed border-cyan-700 bg-slate-900/60 p-10 text-center"
      >
        <input
          ref={inputRef}
          type="file"
          accept=".npz,.mat,.h5,.hdf5"
          className="hidden"
          onChange={(event) => {
            const file = event.target.files?.[0];
            if (file) void upload(file);
          }}
        />
        <button
          type="button"
          disabled={busy}
          onClick={() => inputRef.current?.click()}
          className="rounded-md bg-cyan-600 px-4 py-2 text-sm font-medium text-white disabled:opacity-50"
        >
          {busy ? 'Validating...' : 'Browse hyperspectral file'}
        </button>
        <p className="mt-3 text-xs text-slate-500">Files are server-controlled, validated and never used as raw dataset paths.</p>
      </div>
      {error && <div className="rounded-md border border-red-800 bg-red-950/40 p-3 text-sm text-red-300">{error}</div>}
      {result && (
        <div className="rounded-lg border border-slate-800 bg-slate-900 p-4">
          <p className="text-sm text-slate-300">Upload: <span className="font-medium text-cyan-300">{result.original_filename}</span></p>
          <p className="mt-1 text-xs text-slate-500">ID: {result.upload_id}</p>
        </div>
      )}
      {metadata && (
        <div className="rounded-lg border border-slate-800 bg-slate-900 p-4">
          <h2 className="mb-3 text-sm font-semibold text-slate-200">Validated metadata</h2>
          <dl className="grid gap-3 text-sm sm:grid-cols-2">
            {Object.entries(metadata).filter(([key]) => key !== 'mean_profile' && key !== 'median_profile').map(([key, value]) => (
              <div key={key}>
                <dt className="text-xs text-slate-500">{key}</dt>
                <dd className="break-all text-slate-300">{typeof value === 'object' ? JSON.stringify(value) : String(value)}</dd>
              </div>
            ))}
          </dl>
        </div>
      )}
    </section>
  );
};
