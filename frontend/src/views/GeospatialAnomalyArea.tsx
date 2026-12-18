import { useEffect, useState } from 'react';
import { api, ApiError } from '../api/client';
import { Card } from '../components/Card';
import { ErrorBanner } from '../components/ErrorBanner';
import type { GeospatialAnomalyArea as AreaResult } from '../types/api';

function errorMessage(error: unknown): string {
  if (error instanceof ApiError) {
    try {
      const body: { detail?: { message?: unknown } } = JSON.parse(error.body);
      if (typeof body.detail?.message === 'string') return body.detail.message;
    } catch {
      return `Anomaly area is unavailable (HTTP ${error.status}).`;
    }
    return `Anomaly area is unavailable (HTTP ${error.status}).`;
  }
  return 'The anomaly area request could not be completed.';
}

const squareMetres = (value: number) => `${value.toLocaleString(undefined, { maximumFractionDigits: 2 })} m²`;

export function GeospatialAnomalyArea({ rasterId }: { rasterId: string }) {
  const [threshold, setThreshold] = useState(0.01);
  const [attempt, setAttempt] = useState(0);
  const [result, setResult] = useState<{ threshold: number; data: AreaResult } | { threshold: number; error: string }>();

  useEffect(() => {
    if (!rasterId) return;
    const controller = new AbortController();
    const delay = window.setTimeout(() => {
      void api.getGeospatialAnomalyArea(rasterId, threshold, controller.signal).then((data) => {
        if (!controller.signal.aborted) setResult({ threshold, data });
      }).catch((error: unknown) => {
        if (!controller.signal.aborted) setResult({ threshold, error: errorMessage(error) });
      });
    }, 300);
    return () => { window.clearTimeout(delay); controller.abort(); };
  }, [rasterId, threshold, attempt]);

  const current = result?.threshold === threshold ? result : undefined;
  const data = current && 'data' in current ? current.data : undefined;

  return (
    <section id="gis-anomaly-area" aria-labelledby="gis-anomaly-area-heading" className="min-w-0 scroll-mt-4">
      <Card className="space-y-3 sm:p-5">
        <h2 id="gis-anomaly-area-heading" className="text-lg font-semibold text-slate-100">Spectral anomaly area</h2>
        <p className="text-xs leading-relaxed text-slate-300">
          Counts source pixels with a finite cosine dissimilarity score greater than or equal to the threshold. Nodata and non-finite scores are excluded.
          The area describes spectral anomalies only.
        </p>
        {!rasterId ? <p className="text-sm text-slate-400">Select a georeferenced raster to calculate area.</p> : (
          <>
            <div className="rounded-md border border-slate-800 bg-slate-950/60 p-3">
              <label htmlFor="anomaly-area-threshold" className="flex justify-between gap-2 text-sm font-medium text-slate-200">
                Anomaly threshold <span className="font-mono text-cyan-200">{threshold.toFixed(3)}</span>
              </label>
              <input id="anomaly-area-threshold" type="range" min={0} max={1} step={0.001} value={threshold}
                aria-valuetext={`Score greater than or equal to ${threshold.toFixed(3)}`}
                onChange={(event) => { setResult(undefined); setThreshold(Number(event.currentTarget.value)); }}
                className="mt-2 w-full cursor-pointer accent-cyan-400 focus-visible:outline focus-visible:outline-offset-2 focus-visible:outline-cyan-400" />
              <div className="flex justify-between text-xs text-slate-400" aria-hidden="true"><span>0</span><span>1</span></div>
            </div>
            {!current && <p role="status" className="text-sm text-slate-400">Calculating anomaly area…</p>}
            {current && 'error' in current && <div className="space-y-2">
              <div role="alert"><ErrorBanner message={current.error} /></div>
              <button type="button" onClick={() => { setResult(undefined); setAttempt((previous) => previous + 1); }}
                className="rounded-md border border-slate-700 px-3 py-1.5 text-sm hover:bg-slate-800 focus-visible:outline focus-visible:outline-cyan-400">Retry area</button>
            </div>}
            {data && <div className="space-y-3" aria-live="polite">
              <p className="text-xs text-cyan-200">{data.provenance === 'synthetic' ? 'Synthetic demonstration area' : 'Thresholded spectral anomaly area'} · {data.crs}</p>
              <div className="grid grid-cols-2 gap-2 text-xs sm:grid-cols-4">
                {[
                  ['Valid pixels', data.valid_pixel_count.toLocaleString()],
                  ['Thresholded pixels', data.anomalous_pixel_count.toLocaleString()],
                  ['Anomaly coverage', data.anomaly_coverage_fraction === null ? 'Unavailable' : `${(data.anomaly_coverage_fraction * 100).toFixed(2)}%`],
                  ['Total valid area', squareMetres(data.valid_area.square_metres)],
                ].map(([label, value]) => <dl key={label} className="min-w-0 rounded border border-slate-800 bg-slate-950/60 p-2.5">
                  <dt className="text-slate-400">{label}</dt><dd className="mt-1 break-words font-mono text-sm font-semibold text-slate-100">{value}</dd>
                </dl>)}
              </div>
              {data.valid_pixel_count === 0 && <p className="text-xs text-amber-200">This raster has no valid anomaly scores.</p>}
              <dl className="grid gap-2 text-xs sm:grid-cols-3">
                {[
                  ['Anomalous area', squareMetres(data.anomalous_area.square_metres)],
                  ['Hectares', data.anomalous_area.hectares.toLocaleString(undefined, { maximumFractionDigits: 6 })],
                  ['Acres', data.anomalous_area.acres.toLocaleString(undefined, { maximumFractionDigits: 6 })],
                ].map(([label, value]) => <div key={label} className="rounded border border-cyan-500/20 bg-cyan-500/5 p-2.5">
                  <dt className="text-slate-400">{label}</dt><dd className="mt-1 break-words font-mono text-sm font-semibold text-cyan-200">{value}</dd>
                </div>)}
              </dl>
              <p className="text-xs leading-relaxed text-slate-400">Planar area in the raster CRS. Each source pixel covers {squareMetres(data.pixel_area_square_metres)} from the affine determinant. Projection distortion is uncorrected.</p>
            </div>}
          </>
        )}
      </Card>
    </section>
  );
}
