import { useEffect, useState } from 'react';
import DeckGL from '@deck.gl/react';
import { BitmapLayer, GeoJsonLayer } from '@deck.gl/layers';
import { Card } from '../components/Card';
import { ErrorBanner } from '../components/ErrorBanner';
import { LoadingState } from '../components/LoadingState';
import { api } from '../api/client';
import { GeospatialAnomalyArea } from './GeospatialAnomalyArea';

interface RasterSummary {
  raster_id: string;
  name: string;
  provenance: string;
  width: number;
  height: number;
  band_count: number;
  crs: string | null;
}

export function GisDashboardView() {
  const [rasters, setRasters] = useState<RasterSummary[]>([]);
  const [rasterId, setRasterId] = useState('');
  const [metadata, setMetadata] = useState<any>(null);
  const [preview, setPreview] = useState<any>(null);
  const [opacity, setOpacity] = useState(0.85);
  const [band, setBand] = useState(1);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [boundary, setBoundary] = useState<any>(null);
  const [boundaryVisible, setBoundaryVisible] = useState(true);
  const [anomalyVisible, setAnomalyVisible] = useState(true);
  const [anomalyPreview, setAnomalyPreview] = useState<any>(null);
  const [area, setArea] = useState<Record<string, number> | null>(null);
  const [anomaly, setAnomaly] = useState<Record<string, unknown> | null>(null);
  const [coordinate, setCoordinate] = useState('');
  const [viewState, setViewState] = useState<any>({ longitude: 75.0, latitude: 18.0, zoom: 2 });

  useEffect(() => {
    api.listGeospatialRasters()
      .then((result) => {
        setRasters(result.rasters);
        if (result.rasters.length) setRasterId(result.rasters[0].raster_id);
      })
      .catch((err) => setError(String(err)))
      .finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    if (!rasterId) return;
    setLoading(true);
    setError('');
    setAnomaly(null);
    setAnomalyPreview(null);
    Promise.all([
      api.getGeospatialMetadata(rasterId),
      api.getGeospatialPreview(rasterId, band),
    ]).then(([meta, image]) => {
      setMetadata(meta);
      setPreview(image);
    }).catch((err) => setError(String(err)))
      .finally(() => setLoading(false));
  }, [rasterId, band]);

  const bounds = preview?.bounds as [number, number, number, number] | undefined;
  useEffect(() => {
    if (!bounds) return;
    const longitudeSpan = Math.max(bounds[2] - bounds[0], 1e-6);
    const latitudeSpan = Math.max(bounds[3] - bounds[1], 1e-6);
    const zoom = Math.max(0, Math.min(20, Math.log2(Math.min(360 / longitudeSpan, 180 / latitudeSpan)) - 1));
    setViewState({
      longitude: (bounds[0] + bounds[2]) / 2,
      latitude: (bounds[1] + bounds[3]) / 2,
      zoom,
    });
  }, [preview?.bounds]);

  const layers = [
    preview && bounds ? new BitmapLayer({
      id: 'raster-preview',
      bounds: [[bounds[0], bounds[1]], [bounds[2], bounds[1]], [bounds[2], bounds[3]], [bounds[0], bounds[3]]],
      image: `data:image/png;base64,${preview.png_base64}`,
      opacity,
    }) : null,
    anomalyPreview && anomalyVisible ? new BitmapLayer({
      id: 'anomaly-score',
      bounds: [[anomalyPreview.bounds[0], anomalyPreview.bounds[1]], [anomalyPreview.bounds[2], anomalyPreview.bounds[1]], [anomalyPreview.bounds[2], anomalyPreview.bounds[3]], [anomalyPreview.bounds[0], anomalyPreview.bounds[3]]],
      image: `data:image/png;base64,${anomalyPreview.png_base64}`,
      opacity: 0.75,
    }) : null,
    boundary && boundaryVisible ? new GeoJsonLayer({
      id: 'field-boundary',
      data: boundary,
      filled: false,
      stroked: true,
      getLineColor: [34, 211, 238, 255],
      getLineWidth: 3,
      lineWidthMinPixels: 2,
      pickable: true,
    }) : null,
  ].filter(Boolean);

  async function uploadRaster(file: File) {
    setLoading(true);
    setError('');
    try {
      const uploaded = await api.uploadDataset(file) as { upload_id: string; status: string };
      await api.getUploadMetadata(uploaded.upload_id);
      const refreshed = await api.listGeospatialRasters();
      setRasters(refreshed.rasters);
      if (uploaded.upload_id) setRasterId(uploaded.upload_id);
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  }

  async function deleteUploadedRaster() {
    if (!rasterId || rasterId === 'synthetic-geotiff') return;
    setError('');
    try {
      await api.deleteUpload(rasterId);
      const refreshed = await api.listGeospatialRasters();
      setRasters(refreshed.rasters);
      setRasterId(refreshed.rasters[0]?.raster_id ?? '');
      setMetadata(null);
      setPreview(null);
    } catch (err) {
      setError(String(err));
    }
  }

  async function uploadBoundary(file: File) {
    setError('');
    try {
      const geojson = JSON.parse(await file.text());
      const validated = await api.validateGeospatialGeometry(geojson) as { valid: boolean; error?: string };
      if (!validated.valid) throw new Error(validated.error ?? 'Geometry validation failed');
      setBoundary(geojson);
      setArea(await api.calculateGeospatialArea(geojson));
    } catch (err) {
      setError(String(err));
    }
  }

  async function loadDemoBoundary() {
    setError('');
    try {
      const geojson = await api.getGeospatialDemoBoundary();
      const validated = await api.validateGeospatialGeometry(geojson) as { valid: boolean; error?: string };
      if (!validated.valid) throw new Error(validated.error ?? 'Synthetic boundary validation failed');
      setBoundary(geojson);
      setArea(await api.calculateGeospatialArea(geojson));
      setBoundaryVisible(true);
    } catch (err) {
      setError(String(err));
    }
  }

  async function runAnomaly() {
    if (!rasterId) return;
    setLoading(true);
    setError('');
    try {
      const result = await api.runGeospatialAnomaly(rasterId);
      setAnomaly(result);
      setAnomalyPreview(result.preview);
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  }

  async function exportRaster() {
    if (!rasterId) return;
    setError('');
    try {
      const result = await api.exportGeospatialRaster(rasterId, band);
      window.location.assign(`${(import.meta as any).env?.VITE_API_BASE_URL ?? 'http://127.0.0.1:8000'}${result.download_url}`);
    } catch (err) {
      setError(String(err));
    }
  }

  async function exportAnomaly() {
    if (!rasterId) return;
    setError('');
    try {
      const result = await api.exportGeospatialAnomaly(rasterId);
      window.location.assign(`${(import.meta as any).env?.VITE_API_BASE_URL ?? 'http://127.0.0.1:8000'}${result.download_url}`);
    } catch (err) {
      setError(String(err));
    }
  }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-100">GIS & Geospatial Analytics</h1>
        <p className="mt-1 text-sm text-slate-400">Georeferenced raster preview and exploratory spatial analysis</p>
        <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-cyan-300 underline underline-offset-4">
          <a href="#spatial-intelligence">Spatial Intelligence</a>
          <a href="#temporal-intelligence">Temporal Intelligence</a>
        </div>
      </div>
      {error && <ErrorBanner message={error} />}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-[320px_1fr]">
        <Card className="space-y-4">
          <label className="block text-xs font-medium text-slate-400">Raster</label>
          <select className="w-full rounded border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-slate-100"
            value={rasterId} onChange={(event) => setRasterId(event.target.value)}>
            {rasters.map((raster) => <option key={raster.raster_id} value={raster.raster_id}>{raster.name}</option>)}
          </select>
          <p className="text-xs text-slate-400">
            Provenance: {rasters.find((item) => item.raster_id === rasterId)?.provenance ?? 'unknown'}
            {rasters.find((item) => item.raster_id === rasterId)?.provenance === 'uploaded' ? ' — not disease-labelled' : ''}
          </p>
          {rasterId && rasterId !== 'synthetic-geotiff' && (
            <button type="button" onClick={() => void deleteUploadedRaster()}
              className="w-full rounded border border-rose-900 px-3 py-2 text-xs text-rose-300">Delete uploaded raster</button>
          )}
          <label className="block text-xs font-medium text-slate-400">Upload GeoTIFF</label>
          <input type="file" accept=".tif,.tiff" onChange={(event) => event.target.files?.[0] && void uploadRaster(event.target.files[0])}
            className="block w-full text-xs text-slate-400" />
          {metadata?.georeferencing && (
            <dl className="space-y-2 text-xs text-slate-300">
              <div className="flex justify-between"><dt>CRS</dt><dd>{metadata.georeferencing.crs ?? 'Missing'}</dd></div>
              <div className="flex justify-between"><dt>Dimensions</dt><dd>{metadata.georeferencing.width} x {metadata.georeferencing.height}</dd></div>
              <div className="flex justify-between"><dt>Bands</dt><dd>{metadata.georeferencing.band_count}</dd></div>
              <div className="flex justify-between"><dt>Nodata</dt><dd>{String(metadata.georeferencing.nodata)}</dd></div>
            </dl>
          )}
          <label className="block text-xs text-slate-400">Band {band}</label>
          <input type="range" min={1} max={metadata?.spectral_band_count ?? 1}
            value={band} onChange={(event) => setBand(Number(event.target.value))}
            className="w-full" />
          <label className="block text-xs text-slate-400">Raster opacity</label>
          <input type="range" min={0} max={1} step={0.05} value={opacity}
            onChange={(event) => setOpacity(Number(event.target.value))} className="w-full" />
          <label className="block text-xs font-medium text-slate-400">GeoJSON boundary</label>
          <input type="file" accept=".json,.geojson" onChange={(event) => event.target.files?.[0] && void uploadBoundary(event.target.files[0])}
            className="block w-full text-xs text-slate-400" />
          <button type="button" onClick={() => void loadDemoBoundary()}
            className="w-full rounded border border-slate-700 px-3 py-2 text-xs text-slate-200">Load synthetic boundary</button>
          {boundary && (
            <label className="flex items-center gap-2 text-xs text-slate-300">
              <input type="checkbox" checked={boundaryVisible} onChange={(event) => setBoundaryVisible(event.target.checked)} />
              Show boundary
            </label>
          )}
          <button type="button" onClick={() => void runAnomaly()}
            className="w-full rounded bg-cyan-700 px-3 py-2 text-xs font-medium text-white">Run exploratory anomaly</button>
          {anomaly && (
            <p className="text-xs text-amber-300">
              Exploratory cosine dissimilarity (0–1): {Number(anomaly.minimum).toFixed(4)}–{Number(anomaly.maximum).toFixed(4)}
            </p>
          )}
          {anomalyPreview && (
            <label className="flex items-center gap-2 text-xs text-slate-300">
              <input type="checkbox" checked={anomalyVisible} onChange={(event) => setAnomalyVisible(event.target.checked)} />
              Show exploratory anomaly overlay
            </label>
          )}
          {area && (
            <dl className="space-y-1 text-xs text-slate-300">
              <div className="flex justify-between"><dt>Square metres</dt><dd>{area.square_metres.toFixed(2)}</dd></div>
              <div className="flex justify-between"><dt>Hectares</dt><dd>{area.hectares.toFixed(6)}</dd></div>
              <div className="flex justify-between"><dt>Acres</dt><dd>{area.acres.toFixed(6)}</dd></div>
            </dl>
          )}
          <button type="button" onClick={() => void exportRaster()}
            className="w-full rounded border border-slate-600 px-3 py-2 text-xs text-slate-200">Export selected band</button>
          {anomaly && <button type="button" onClick={() => void exportAnomaly()}
            className="w-full rounded border border-amber-800 px-3 py-2 text-xs text-amber-200">Export anomaly score GeoTIFF</button>}
        </Card>
        <div className="min-w-0 space-y-4">
          <Card className="relative h-[520px] overflow-hidden p-0">
            {loading ? <LoadingState message="Loading geospatial data..." /> : (
              <DeckGL viewState={viewState} onViewStateChange={(event) => setViewState(event.viewState)}
                controller={true} layers={layers as any}
                onHover={(info) => setCoordinate(info.coordinate ? `${info.coordinate[1].toFixed(6)}, ${info.coordinate[0].toFixed(6)}` : '')}
                style={{ position: 'relative', width: '100%', height: '100%' }} />
            )}
            {coordinate && <div className="absolute bottom-2 left-2 rounded bg-slate-950/80 px-2 py-1 text-xs text-slate-300">{coordinate}</div>}
          </Card>
          <GeospatialAnomalyArea key={rasterId} rasterId={rasterId} />
        </div>
      </div>
      <Card>
        <p className="text-sm font-medium text-amber-300">Scientific limitations</p>
        <p className="mt-2 text-xs text-slate-400">
          Synthetic raster coordinates and boundaries are for GIS mechanics only.
          Spectral anomalies are exploratory spatial differences, not confirmed disease detections.
          Disease-risk inference and temporal forecasting remain unavailable.
        </p>
      </Card>
    </div>
  );
}
