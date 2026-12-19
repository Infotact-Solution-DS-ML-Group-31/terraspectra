/// <reference types="vite/client" />

/**
 * Centralized API client for TerraSpectra backend.
 * Uses VITE_API_BASE_URL env variable (defaults to http://127.0.0.1:8000).
 */

import type {
  HealthResponse,
  DatasetSummary,
  DatasetMetadata,
  SpectralProfileResponse,
  RoiAnalysisResponse,
  QualityMetricsResponse,
  ReportSummary,
  ReportDetail,
  PcaCubeSummary,
  PcaExplainedVarianceResponse,
  PcaLoadingResponse,
  PcaSpatialScoresResponse,
  ClusteringCubeSummary,
  ClusteringProfilesResponse,
  ClusteringSpatialMapResponse,
  ModelEntry,
  ModelEvaluation,
  ModelStatus,
  ExperimentalDatasetStatus,
  ExperimentalModelSummary,
  ExperimentalSpecimenSummary,
  ExperimentalPredictRequest,
  ExperimentalPredictionResult,
  GeospatialAnomalyArea,
} from '../types/api';

import type {
  SpatialDemoEvaluation, SpatialDemoMap, SpatialDemoRequestOptions, SpatialDemoStatus,
} from '../types/spatialDemo';
import type { TemporalEvaluation, TemporalObservation, TemporalProjection, TemporalStatus, TemporalTimeline } from '../types/temporalDemo';

const BASE_URL = import.meta.env.VITE_API_BASE_URL ?? 'http://127.0.0.1:8000';
const SPATIAL_DEMO_PATH = '/api/spatial-demo';
const TEMPORAL_DEMO_PATH = '/api/temporal-demo';
export const SPATIAL_DEMO_IMAGE_PATH = `${SPATIAL_DEMO_PATH}/prediction-map/image`;

export class ApiError extends Error {
  constructor(readonly status: number, readonly body: string) {
    super(`API ${status}: ${body}`);
  }
}

async function apiRequest(path: string, accept: string, signal?: AbortSignal): Promise<Response> {
  const response = await fetch(`${BASE_URL}${path}`, {
    headers: { Accept: accept },
    credentials: 'include',
    signal,
  });
  if (!response.ok) {
    const body = await response.text().catch(() => 'Unknown error');
    throw new ApiError(response.status, body);
  }
  return response;
}

async function apiFetch<T>(path: string, signal?: AbortSignal): Promise<T> {
  const response = await apiRequest(path, 'application/json', signal);
  return response.json() as Promise<T>;
}

export const api = {
  getTemporalStatus: (signal?: AbortSignal): Promise<TemporalStatus> => apiFetch(`${TEMPORAL_DEMO_PATH}/status`, signal),

  getTemporalTimeline: (signal?: AbortSignal): Promise<TemporalTimeline> => apiFetch(`${TEMPORAL_DEMO_PATH}/timeline`, signal),

  getTemporalObservation: (day: number, signal?: AbortSignal): Promise<TemporalObservation> =>
    apiFetch(`${TEMPORAL_DEMO_PATH}/observations/${day}`, signal),

  getTemporalProjection: (signal?: AbortSignal): Promise<TemporalProjection> => apiFetch(`${TEMPORAL_DEMO_PATH}/projection`, signal),

  getTemporalEvaluation: (signal?: AbortSignal): Promise<TemporalEvaluation> => apiFetch(`${TEMPORAL_DEMO_PATH}/evaluation`, signal),

  getGeospatialAnomalyArea: (rasterId: string, threshold: number, signal?: AbortSignal): Promise<GeospatialAnomalyArea> =>
    apiFetch(`/api/geospatial/rasters/${encodeURIComponent(rasterId)}/anomaly-area?threshold=${threshold}`, signal),

  getSpatialDemoStatus: ({ signal }: SpatialDemoRequestOptions = {}): Promise<SpatialDemoStatus> =>
    apiFetch(`${SPATIAL_DEMO_PATH}/status`, signal),

  getSpatialDemoEvaluation: ({ signal }: SpatialDemoRequestOptions = {}): Promise<SpatialDemoEvaluation> =>
    apiFetch(`${SPATIAL_DEMO_PATH}/evaluation`, signal),

  getSpatialDemoMap: ({ signal }: SpatialDemoRequestOptions = {}): Promise<SpatialDemoMap> =>
    apiFetch(`${SPATIAL_DEMO_PATH}/prediction-map`, signal),

  getSpatialDemoImage: async ({ signal }: SpatialDemoRequestOptions = {}): Promise<Blob> => {
    const response = await apiRequest(SPATIAL_DEMO_IMAGE_PATH, 'image/png', signal);
    return response.blob();
  },

  getExperimentalDatasetStatus: (): Promise<ExperimentalDatasetStatus> =>
    apiFetch('/api/experimental/viniot/status'),

  listExperimentalModels: (): Promise<ExperimentalModelSummary[]> =>
    apiFetch('/api/experimental/viniot/models'),

  listExperimentalSpecimens: (): Promise<ExperimentalSpecimenSummary[]> =>
    apiFetch('/api/experimental/viniot/specimens'),

  predictExperimental: async (
    request: ExperimentalPredictRequest,
  ): Promise<ExperimentalPredictionResult> => {
    const response = await fetch(
      `${BASE_URL}/api/experimental/viniot/predict`,
      {
        method: 'POST',
        headers: {
          Accept: 'application/json',
          'Content-Type': 'application/json',
        },
        credentials: 'include',
        body: JSON.stringify(request),
      },
    );

    const body = await response.json().catch(() => null);

    if (!response.ok) {
      const detail = body?.detail;

      const message =
        typeof detail?.message === 'string'
          ? detail.message
          : typeof detail === 'string'
            ? detail
            : `Experimental prediction failed (HTTP ${response.status}).`;

      throw new Error(message);
    }

    return body as ExperimentalPredictionResult;
  },

  listGeospatialRasters: (): Promise<{ rasters: Array<{ raster_id: string; name: string; provenance: string; width: number; height: number; band_count: number; crs: string | null }> }> =>
    apiFetch('/api/geospatial/rasters'),

  getGeospatialMetadata: (rasterId: string): Promise<Record<string, any>> =>
    apiFetch(`/api/geospatial/rasters/${rasterId}/metadata`),

  getGeospatialPreview: (rasterId: string, band = 1, maxWidth = 512): Promise<any> =>
    apiFetch(`/api/geospatial/rasters/${rasterId}/preview?band=${band}&max_width=${maxWidth}`),

  validateGeospatialGeometry: async (geojson: unknown): Promise<unknown> => {
    const response = await fetch(`${BASE_URL}/api/geospatial/geometry/validate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(geojson),
      credentials: 'include',
    });
    const body = await response.json();
    if (!response.ok) throw new Error(`API ${response.status}: ${JSON.stringify(body)}`);
    return body;
  },

  getGeospatialDemoBoundary: (): Promise<unknown> =>
    apiFetch('/api/geospatial/geometry/demo'),

  calculateGeospatialArea: async (geojson: unknown): Promise<Record<string, number>> => {
    const response = await fetch(`${BASE_URL}/api/geospatial/geometry/area`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(geojson),
      credentials: 'include',
    });
    const body = await response.json();
    if (!response.ok) throw new Error(`API ${response.status}: ${JSON.stringify(body)}`);
    return body;
  },

  runGeospatialAnomaly: async (rasterId: string): Promise<Record<string, unknown>> => {
    const response = await fetch(`${BASE_URL}/api/geospatial/rasters/${rasterId}/anomaly`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: '{}',
      credentials: 'include',
    });
    const body = await response.json();
    if (!response.ok) throw new Error(`API ${response.status}: ${JSON.stringify(body)}`);
    return body;
  },

  exportGeospatialRaster: async (rasterId: string, band?: number): Promise<{ download_url: string }> => {
    const response = await fetch(`${BASE_URL}/api/geospatial/rasters/${rasterId}/export${band ? `?band=${band}` : ''}`, {
      method: 'POST',
      credentials: 'include',
    });
    const body = await response.json();
    if (!response.ok) throw new Error(`API ${response.status}: ${JSON.stringify(body)}`);
    return body;
  },

  exportGeospatialAnomaly: async (rasterId: string): Promise<{ download_url: string }> => {
    const response = await fetch(`${BASE_URL}/api/geospatial/rasters/${rasterId}/export/anomaly`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: '{}',
      credentials: 'include',
    });
    const body = await response.json();
    if (!response.ok) throw new Error(`API ${response.status}: ${JSON.stringify(body)}`);
    return body;
  },

  health: (): Promise<HealthResponse> =>
    apiFetch('/api/health'),

  listDatasets: (): Promise<DatasetSummary[]> =>
    apiFetch('/api/datasets'),

  getMetadata: (imageId: string, signal?: AbortSignal): Promise<DatasetMetadata> =>
    apiFetch(`/api/datasets/${imageId}/metadata`, signal),

  /** Returns a URL string (not fetched); use as <img src=…> */
  previewUrl: (imageId: string): string =>
    `${BASE_URL}/api/datasets/${imageId}/preview`,

  getSpectralProfile: (imageId: string, signal?: AbortSignal): Promise<SpectralProfileResponse> =>
    apiFetch(`/api/datasets/${imageId}/spectral-profile`, signal),

  getRoiAnalysis: (): Promise<RoiAnalysisResponse> =>
    apiFetch('/api/datasets/3079/roi-analysis'),

  getQuality: (imageId: string, signal?: AbortSignal): Promise<QualityMetricsResponse> =>
    apiFetch(`/api/datasets/${imageId}/quality`, signal),

  listReports: (): Promise<ReportSummary[]> =>
    apiFetch('/api/reports'),

  getReport: (reportId: string): Promise<ReportDetail> =>
    apiFetch(`/api/reports/${reportId}`),

  listPcaCubes: (): Promise<PcaCubeSummary[]> =>
    apiFetch('/api/pca/cubes'),

  getPcaSummary: (imageId: string): Promise<PcaCubeSummary> =>
    apiFetch(`/api/pca/${imageId}/summary`),

  getPcaExplainedVariance: (imageId: string): Promise<PcaExplainedVarianceResponse> =>
    apiFetch(`/api/pca/${imageId}/explained-variance`),

  getPcaLoadings: (imageId: string): Promise<PcaLoadingResponse> =>
    apiFetch(`/api/pca/${imageId}/loadings`),

  getPcaSpatialScores: (imageId: string, maxSize = 64): Promise<PcaSpatialScoresResponse> =>
    apiFetch(`/api/pca/${imageId}/spatial-scores?max_size=${maxSize}`),

  listClusteringCubes: (): Promise<ClusteringCubeSummary[]> =>
    apiFetch('/api/clustering/cubes'),

  getClusteringSummary: (imageId: string): Promise<ClusteringCubeSummary> =>
    apiFetch(`/api/clustering/${imageId}/summary`),

  getClusteringProfiles: (imageId: string, k = 3): Promise<ClusteringProfilesResponse> =>
    apiFetch(`/api/clustering/${imageId}/profiles?k=${k}`),

  getClusteringSpatialMap: (imageId: string, k = 3, maxSize = 64): Promise<ClusteringSpatialMapResponse> =>
    apiFetch(`/api/clustering/${imageId}/spatial-map?k=${k}&max_size=${maxSize}`),

  listModels: (): Promise<ModelEntry[]> =>
    apiFetch('/api/models'),

  getModelStatus: (): Promise<ModelStatus> =>
    apiFetch('/api/models/status'),

  getModel: (modelId: string, version?: string): Promise<ModelEntry & { versions: string[] }> =>
    apiFetch(`/api/models/${encodeURIComponent(modelId)}${version ? `?version=${encodeURIComponent(version)}` : ''}`),

  getModelEvaluation: (modelId: string, version?: string): Promise<ModelEvaluation> =>
    apiFetch(`/api/models/${encodeURIComponent(modelId)}/evaluation${version ? `?version=${encodeURIComponent(version)}` : ''}`),

  uploadDataset: async (file: File): Promise<unknown> => {
    const form = new FormData();
    form.append('file', file);
    const response = await fetch(`${BASE_URL}/api/uploads`, {
      method: 'POST',
      body: form,
      credentials: 'include',
    });
    const body = await response.json().catch(() => ({ detail: 'Upload failed' }));
    if (!response.ok) throw new Error(`API ${response.status}: ${JSON.stringify(body)}`);
    return body;
  },

  getUploadMetadata: (uploadId: string): Promise<unknown> =>
    apiFetch(`/api/uploads/${uploadId}/metadata`),

  deleteUpload: async (uploadId: string): Promise<void> => {
    const response = await fetch(`${BASE_URL}/api/uploads/${uploadId}`, {
      method: 'DELETE',
      credentials: 'include',
    });
    if (response.status === 409) {
      throw new Error('This upload is in use. Try deleting it again after the current operation finishes.');
    }
    if (response.status === 503) {
      throw new Error('The upload could not be removed. Try again later.');
    }
    if (!response.ok) throw new Error(`API ${response.status}: Could not delete upload`);
  },

  predict: async (modelId: string, uploadId: string): Promise<unknown> => {
    const response = await fetch(`${BASE_URL}/api/inference/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      credentials: 'include',
      body: JSON.stringify({ model_id: modelId, upload_id: uploadId }),
    });
    const body = await response.json().catch(() => ({ detail: 'Prediction unavailable' }));
    if (!response.ok) throw new Error(`API ${response.status}: ${JSON.stringify(body)}`);
    return body;
  },
};
