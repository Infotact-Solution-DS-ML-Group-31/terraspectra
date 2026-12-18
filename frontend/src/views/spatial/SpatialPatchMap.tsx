import { useEffect, useState } from 'react';
import { clsx } from 'clsx';
import { Grid3X3, ImageOff, RotateCw } from 'lucide-react';
import { ApiError, api } from '../../api/client';
import { Card } from '../../components/Card';
import type { SpatialClass, SpatialDemoMap } from '../../types/spatialDemo';
import { classLabels, percent } from './SpatialModelEvidence';

const classColors: Record<SpatialClass, string> = {
  simulated_normal: '#26567c',
  simulated_stress: '#f1aa45',
};
const unscoredColor = '#334155';
const classText = { simulated_normal: 'Normal', simulated_stress: 'Stress' } as const;
const buttonClass = 'rounded-md border border-slate-700 px-3 py-1.5 text-sm text-slate-200 hover:bg-slate-800 focus-visible:outline focus-visible:outline-2 focus-visible:outline-cyan-400';

export function EvidenceRetry({ onRetry, children = 'Retry' }: { onRetry: () => void; children?: string }) {
  return (
    <button type="button" onClick={onRetry} className={`${buttonClass} inline-flex items-center gap-2`}>
      <RotateCw size={14} aria-hidden="true" /> {children}
    </button>
  );
}

function PredictionImage() {
  const [attempt, setAttempt] = useState(0);
  return <PredictionImageRequest key={attempt} onRetry={() => setAttempt((current) => current + 1)} />;
}

function PredictionImageRequest({ onRetry }: { onRetry: () => void }) {
  const [src, setSrc] = useState<string>();
  const [loaded, setLoaded] = useState(false);
  const [error, setError] = useState<string>();

  useEffect(() => {
    const controller = new AbortController();
    let objectUrl: string | undefined;
    async function load() {
      try {
        const image = await api.getSpatialDemoImage({ signal: controller.signal });
        if (controller.signal.aborted) return;
        if (image.type !== 'image/png' || !image.size) {
          setError('The prediction image response did not contain a valid PNG.');
          return;
        }
        objectUrl = URL.createObjectURL(image);
        setSrc(objectUrl);
      } catch (caught) {
        if (controller.signal.aborted) return;
        setError(caught instanceof ApiError && caught.status === 503
          ? 'Verified prediction image unavailable (HTTP 503).'
          : 'Could not load the verified prediction image.');
      }
    }
    void load();
    return () => {
      controller.abort();
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, []);

  return (
    <figure className="space-y-3">
      <h3 className="font-semibold text-slate-100">Verified experiment image</h3>
      {!loaded && !error && <p role="status" className="rounded-md bg-slate-950 p-4 text-sm text-slate-400">Loading prediction image…</p>}
      {error && (
        <div className="space-y-2 rounded-md border border-slate-800 bg-slate-950 p-4">
          <p role="alert" className="flex gap-2 text-sm text-rose-300"><ImageOff size={16} className="shrink-0" aria-hidden="true" />{error}</p>
          <EvidenceRetry onRetry={onRetry}>Retry image</EvidenceRetry>
        </div>
      )}
      {src && !error && (
        <img src={src} onLoad={() => setLoaded(true)} onError={() => setError('The prediction PNG could not be decoded.')}
          className={clsx('w-full rounded-md', !loaded && 'hidden')}
          alt="Saved four-panel figure showing the synthetic input, procedural pixel mask, simulated-stress scores and predicted classes for the visualization scene."
        />
      )}
      <figcaption className="text-xs leading-relaxed text-slate-400">
        The saved PNG includes the generator’s pixel mask. Patch-level ground truth is unavailable in the structured evidence.
      </figcaption>
    </figure>
  );
}

type PatchPosition = { row: number; col: number };

export function SpatialPatchMap({ map, architecture }: { map: SpatialDemoMap; architecture: string }) {
  const [mode, setMode] = useState<'class' | 'score'>('class');
  const [selected, setSelected] = useState<PatchPosition>({ row: 0, col: 0 });
  const [hovered, setHovered] = useState<PatchPosition>();
  const [focused, setFocused] = useState<PatchPosition>();
  const [rows, cols] = map.patch_grid_shape;
  const [height, width] = map.scene_shape_hwc;
  const [patchHeight, patchWidth] = map.patch_size;
  const stressIndex = map.class_order.indexOf('simulated_stress');
  const normalIndex = map.class_order.indexOf('simulated_normal');
  const hasScores = map.class_probability_grid.some((row) => row.some((pair) => pair !== null));
  const displayScore = mode === 'score' && hasScores;
  const active = hovered ?? focused ?? selected;
  const activeId = map.class_grid[active.row][active.col];
  const activeClass = activeId === map.unscored_class_value ? undefined : map.class_mapping[activeId];
  const activeScores = map.class_probability_grid[active.row][active.col];
  const firstRow = active.row * patchHeight;
  const firstCol = active.col * patchWidth;

  return (
    <section aria-labelledby="spatial-map-heading" className="space-y-3">
      <h2 id="spatial-map-heading" className="text-xl font-semibold">Spatial patch classification</h2>
      <Card className="space-y-3 sm:p-5">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
          <h3 className="inline-flex items-center gap-2 break-all text-sm font-semibold text-slate-100">
            <Grid3X3 size={16} className="shrink-0 text-cyan-400" aria-hidden="true" /> {map.scene_id}
          </h3>
          <span className="text-xs text-slate-400">{architecture} · Separate visualization scene</span>
        </div>
        <dl className="grid grid-cols-2 gap-3 rounded-md bg-slate-950/60 p-3 text-xs sm:grid-cols-3 xl:grid-cols-5">
          <div><dt className="text-slate-400">Scene (H × W)</dt><dd className="mt-1 font-medium">{height} × {width} pixels</dd></div>
          <div><dt className="text-slate-400">Patch (H × W)</dt><dd className="mt-1 font-medium">{patchHeight} × {patchWidth} pixels</dd></div>
          <div><dt className="text-slate-400">Scored patches</dt><dd className="mt-1 font-medium">{map.scored_patch_count} of {map.full_patch_count}</dd></div>
          <div><dt className="text-slate-400">Pixel footprint covered</dt><dd className="mt-1 font-medium">{map.covered_pixel_count.toLocaleString()} of {(height * width).toLocaleString()}</dd></div>
          <div><dt className="text-slate-400">Predicted patch counts</dt><dd className="mt-1 font-medium">{map.predicted_class_counts.simulated_normal} normal · {map.predicted_class_counts.simulated_stress} stress</dd></div>
        </dl>
        <p className="text-xs leading-relaxed text-slate-400">The scene uses zero-based scene coordinates without georeferencing. Each grid cell represents one non-overlapping source patch.</p>
      </Card>
      <div className="grid min-w-0 items-start gap-3 lg:grid-cols-2">
        <Card className="min-w-0 space-y-3 sm:p-5">
          <div className="flex flex-wrap gap-2" role="group" aria-label="Patch display mode">
            <button type="button" className={clsx(buttonClass, !displayScore && 'border-cyan-400 bg-cyan-500/15 text-cyan-200')}
              aria-pressed={!displayScore} onClick={() => setMode('class')}>Predicted class</button>
            {hasScores && <button type="button" className={clsx(buttonClass, displayScore && 'border-cyan-400 bg-cyan-500/15 text-cyan-200')}
              aria-pressed={displayScore} onClick={() => setMode('score')}>Simulated-stress score</button>}
          </div>
          {displayScore ? (
            <div className="flex flex-wrap items-center gap-2 text-xs text-slate-300">
              <span>0%</span><span aria-hidden="true" className="h-2 w-24 rounded-full bg-gradient-to-r from-slate-800 to-[#f1aa45]" /><span>100%</span>
              <span>Simulated-stress model score</span>
            </div>
          ) : (
            <ul className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-slate-300" aria-label="Predicted class legend">
              {map.class_order.map((name) => (
                <li key={name} className="flex items-center gap-1.5">
                  <span className="h-3 w-3 rounded-sm" style={{ backgroundColor: classColors[name] }} aria-hidden="true" />
                  {classLabels[name]}
                </li>
              ))}
            </ul>
          )}
          {!hasScores && <p className="text-xs text-slate-400">Model scores unavailable for this scene.</p>}
          <div className="grid w-full max-w-md gap-1" style={{ gridTemplateColumns: `auto repeat(${cols}, minmax(0, 1fr))` }}
            role="group" aria-label={`${rows} by ${cols} patch grid`} onMouseLeave={() => setHovered(undefined)}>
            <span className="sr-only">Column numbers are shown across the top. Row numbers run down the left.</span>
            <span aria-hidden="true" />
            {Array.from({ length: cols }, (_, col) => <span className="pb-1 text-center text-xs text-slate-400" key={col} aria-hidden="true">{col}</span>)}
            {map.class_grid.map((row, rowIndex) => (
              <div key={rowIndex} className="contents">
                <span className="self-center pr-1 text-xs text-slate-400" aria-hidden="true">{rowIndex}</span>
                {row.map((id, col) => {
                  const position = { row: rowIndex, col };
                  const name = id === map.unscored_class_value ? undefined : map.class_mapping[id];
                  const score = map.class_probability_grid[rowIndex][col]?.[stressIndex];
                  const isActive = rowIndex === active.row && col === active.col;
                  const backgroundColor = displayScore ? unscoredColor : name ? classColors[name] : unscoredColor;
                  const darkText = displayScore ? score != null && score >= 0.46 : name === 'simulated_stress';
                  return (
                    <button type="button" key={col} data-row={rowIndex} data-column={col}
                      aria-label={`Patch row ${rowIndex}, column ${col}, ${name ? classLabels[name] : 'unscored'}${displayScore ? `, stress score ${percent(score)}` : ''}`}
                      aria-pressed={rowIndex === selected.row && col === selected.col}
                      onMouseEnter={() => setHovered(position)} onFocus={() => { setFocused(position); setHovered(undefined); }}
                      onBlur={() => setFocused(undefined)} onClick={() => setSelected(position)}
                      style={{ backgroundColor, backgroundImage: displayScore && score != null
                        ? `linear-gradient(rgb(241 170 69 / ${score}), rgb(241 170 69 / ${score}))` : undefined }}
                      className={clsx('relative min-h-11 min-w-0 rounded border px-0.5 text-[10px] font-semibold tabular-nums sm:text-xs',
                        isActive ? 'border-white' : 'border-transparent', darkText ? 'text-black' : 'text-white',
                        'focus-visible:z-10 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-cyan-300')}>
                      {displayScore ? (score == null ? '—' : percent(score)) : name ? classText[name] : '—'}
                    </button>
                  );
                })}
              </div>
            ))}
          </div>
          <p className="text-xs text-slate-400">Hover or focus a patch to inspect it. Select a patch to keep its details visible.</p>
          <div aria-live="polite" aria-atomic="true" className="space-y-2 rounded-md border border-slate-800 bg-slate-950/60 p-3 text-xs">
            <h4 className="text-sm font-semibold text-slate-100">Row {active.row}, column {active.col}</h4>
            <dl className="grid grid-cols-2 gap-x-2 gap-y-2 text-slate-200">
              <div><dt className="text-slate-400">Predicted class</dt><dd>{activeClass ? classLabels[activeClass] : 'Unavailable'}</dd></div>
              <div><dt className="text-slate-400">Patch coverage</dt><dd>{map.patch_coverage[active.row][active.col] ? `Scored · ${patchHeight * patchWidth} pixels` : 'Unscored'}</dd></div>
              <div><dt className="text-slate-400">Simulated-normal score</dt><dd>{percent(activeScores?.[normalIndex])}</dd></div>
              <div><dt className="text-slate-400">Simulated-stress score</dt><dd>{percent(activeScores?.[stressIndex])}</dd></div>
            </dl>
            <p className="text-slate-400">Source pixels · rows {firstRow}–{firstRow + patchHeight - 1}, columns {firstCol}–{firstCol + patchWidth - 1}</p>
          </div>
        </Card>
        <Card className="min-w-0 sm:p-5">
          <PredictionImage />
          <p className="mt-3 text-xs leading-relaxed text-slate-400">{map.display_semantics}</p>
        </Card>
      </div>
    </section>
  );
}
