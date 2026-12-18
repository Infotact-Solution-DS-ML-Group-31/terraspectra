import { useEffect, useRef } from 'react';
import { ChevronLeft, ChevronRight } from 'lucide-react';
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { Card } from '../../components/Card';
import type { TemporalObservation, TemporalTimeline } from '../../types/temporalDemo';

const normalColor = '#26567c';
const stressColor = '#f1aa45';
const spectrumSeries = [
  { key: 'scene', label: 'Scene mean', color: '#c4b5fd' },
  { key: 'normal', label: 'Simulated-normal mean', color: '#22d3ee' },
  { key: 'stress', label: 'Simulated-stress mean', color: '#fbbf24' },
] as const;

export function DayControls({ timeline, index, onSelect }: {
  timeline: TemporalTimeline; index: number; onSelect: (index: number) => void;
}) {
  const days = timeline.historical_days;
  const buttonStyle = 'inline-flex min-h-10 items-center gap-1 rounded-md border border-slate-700 px-2 text-xs text-slate-200 hover:bg-slate-800 focus-visible:outline focus-visible:outline-cyan-400 disabled:opacity-40 sm:px-3 sm:text-sm';
  return (
    <Card className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <label htmlFor="simulation-day" className="text-sm text-slate-300">Simulation day</label>
          <p className="mt-0.5 text-xl font-semibold tabular-nums text-cyan-200">Day {days[index]}</p>
        </div>
        <p className="text-xs text-slate-400">Observation {index + 1} of {days.length}</p>
      </div>
      <input id="simulation-day" type="range" min={0} max={days.length - 1} step={1} value={index}
        aria-valuetext={`Simulation day ${days[index]}, observation ${index + 1} of ${days.length}`}
        className="w-full cursor-pointer accent-cyan-400 focus-visible:outline focus-visible:outline-offset-4 focus-visible:outline-cyan-400"
        onChange={(event) => onSelect(Number(event.currentTarget.value))} />
      <div className="flex justify-between px-1 text-xs tabular-nums text-slate-400" aria-hidden="true">
        {days.map((day, position) => <span key={day} className={position === index ? 'font-bold text-cyan-200' : ''}>{day}</span>)}
      </div>
      <div className="flex flex-wrap gap-2">
        <button className={buttonStyle} type="button" disabled={index === 0} onClick={() => onSelect(index - 1)}>
          <ChevronLeft size={15} aria-hidden="true" /> Previous observation
        </button>
        <button className={buttonStyle} type="button" disabled={index === days.length - 1} onClick={() => onSelect(index + 1)}>
          Next observation <ChevronRight size={15} aria-hidden="true" />
        </button>
      </div>
    </Card>
  );
}

function SceneMask({ observation }: { observation: TemporalObservation }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [height, width] = observation.scene_shape_hwc;
  const mask = observation.simulated_stress_mask;

  useEffect(() => {
    const drawing = canvas.current?.getContext('2d');
    if (!drawing) return;
    drawing.fillStyle = normalColor;
    drawing.fillRect(0, 0, width, height);
    drawing.fillStyle = stressColor;
    mask.forEach((row, y) => row.forEach((stress, x) => {
      if (stress) drawing.fillRect(x, y, 1, 1);
    }));
  }, [height, width, mask]);

  return (
    <figure className="w-full max-w-[16rem]">
      <canvas ref={canvas} width={width} height={height} role="img"
        aria-label={`Generated synthetic stress mask on day ${observation.simulation_day}, with ${observation.simulated_stress_pixel_count} stress pixels and ${observation.simulated_normal_pixel_count} normal pixels. Row zero is at the top and column zero is on the left.`}
        className="block h-auto w-full rounded-md border border-slate-700 [image-rendering:pixelated]" />
      <figcaption className="mt-2 text-xs text-slate-400">Row 0 at top · Column 0 at left</figcaption>
    </figure>
  );
}

export function HistoricalMask({ observation }: { observation: TemporalObservation }) {
  const [height, width] = observation.scene_shape_hwc;
  const counts = [
    ['Normal pixels', observation.simulated_normal_pixel_count.toLocaleString()],
    ['Stress pixels', observation.simulated_stress_pixel_count.toLocaleString()],
    ['Valid pixels', observation.valid_pixel_count.toLocaleString()],
    ['Stress coverage', `${(observation.simulated_stress_fraction * 100).toFixed(2)}%`],
  ];
  return (
    <Card className="grid min-w-0 gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(0,16rem)]">
      <div className="min-w-0 space-y-3">
        <div>
          <h3 className="font-semibold text-slate-100">Generated synthetic stress mask</h3>
          <p className="mt-1 break-words text-xs text-slate-400">{observation.scene_id} · Day {observation.simulation_day} · {height} × {width} pixels</p>
        </div>
        <dl className="grid grid-cols-2 gap-2">
          {counts.map(([label, value]) => <div key={label} className="rounded-md border border-slate-800 bg-slate-950/60 p-2.5">
            <dt className="text-xs text-slate-400">{label}</dt><dd className="mt-1 font-mono font-semibold text-cyan-200">{value}</dd>
          </div>)}
        </dl>
        <ul className="flex flex-wrap gap-x-4 gap-y-2 text-xs text-slate-200" aria-label="Historical mask legend">
          <li className="flex items-center gap-2"><span className="size-3 rounded-sm" style={{ background: normalColor }} aria-hidden="true" />Simulated normal</li>
          <li className="flex items-center gap-2"><span className="size-3 rounded-sm" style={{ background: stressColor }} aria-hidden="true" />Simulated stress</li>
        </ul>
        <p className="text-xs leading-relaxed text-slate-400">The procedural mask uses scene coordinates. Coverage is the share of valid scene pixels.</p>
      </div>
      <SceneMask observation={observation} />
    </Card>
  );
}

export function SpectralProgression({ observation }: { observation: TemporalObservation }) {
  const normal = observation.mean_simulated_normal_spectrum;
  const stress = observation.mean_simulated_stress_spectrum;
  const values = observation.mean_spectrum.map((scene, band) => ({ band, scene, normal: normal?.[band] ?? null, stress: stress?.[band] ?? null }));
  const lastBand = values.length - 1;
  return (
    <section id="temporal-spectra" aria-labelledby="temporal-spectra-heading" className="min-w-0 scroll-mt-36 space-y-3">
      <h2 id="temporal-spectra-heading" className="text-xl font-semibold">Spectral progression</h2>
      <Card className="min-w-0 space-y-4">
        <p className="text-sm text-slate-300">Day {observation.simulation_day} · {values.length} zero-based band indices · Dimensionless simulated values</p>
        <ul className="flex flex-wrap gap-x-4 gap-y-2 text-xs text-slate-200" aria-label="Spectral curve legend">
          {spectrumSeries.map(({ key, color, label }) => <li key={key} className="flex items-center gap-2">
            <span aria-hidden="true" className="h-0.5 w-4" style={{ background: color }} />
            {label}{values.every((point) => point[key] === null) && ' · Unavailable'}
          </li>)}
        </ul>
        <figure className="h-60 overflow-hidden sm:h-72" aria-label={`Mean spectra for day ${observation.simulation_day}`}>
          <ResponsiveContainer width="100%" height="100%" minWidth={0}>
            <LineChart data={values} margin={{ left: 0, right: 12, top: 8, bottom: 0 }} accessibilityLayer>
              <CartesianGrid vertical={false} stroke="#263449" />
              <XAxis dataKey="band" type="number" domain={[0, lastBand]} interval="preserveStartEnd"
                ticks={[0, ...[0.25, 0.5, 0.75].map((fraction) => Math.round(lastBand * fraction)), lastBand]}
                tick={{ fill: '#cbd5e1', fontSize: 11 }} />
              <YAxis width={44} domain={['auto', 'auto']} tick={{ fill: '#cbd5e1', fontSize: 11 }} />
              <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155' }}
                labelFormatter={(band) => `Band ${band}`} formatter={(value: number) => value.toFixed(5)} />
              {spectrumSeries.map(({ key, label, color }) => <Line key={key} dataKey={key} name={label} stroke={color}
                strokeWidth={2} dot={false} isAnimationActive={false} />)}
            </LineChart>
          </ResponsiveContainer>
        </figure>
        <details className="border-t border-slate-800 pt-3 text-xs text-slate-300">
          <summary className="cursor-pointer font-medium focus-visible:outline focus-visible:outline-cyan-400">View spectral values</summary>
          <div role="region" aria-label="Spectral values by band" tabIndex={0} className="mt-2 max-h-56 overflow-auto focus-visible:outline focus-visible:outline-cyan-400">
            <table className="w-full text-left tabular-nums">
              <thead><tr><th scope="col" className="p-2">Band</th>{spectrumSeries.map(({ key, label }) => <th key={key} scope="col" className="p-2">{label}</th>)}</tr></thead>
              <tbody>{values.map(({ band, scene, normal, stress }) => <tr key={band} className="border-t border-slate-800">
                <th scope="row" className="p-2">{band}</th>
                {[scene, normal, stress].map((value, index) => <td className="p-2" key={spectrumSeries[index].key}>{value?.toFixed(5) ?? 'Unavailable'}</td>)}
              </tr>)}</tbody>
            </table>
          </div>
        </details>
      </Card>
    </section>
  );
}
