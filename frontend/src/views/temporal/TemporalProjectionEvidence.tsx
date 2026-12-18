import { CartesianGrid, Line, LineChart, ReferenceArea, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { Card } from '../../components/Card';
import type { TemporalEvaluation, TemporalObservation, TemporalProjection, TemporalTimeline } from '../../types/temporalDemo';

const series = [
  { key: 'history', name: 'Generated history', color: '#22d3ee', dash: undefined },
  { key: 'trend', name: 'Linear trend projection', color: '#34d399', dash: '6 4' },
  { key: 'persistence', name: 'Persistence baseline', color: '#c4b5fd', dash: '2 4' },
  { key: 'observed', name: 'Held-out generated observations', color: '#fbbf24', dash: undefined },
] as const;

const percent = (value: number) => `${(value * 100).toFixed(2)}%`;
const fraction = (value: number) => value.toFixed(6);
const axisTick = { fill: '#cbd5e1', fontSize: 11 };

export function ProjectionChart({ timeline, projection, evaluation, history, failed, onRetry }: {
  timeline: TemporalTimeline;
  projection: TemporalProjection;
  evaluation: TemporalEvaluation;
  history: ReadonlyMap<number, TemporalObservation>;
  failed: boolean;
  onRetry: () => void;
}) {
  const origin = projection.forecast_origin_day;
  const schedule = [...timeline.historical_days, ...projection.predictions.map((row) => row.simulation_day)];
  const peak = Math.max(
    ...Array.from(history.values(), (frame) => frame.simulated_stress_fraction),
    ...evaluation.results.flatMap((row) => [row.trend_fraction, row.persistence_fraction, row.observed_stress_fraction]),
  );
  const scaleSteps = Math.min(10, Math.max(2, Math.floor(peak * 10) + 1));
  const coverageTicks = Array.from({ length: scaleSteps + 1 }, (_, index) => index / 10);
  const chart = [
    ...timeline.historical_days.map((day) => ({ day, history: history.get(day)?.simulated_stress_fraction ?? null })),
    ...projection.predictions.map((point, index) => ({
      day: point.simulation_day, trend: point.trend_fraction, persistence: point.persistence_fraction,
      observed: evaluation.results[index].observed_stress_fraction,
    })),
  ];
  return (
    <section id="temporal-projection" aria-labelledby="temporal-projection-heading" className="min-w-0 scroll-mt-36 space-y-3">
      <h2 id="temporal-projection-heading" className="text-xl font-semibold">Synthetic stress projection</h2>
      <Card className="min-w-0 space-y-4 sm:p-5">
        <div className="flex flex-wrap justify-between gap-2 text-sm text-slate-300">
          <p>Fitted on simulation days {projection.fitting_days.join(', ')}.</p>
          <p className="font-semibold text-cyan-200">Forecast origin · Day {origin}</p>
        </div>
        <ul aria-label="Projection series" className="flex flex-wrap gap-x-4 gap-y-2 text-xs text-slate-200">
          {series.map(({ key, name, color, dash }) => <li key={key} className="flex items-center gap-2">
            <span aria-hidden="true" className={key === 'observed' ? 'size-2 rounded-full' : 'w-5 border-t-2'}
              style={key === 'observed' ? { backgroundColor: color } : { borderColor: color, borderTopStyle: dash ? 'dashed' : 'solid' }} />{name}
          </li>)}
        </ul>
        {history.size < timeline.historical_days.length && <div className="text-xs text-slate-300" role="status">
          {failed ? <><span>Some historical points are unavailable. </span><button type="button" onClick={onRetry} className="font-semibold text-cyan-300 underline">Retry observations</button></>
            : 'Loading historical points…'}
        </div>}
        <figure className="min-w-0" aria-label="Simulated stress coverage by simulation day">
          <figcaption className="mb-1 text-xs text-slate-400">Simulated stress coverage (%) · Shaded region follows the forecast origin</figcaption>
          <div className="h-64 overflow-hidden sm:h-80">
            <ResponsiveContainer width="100%" height="100%" minWidth={0}>
              <LineChart data={chart} margin={{ left: 0, right: 16, top: 15, bottom: 0 }} accessibilityLayer>
                <CartesianGrid stroke="#263449" vertical={false} />
                <XAxis dataKey="day" type="number" domain={[schedule[0], schedule[schedule.length - 1]]}
                  ticks={schedule} interval="preserveStartEnd" tick={axisTick} />
                <YAxis width={44} domain={[0, scaleSteps / 10]} ticks={coverageTicks}
                  tick={axisTick} tickFormatter={(value: number) => `${Math.round(value * 100)}%`} />
                <ReferenceArea x1={origin} x2={schedule[schedule.length - 1]} fill="#4c569c" fillOpacity={0.16} />
                <ReferenceLine x={origin} stroke="#fbbf24" strokeDasharray="5 4" />
                <Tooltip labelFormatter={(day) => `Simulation day ${day}`}
                  formatter={percent} contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155' }} />
                {series.map(({ key, name, color, dash }) => <Line key={key} dataKey={key} name={name}
                  stroke={key === 'observed' ? 'none' : color} strokeDasharray={dash} strokeWidth={2}
                  dot={{ r: key === 'observed' ? 5 : 3, fill: color, stroke: '#0f172a', strokeWidth: 1 }} isAnimationActive={false} />)}
              </LineChart>
            </ResponsiveContainer>
          </div>
          <p className="text-center text-xs text-slate-400">Simulation day</p>
        </figure>
      </Card>
    </section>
  );
}

export function ProjectionEvaluation({ evaluation }: { evaluation: TemporalEvaluation }) {
  const { trend, persistence } = evaluation.metrics;
  const improvement = persistence.mae > 0 && trend.mae < persistence.mae ? (1 - trend.mae / persistence.mae) * 100 : null;
  const underestimated = evaluation.results.every((row) => row.trend_signed_error < 0 && row.persistence_signed_error < 0);
  const increasingErrors = evaluation.results.every((row, index, rows) => index === 0 ||
    (row.trend_absolute_error > rows[index - 1].trend_absolute_error && row.persistence_absolute_error > rows[index - 1].persistence_absolute_error));
  const cell = 'px-2 py-2.5 sm:px-3';
  return (
    <section id="temporal-evaluation" aria-labelledby="temporal-evaluation-heading" className="min-w-0 scroll-mt-36 space-y-3">
      <h2 id="temporal-evaluation-heading" className="text-xl font-semibold">Held-out synthetic evaluation</h2>
      <Card className="min-w-0 space-y-4 sm:p-5">
        <p className="text-sm leading-relaxed text-slate-300">
          {improvement === null ? null : `The linear trend outperformed persistence in this simulation, with ${improvement.toFixed(2)}% lower MAE. `}
          {underestimated && 'Both methods underestimated simulated stress. '}
          {increasingErrors && 'Absolute error increased with horizon for both methods. '}
          The holdout came from the same generated sequence. This comparison establishes no real disease forecasting accuracy.
        </p>
        <div className="grid gap-2 sm:grid-cols-2">
          {([{ name: 'Linear trend', metrics: trend }, { name: 'Persistence', metrics: persistence }]).map(({ name, metrics }) => (
            <div key={name} className="min-w-0 rounded-md border border-slate-800 bg-slate-950/60 p-3">
              <h3 className="text-sm font-semibold text-slate-100">{name}</h3>
              <dl className="mt-2 grid grid-cols-2 gap-2 text-xs xl:grid-cols-3">
                {([['MAE', metrics.mae], ['RMSE', metrics.rmse], ['Mean signed error', metrics.mean_signed_error]] as const).map(([label, value]) => (
                  <div key={label}><dt className="text-slate-400">{label}</dt><dd className="mt-1 font-mono font-semibold text-cyan-200">{fraction(value)}</dd></div>
                ))}
              </dl>
            </div>
          ))}
        </div>
        <p className="text-xs text-slate-400">Metrics and table values use fraction units. Signed error is predicted minus observed.</p>
        <div role="region" aria-label="Scrollable per-horizon evaluation table" tabIndex={0} className="overflow-x-auto rounded focus-visible:outline focus-visible:outline-cyan-400">
          <table className="w-full min-w-[700px] text-left text-xs tabular-nums">
            <caption className="sr-only">Synthetic observations, projections and fraction errors by horizon</caption>
            <thead className="bg-slate-800/70 text-slate-300"><tr>
              {['Horizon', 'Day', 'Observed', 'Trend', 'Persistence', 'Trend signed', 'Trend absolute', 'Persistence signed', 'Persistence absolute'].map((label) => (
                <th key={label} scope="col" className={cell}>{label}</th>
              ))}
            </tr></thead>
            <tbody>{evaluation.results.map((point) => (
              <tr key={point.simulation_day} className="border-t border-slate-800">
                <th scope="row" className={cell}>{point.horizon_days} days</th><td className={cell}>{point.simulation_day}</td>
                {[point.observed_stress_fraction, point.trend_fraction, point.persistence_fraction, point.trend_signed_error,
                  point.trend_absolute_error, point.persistence_signed_error, point.persistence_absolute_error].map((value, index) => (
                  <td key={index} className={cell}>{fraction(value)}</td>
                ))}
              </tr>
            ))}</tbody>
          </table>
        </div>
      </Card>
    </section>
  );
}
