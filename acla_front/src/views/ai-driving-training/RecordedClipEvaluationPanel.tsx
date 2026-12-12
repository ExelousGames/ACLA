import { useId, useState } from 'react';
import type { RecordedClipEvaluation, RecordedClipPlanStep, RecordedClipPlanValue } from './driving-recorded-evaluation';
import './RecordedClipEvaluationPanel.css';

type Metric = {
    label: string;
    unit: string;
    value: (step: RecordedClipPlanValue) => number | null;
    control?: true;
    nonnegative?: true;
};

const controlMetrics: readonly Metric[] = [
    { label: 'Pedal', unit: '%', value: ({ pedal }) => pedal * 100, control: true },
    { label: 'Steering', unit: '%', value: ({ steering }) => steering * 100, control: true },
    { label: 'Speed', unit: 'km/h', value: ({ speedKmh }) => speedKmh, nonnegative: true },
];
const velocityMetrics: readonly Metric[] = [
    { label: 'Lateral velocity', unit: 'm/s', value: ({ localVelocityMps }) => localVelocityMps?.[0] ?? null },
    { label: 'Forward velocity', unit: 'm/s', value: ({ localVelocityMps }) => localVelocityMps?.[1] ?? null },
    { label: 'Vertical velocity', unit: 'm/s', value: ({ localVelocityMps }) => localVelocityMps?.[2] ?? null },
];
const metrics = [...controlMetrics, ...velocityMetrics];
const chart = { width: 360, height: 173, left: 52, right: 342, top: 13, bottom: 130 };
const numberFormat = new Intl.NumberFormat(undefined, { maximumFractionDigits: 3 });
const formatNumber = (value: number) => numberFormat.format(Math.abs(value) < 0.0005 ? 0 : value);
const metricLabel = (metric: Metric) => `${metric.label} (${metric.unit})`;

type Point = { timeSeconds: number; predicted: number | null; recorded: number | null };

function metricValue(metric: Metric, step: RecordedClipPlanValue | null) {
    const value = step ? metric.value(step) : null;
    return value !== null && Number.isFinite(value) ? value : null;
}

function tickStep(span: number, intervals: number) {
    const target = span / intervals;
    const power = 10 ** Math.floor(Math.log10(target));
    return ([1, 2, 2.5, 5, 10].find(factor => factor * power >= target) ?? 10) * power;
}

function valueAxis(points: readonly Point[], metric: Metric) {
    if (metric.control) return { min: -100, max: 100, interval: 50 };
    const values = points.flatMap(({ predicted, recorded }) =>
        [predicted, recorded].filter((value): value is number => value !== null));
    const low = values.length ? Math.min(...values) : 0;
    const high = values.length ? Math.max(...values) : 0;
    const padding = Math.max(0.1, (high - low) * 0.08);
    const interval = tickStep(high - low + 2 * padding, 4);
    const min = metric.nonnegative ? Math.max(0, Math.floor((low - padding) / interval) * interval)
        : Math.floor((low - padding) / interval) * interval;
    const max = Math.ceil((high + padding) / interval) * interval;
    return { min, max, interval };
}

function plotPath(points: readonly Point[], series: 'predicted' | 'recorded',
    x: (time: number) => number, y: (value: number) => number) {
    let command = 'M';
    let path = '';
    for (const point of points) {
        const value = point[series];
        if (value === null) {
            command = 'M';
            continue;
        }
        path += `${command}${x(point.timeSeconds)},${y(value)} `;
        command = 'L';
    }
    return path;
}

function ForecastChart({ metric, steps, horizon }: {
    metric: Metric;
    steps: readonly RecordedClipPlanStep[];
    horizon: number;
}) {
    const titleId = useId();
    const points = steps.map(({ timeSeconds, predicted, recorded }) => ({
        timeSeconds, predicted: metricValue(metric, predicted), recorded: metricValue(metric, recorded),
    }));
    const axis = valueAxis(points, metric);
    const x = (time: number) => chart.left + (time / horizon) * (chart.right - chart.left);
    const y = (value: number) => chart.bottom - ((value - axis.min) / (axis.max - axis.min)) * (chart.bottom - chart.top);
    const xInterval = tickStep(horizon, 5);
    const times = Array.from({ length: Math.floor(horizon / xInterval + 1e-9) + 1 }, (_, index) => index * xInterval);
    const ticks = Array.from({ length: Math.round((axis.max - axis.min) / axis.interval) + 1 },
        (_, index) => axis.min + index * axis.interval);

    return <figure className="recorded-clip-evaluation-graph">
        <figcaption>
            <span id={titleId}>{metricLabel(metric)}</span>
            {!points.some(({ recorded }) => recorded !== null) && <small>Recorded data unavailable</small>}
        </figcaption>
        <svg role="img" aria-labelledby={titleId} viewBox={`0 0 ${chart.width} ${chart.height}`}>
            {ticks.map((value, index) => <g key={index}>
                <line className="recorded-clip-evaluation-gridline" x1={chart.left} x2={chart.right} y1={y(value)} y2={y(value)} />
                <text textAnchor="end" x={chart.left - 8} y={y(value)} dy=".35em">{formatNumber(value)}</text>
            </g>)}
            {times.map((time, index) => <g key={index}>
                <line className="recorded-clip-evaluation-gridline" x1={x(time)} x2={x(time)} y1={chart.top} y2={chart.bottom} />
                <text textAnchor="middle" x={x(time)} y={chart.bottom + 17}>{formatNumber(time)}</text>
            </g>)}
            <text textAnchor="middle" x={(chart.left + chart.right) / 2} y={chart.height - 7}>Forecast time (s)</text>
            {(['predicted', 'recorded'] as const).map(series => <g key={series} data-series={series}>
                <path d={plotPath(points, series, x, y)} />
                {points.map((point, index) => {
                    const value = point[series];
                    if (value === null) return null;
                    const label = series === 'predicted' ? 'Kestrel' : 'Recorded';
                    return <circle key={index} cx={x(point.timeSeconds)} cy={y(value)} r={series === 'predicted' ? 2.5 : 1.8}>
                        <title>{label} {formatNumber(value)} {metric.unit} at {formatNumber(point.timeSeconds)} s</title>
                    </circle>;
                })}
            </g>)}
        </svg>
    </figure>;
}

function ActionPlanValues({ steps }: { steps: readonly RecordedClipPlanStep[] }) {
    return <details className="recorded-clip-evaluation-values">
        <summary>Action plan values</summary>
        <div className="recorded-clip-evaluation-table" role="region" tabIndex={0} aria-label="Scrollable action plan values">
            <table aria-label="Forecast and recorded values by step">
                <thead>
                    <tr>
                        <th scope="col" rowSpan={2}>Forecast time (s)</th>
                        <th scope="colgroup" colSpan={metrics.length + 1}>Kestrel action plan</th>
                        <th scope="colgroup" colSpan={metrics.length}>Recorded clip</th>
                    </tr>
                    <tr>
                        {metrics.map(metric => <th key={metric.label} scope="col">{metricLabel(metric)}</th>)}
                        <th scope="col">Direction</th>
                        {metrics.map(metric => <th key={metric.label} scope="col">{metricLabel(metric)}</th>)}
                    </tr>
                </thead>
                <tbody>{steps.map(({ timeSeconds, predicted, recorded }, index) => <tr key={index}>
                    <th scope="row">{formatNumber(timeSeconds)}</th>
                    {metrics.map(metric => {
                        const value = metricValue(metric, predicted);
                        return <td key={metric.label}>{value === null ? '—' : formatNumber(value)}</td>;
                    })}
                    <td>{predicted.gear < 0 ? 'Reverse' : 'Forward'}</td>
                    {metrics.map(metric => {
                        const value = metricValue(metric, recorded);
                        return <td key={metric.label}>{value === null ? '—' : formatNumber(value)}</td>;
                    })}
                </tr>)}</tbody>
            </table>
        </div>
    </details>;
}

export default function RecordedClipEvaluationPanel({ evaluation }: { evaluation?: RecordedClipEvaluation | null }) {
    const titleId = useId();
    const [selection, setSelection] = useState<{ clipId: string; issuedAtSeconds?: number }>();
    const clips = evaluation?.clips ?? [];
    const clip = clips.find(({ id }) => id === selection?.clipId) ?? clips.find(({ plans }) => plans.length) ?? clips[0];
    const plan = clip?.plans.find(({ issuedAtSeconds }) => issuedAtSeconds === selection?.issuedAtSeconds) ?? clip?.plans[0];
    const steps = plan?.steps ?? [];
    const horizon = Math.max(...steps.map(({ timeSeconds }) => timeSeconds), 0) || 1;
    const referenceSteps = steps.filter(({ recorded }) => recorded !== null).length;
    const trajectorySteps = steps.filter(({ recorded }) => recorded?.localVelocityMps != null).length;

    return <section className="driving-card recorded-clip-evaluation" aria-labelledby={titleId}>
        <h2 id={titleId}>Clip evaluation</h2>
        {clip && <div className="recorded-clip-evaluation-filters">
            <label>
                Clip
                <select value={clip.id} onChange={event => setSelection({ clipId: event.currentTarget.value })}>
                    {clips.map(({ id, title }) => <option key={id} value={id}>{title}</option>)}
                </select>
            </label>
            {plan && <label>
                Plan start
                <select value={plan.issuedAtSeconds}
                    onChange={event => setSelection({ clipId: clip.id, issuedAtSeconds: Number(event.currentTarget.value) })}>
                    {clip.plans.map(({ issuedAtSeconds }) => <option key={issuedAtSeconds} value={issuedAtSeconds}>
                        {formatNumber(issuedAtSeconds)} s
                    </option>)}
                </select>
            </label>}
        </div>}
        {steps.length ? <>
            <p className="recorded-clip-evaluation-context">
                {steps.length.toLocaleString()} forecast steps · {referenceSteps.toLocaleString()} with recorded controls and speed · {trajectorySteps.toLocaleString()} with trajectory velocity
            </p>
            <ul className="recorded-clip-evaluation-legend" aria-label="Forecast comparison legend">
                <li data-series="predicted">Kestrel prediction</li>
                <li data-series="recorded">Recorded clip</li>
            </ul>
            <div className="recorded-clip-evaluation-graphs">
                {controlMetrics.map(metric => <ForecastChart key={metric.label} metric={metric} steps={steps} horizon={horizon} />)}
            </div>
            <p className="recorded-clip-evaluation-context">Negative pedal values mean braking. Negative steering values mean left steering.</p>
            <h3>Local velocity</h3>
            <p className="recorded-clip-evaluation-context">
                Recorded local velocity comes from the clip trajectory. Gaps indicate missing reference data.
            </p>
            <div className="recorded-clip-evaluation-graphs">
                {velocityMetrics.map(metric => <ForecastChart key={metric.label} metric={metric} steps={steps} horizon={horizon} />)}
            </div>
            <ActionPlanValues steps={steps} />
        </> : <p className="recorded-clip-evaluation-context">
            {clip ? 'This clip has no evaluable forecasts.' : 'No clip forecasts are available.'}
        </p>}
    </section>;
}
