import { useEffect, useId, useState } from 'react';
import { DrivingPlanScorePanel } from './DrivingPlanScorePanel';
import type { RecordedClipPlan, RecordedClipPlanStep, RecordedClipPlanValue } from './driving-recorded-evaluation';
import type { SavedPlanReference, SavedRecordedEvaluation } from './driving-validation-file';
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
const trajectoryChart = { width: 360, height: 320, left: 64, right: 310, top: 16, bottom: 262 };
const forecastSeries = ['predicted', 'recorded'] as const;
const numberFormat = new Intl.NumberFormat(undefined, { maximumFractionDigits: 3 });
const formatNumber = (value: number) => numberFormat.format(Math.abs(value) < 0.0005 ? 0 : value);
const metricLabel = (metric: Metric) => `${metric.label} (${metric.unit})`;

type Point = { timeSeconds: number; predicted: number | null; recorded: number | null };
type ChartPoint = readonly [x: number, y: number];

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

function plotPath(points: readonly (ChartPoint | null)[]) {
    let command = 'M';
    let path = '';
    for (const point of points) {
        if (point === null) {
            command = 'M';
            continue;
        }
        path += `${command}${point[0]},${point[1]} `;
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
            {forecastSeries.map(series => {
                const projected = points.map(({ timeSeconds, [series]: value }) =>
                    value === null ? null : [x(timeSeconds), y(value)] as const);
                const label = series === 'predicted' ? 'Kestrel' : 'Recorded';
                return <g key={series} data-series={series}>
                    <path d={plotPath(projected)} />
                    {points.map(({ timeSeconds, [series]: value }, index) => {
                        const position = projected[index];
                        if (value === null || !position) return null;
                        return <circle key={index} cx={position[0]} cy={position[1]} r={series === 'predicted' ? 2.5 : 1.8}>
                            <title>{`${label} ${formatNumber(value)} ${metric.unit} at ${formatNumber(timeSeconds)} s`}</title>
                        </circle>;
                    })}
                </g>;
            })}
        </svg>
    </figure>;
}

function velocityPoint(value: RecordedClipPlanValue | null): ChartPoint | null {
    const velocity = value?.localVelocityMps;
    if (!velocity) return null;
    const [x, y] = velocity;
    return Number.isFinite(x) && Number.isFinite(y) ? [x, y] : null;
}

function trajectoryScale(points: readonly ChartPoint[]) {
    const ranges = ([0, 1] as const).map(axis => {
        const values = points.map(point => point[axis]);
        return { min: Math.min(...values), max: Math.max(...values) };
    });
    const spread = Math.max(...ranges.map(({ min, max }) => max - min));
    // Keep both axes at the same scale so the trajectory's direction is preserved.
    const interval = tickStep(Math.max(0.3, spread * 1.12), 3);
    const minima = ranges.map(({ min, max }) => (Math.round((min + max) / (2 * interval)) - 2) * interval);
    return { minima, interval, span: 4 * interval };
}

function integrateTrajectory(steps: readonly RecordedClipPlanStep[], series: typeof forecastSeries[number]) {
    const points: { timeSeconds: number; position: ChartPoint }[] = [{ timeSeconds: 0, position: [0, 0] }];
    for (const step of steps) {
        const previous = points[points.length - 1];
        const elapsed = step.timeSeconds - previous.timeSeconds;
        if (elapsed === 0) continue;
        const velocity = velocityPoint(step[series]);
        // A missing interval leaves subsequent positions from this start unknown.
        if (!velocity || !Number.isFinite(elapsed) || elapsed < 0) break;
        const [x, y] = previous.position;
        const [vx, vy] = velocity;
        points.push({ timeSeconds: step.timeSeconds, position: [x + vx * elapsed, y + vy * elapsed] });
    }
    return points;
}

function VelocityTrajectory({ steps }: { steps: readonly RecordedClipPlanStep[] }) {
    const titleId = useId();
    const headingNoteId = useId();
    const trajectories = {
        predicted: integrateTrajectory(steps, 'predicted'),
        recorded: integrateTrajectory(steps, 'recorded').slice(1),
    };
    const positions = [...trajectories.predicted, ...trajectories.recorded].map(({ position }) => position);
    const { minima: [minX, minY], interval, span } = trajectoryScale(positions);
    const { width, height, left, right, top, bottom } = trajectoryChart;
    const x = (value: number) => left + ((value - minX) / span) * (right - left);
    const y = (value: number) => bottom - ((value - minY) / span) * (bottom - top);
    const midpointY = (top + bottom) / 2;

    return <figure className="recorded-clip-evaluation-graph recorded-clip-evaluation-trajectory">
        <figcaption>
            <div className="recorded-clip-evaluation-trajectory-title">
                <span id={titleId}>Local XY trajectory (m)</span>
                <small id={headingNoteId}>Fixed-heading estimate</small>
            </div>
            {trajectories.recorded.length ? <ul className="recorded-clip-evaluation-legend" aria-label="Trajectory legend">
                <li data-series="predicted">Kestrel prediction</li>
                <li data-series="recorded">Recorded path points</li>
            </ul> : <small>Recorded path unavailable from start</small>}
        </figcaption>
        <svg role="img" aria-labelledby={titleId} aria-describedby={headingNoteId} viewBox={`0 0 ${width} ${height}`}>
            {Array.from({ length: 5 }, (_, index) => {
                const xTick = minX + index * interval, yTick = minY + index * interval;
                return <g key={index}>
                    <line className="recorded-clip-evaluation-gridline" x1={x(xTick)} x2={x(xTick)} y1={top} y2={bottom} />
                    <line className="recorded-clip-evaluation-gridline" x1={left} x2={right} y1={y(yTick)} y2={y(yTick)} />
                    <text x={x(xTick)} y={bottom + 18} textAnchor="middle">{formatNumber(xTick)}</text>
                    <text x={left - 8} y={y(yTick)} dy=".35em" textAnchor="end">{formatNumber(yTick)}</text>
                </g>;
            })}
            <text x={(left + right) / 2} y={bottom + 40} textAnchor="middle">X · Lateral displacement (m)</text>
            <text x={16} y={midpointY} transform={`rotate(-90 16 ${midpointY})`} textAnchor="middle">Y · Forward displacement (m)</text>
            {forecastSeries.map(series => {
                const points = trajectories[series];
                const projected = points.map(({ position: [px, py] }) => [x(px), y(py)] as const);
                const label = series === 'predicted' ? 'Kestrel' : 'Recorded';
                return <g key={series} data-series={series}>
                    {series === 'predicted' && <path d={plotPath(projected)} />}
                    {points.map(({ timeSeconds, position: [px, py] }, index) => {
                        const [cx, cy] = projected[index];
                        const pointLabel = timeSeconds === 0 ? 'Start' : label;
                        return <circle key={timeSeconds} cx={cx} cy={cy} r={series === 'predicted' ? 2.5 : 3.7}>
                            <title>{`${pointLabel} X ${formatNumber(px)} · Y ${formatNumber(py)} m at ${formatNumber(timeSeconds)} s`}</title>
                        </circle>;
                    })}
                </g>;
            })}
            <text x={x(0) + 8} y={y(0) + 13}>Start</text>
        </svg>
    </figure>;
}

function ActionPlanValues({ steps }: { steps: readonly RecordedClipPlanStep[] }) {
    return <details className="recorded-clip-evaluation-values" hidden={!steps.length}>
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

function useSavedPlan(evaluation: SavedRecordedEvaluation, reference?: SavedPlanReference) {
    const [loaded, setLoaded] = useState<{ reference: SavedPlanReference; plan?: RecordedClipPlan; error?: string }>();
    useEffect(() => {
        setLoaded(undefined);
        if (!reference) return;
        let active = true;
        evaluation.readPlan(reference).then(plan => {
            if (active) setLoaded({ reference, plan });
        }, reason => {
            const detail = reason instanceof Error ? ` ${reason.message}` : '';
            if (active) setLoaded({ reference, error: `Could not read this plan from the validation file.${detail}` });
        });
        return () => { active = false; };
    }, [evaluation, reference]);
    return loaded?.reference === reference ? loaded : undefined;
}

export default function RecordedClipEvaluationPanel({ evaluation }: { evaluation: SavedRecordedEvaluation }) {
    const titleId = useId();
    const [selection, setSelection] = useState<{ clipId: string; issuedAtSeconds?: number }>();
    const { clips, filePath } = evaluation;
    const clip = clips.find(({ id }) => id === selection?.clipId) ?? clips.find(({ plans }) => plans.length) ?? clips[0];
    const reference = clip?.plans.find(({ issuedAtSeconds }) => issuedAtSeconds === selection?.issuedAtSeconds) ?? clip?.plans[0];
    const loaded = useSavedPlan(evaluation, reference);
    const plan = loaded?.plan;
    const steps = plan?.steps ?? [];
    const horizon = Math.max(...steps.map(({ timeSeconds }) => timeSeconds), 0) || 1;
    const referenceSteps = steps.filter(({ recorded }) => recorded !== null).length;
    const trajectorySteps = steps.filter(({ recorded }) => velocityPoint(recorded) !== null).length;

    return <section className="driving-card recorded-clip-evaluation" aria-labelledby={titleId}>
        <h2 id={titleId}>Clip evaluation</h2>
        <p className="driving-model-path"><strong>Validation file</strong><br />{filePath}</p>
        {clip && <div className="recorded-clip-evaluation-filters">
            <label>
                Clip
                <select value={clip.id} onChange={event => setSelection({ clipId: event.currentTarget.value })}>
                    {clips.map(({ id, title }) => <option key={id} value={id}>{title}</option>)}
                </select>
            </label>
            {reference && <label>
                Plan start
                <select value={reference.issuedAtSeconds}
                    onChange={event => setSelection({ clipId: clip.id, issuedAtSeconds: Number(event.currentTarget.value) })}>
                    {clip.plans.map(({ issuedAtSeconds }) => <option key={issuedAtSeconds} value={issuedAtSeconds}>
                        {formatNumber(issuedAtSeconds)} s
                    </option>)}
                </select>
            </label>}
        </div>}
        {loaded?.error && <p role="alert" className="driving-error">{loaded.error}</p>}
        {reference && !loaded && <p className="recorded-clip-evaluation-context" role="status">Loading plan…</p>}
        {(!reference || (plan && !steps.length)) && <p className="recorded-clip-evaluation-context">
            {clip ? 'This clip has no evaluable forecasts.' : 'No clip forecasts are available.'}
        </p>}
        {steps.length > 0 && <>
            {plan?.score && <DrivingPlanScorePanel score={plan.score} />}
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
            <VelocityTrajectory steps={steps} />
        </>}
        {/* Keep the disclosure open across reads while dropping the previous plan's rows. */}
        {reference && <ActionPlanValues steps={steps} />}
    </section>;
}
