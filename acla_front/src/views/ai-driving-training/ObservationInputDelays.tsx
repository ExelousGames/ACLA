import React from 'react';
import { DRIVING_MODEL_TIMING_STAGES, type DrivingModelTimingSnapshot } from './driving-model-timing';

export interface ObservationInputTiming {
    telemetryReceivedAt?: number;
    capturedAt?: number;
    pairedTelemetryReceivedAt?: number;
    captureMs?: number;
    visionMs?: number;
    publishedAt?: number;
    captureIntervalMs?: number;
    observationMs: number;
    observationReady: boolean;
}

export interface ObservationDelaySnapshot {
    checkedAt: number;
    observation?: ObservationInputTiming;
    modelTiming?: DrivingModelTimingSnapshot;
}

interface TimingDetailsProps {
    snapshot?: ObservationDelaySnapshot;
    telemetryMaxAgeMs: number;
    visionMaxAgeMs: number;
}

const milliseconds = (value?: number) => value !== undefined && Number.isFinite(value) && value >= 0
    ? `${Math.round(value)} ms` : 'Unavailable';
const age = (now: number, timestamp?: number) => timestamp !== undefined && Number.isFinite(timestamp) ? now - timestamp : undefined;

function Freshness({ value, limit }: { value?: number; limit: number }) {
    const valid = value !== undefined && Number.isFinite(value);
    const stale = valid && (value < 0 || value > limit);
    return <dd data-stale={stale}>{valid && value < 0 ? 'Clock mismatch' : milliseconds(value)} / {limit} ms limit
        {valid && ` · ${stale ? 'Stale' : 'Fresh'}`}</dd>;
}

export default function ObservationInputDelays({ enabled, onEnabledChange, ...details }: TimingDetailsProps & {
    enabled: boolean;
    onEnabledChange: (enabled: boolean) => void;
}) {
    return <section className="driving-card driving-input-delays" aria-label="Input profiling">
        <div className="driving-card-title">
            <h2>Input profiling</h2>
            <label className="driving-profiling-toggle">
                <input type="checkbox" checked={enabled} onChange={(event) => onEnabledChange(event.target.checked)}
                    aria-describedby="driving-profiling-description" />
                Enable profiling
            </label>
        </div>
        <p id="driving-profiling-description">Measure screen capture, observation and driving model delays in live sessions.</p>
        {enabled && <TimingDetails {...details} />}
    </section>;
}

function TimingDetails({ snapshot, telemetryMaxAgeMs, visionMaxAgeMs }: TimingDetailsProps) {
    const now = snapshot?.checkedAt ?? Date.now();
    const observation = snapshot?.observation;
    const model = snapshot?.modelTiming;
    return <>
        <dl className="driving-details">
            <dt>Live telemetry age</dt><Freshness value={age(now, observation?.telemetryReceivedAt)} limit={telemetryMaxAgeMs} />
            <dt>Telemetry age at image capture</dt><Freshness
                value={observation?.capturedAt === undefined ? undefined : age(observation.capturedAt, observation.pairedTelemetryReceivedAt)}
                limit={telemetryMaxAgeMs} />
            <dt>Paired telemetry age now</dt><dd>{milliseconds(age(now, observation?.pairedTelemetryReceivedAt))}</dd>
            <dt>Image age for AI</dt><Freshness value={age(now, observation?.capturedAt)} limit={visionMaxAgeMs} />
            <dt>Screen frame copy</dt><dd>{milliseconds(observation?.captureMs)}</dd>
            <dt>Track Vision processing</dt><dd>{milliseconds(observation?.visionMs)}</dd>
            <dt>Time since frame published</dt><dd>{milliseconds(age(now, observation?.publishedAt))}</dd>
            <dt>Capture interval</dt><dd>{milliseconds(observation?.captureIntervalMs)}</dd>
            <dt>Observation validation / assembly</dt><dd>{milliseconds(observation?.observationMs)}
                {observation && !observation.observationReady && ' · Inputs invalid'}</dd>
        </dl>
        <table className="driving-delay-stages">
            <caption>Driving model processing</caption>
            <thead><tr><th scope="col">Stage</th><th scope="col">Delay</th></tr></thead>
            <tbody>{DRIVING_MODEL_TIMING_STAGES.map(({ id, label }) => <tr key={id}>
                <th scope="row">{label}</th>
                <td>{model?.currentStage === id ? 'Running'
                    : model?.stages[id] !== undefined ? milliseconds(model.stages[id])
                        : !model ? 'Unavailable' : model.state === 'processing' ? 'Not run yet' : 'Not run'}</td>
            </tr>)}</tbody>
            <tfoot><tr><th scope="row">Total driving model cycle</th><td>{model?.state === 'processing' ? 'Running'
                : `${milliseconds(model?.totalMs)}${model ? ` · ${model.state === 'complete' ? 'Complete' : 'Incomplete'}` : ''}`}</td></tr></tfoot>
        </table>
        <dl className="driving-details">
            <dt>History length</dt><dd>{model?.historyLength ?? 'Unavailable'}</dd>
        </dl>
        <p className="driving-note">{model
            ? `Latest model cycle · ${model.training ? 'Training' : 'Evaluation'} · AI control.
                Observation age ${milliseconds(age(now, model.capturedAt))}.${model.finishedAt === undefined ? ''
                    : ` Finished ${milliseconds(age(now, model.finishedAt))} ago.`}`
            : 'Waiting for a driving model cycle on fresh inputs.'}</p>
        <p className="driving-note">Training CPU preparation / submission measures work through the last SAC learning submission.
            GPU completion wait measures the subsequent wait for queued work, including scheduling delays.
            Inference includes visual feature projection, policy evaluation and output readback.
            History length counts populated history bins before the current observation.</p>
    </>;
}
