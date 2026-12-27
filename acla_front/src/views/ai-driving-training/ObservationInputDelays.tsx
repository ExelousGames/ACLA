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
}

const milliseconds = (value?: number) => value !== undefined && Number.isFinite(value) && value >= 0
    ? `${Math.round(value)} ms` : 'Unavailable';
function age(now?: number, timestamp?: number) {
    if (now === undefined || timestamp === undefined || !Number.isFinite(timestamp)) return 'Unavailable';
    return now < timestamp ? 'Clock mismatch' : milliseconds(now - timestamp);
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

function TimingDetails({ snapshot }: TimingDetailsProps) {
    const now = snapshot?.checkedAt ?? Date.now();
    const observation = snapshot?.observation;
    const model = snapshot?.modelTiming;
    return <>
        <dl className="driving-details">
            <dt>Live telemetry age</dt><dd>{age(now, observation?.telemetryReceivedAt)}</dd>
            <dt>Telemetry age at image capture</dt><dd>{age(observation?.capturedAt, observation?.pairedTelemetryReceivedAt)}</dd>
            <dt>Paired telemetry age now</dt><dd>{age(now, observation?.pairedTelemetryReceivedAt)}</dd>
            <dt>Image age for AI</dt><dd>{age(now, observation?.capturedAt)}</dd>
            <dt>Screen frame copy</dt><dd>{milliseconds(observation?.captureMs)}</dd>
            <dt>Track Vision processing</dt><dd>{milliseconds(observation?.visionMs)}</dd>
            <dt>Time since frame published</dt><dd>{age(now, observation?.publishedAt)}</dd>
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
            ? `Latest model cycle · ${model.exploring ? 'Random exploration' : 'Evaluation'} · ${model.source === 'manual' ? 'Human' : 'AI'} control.
                Observation age ${age(now, model.capturedAt)}.${model.finishedAt === undefined ? ''
                    : ` Finished ${age(now, model.finishedAt)} ago.`}`
            : 'Waiting for a driving model cycle.'}</p>
        <p className="driving-note">Inference includes visual feature projection, policy evaluation and output readback.
            History length counts consecutive vision and telemetry pairs before the current observation.</p>
    </>;
}
