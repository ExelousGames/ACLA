import { useCallback, useState } from 'react';
import { CheckIcon, Cross2Icon, MinusIcon, StopIcon } from '@radix-ui/react-icons';
import type { ExtractionWorkerProgress } from './recorded-extraction-pool';

const preparationBar = 'Training sample preparation progress';
const stages = [
    { id: 'extract', title: 'Extract telemetry and frames', active: 'Extracting clips', bar: preparationBar },
    { id: 'merge', title: 'Merge worker files', active: 'Merging worker files', bar: 'Worker file merge progress' },
    { id: 'prepare', title: 'Prepare training data', active: 'Preparing samples', bar: preparationBar },
    { id: 'train', title: 'Train model', active: 'Recorded plan training', bar: 'Recorded plan training progress' },
    { id: 'evaluate', title: 'Evaluate held-out clips', active: 'Evaluating clips', bar: 'Clip evaluation progress' },
] as const;

type Stage = typeof stages[number]['id'];
export type RecordedRunMode = 'prepare' | 'train' | 'reuse' | 'evaluate';
type StageProgress = {
    status: 'active' | 'complete' | 'skipped' | 'stopped' | 'failed';
    detail?: string;
    fraction?: number;
    workers?: readonly ExtractionWorkerProgress[];
};
type Progress = Partial<Record<Stage, StageProgress>>;
const currentStage = (progress: Progress) => stages.find(({ id }) => progress[id]?.status === 'active');

export function useRecordedTrainingProgress() {
    const [progress, setProgress] = useState<Progress>({});
    const reset = useCallback(() => setProgress({}), []);
    const begin = (mode: RecordedRunMode, detail: string) => {
        const skipped = { status: 'skipped' } as const;
        const first = { status: 'active', detail } as const;
        if (mode === 'evaluate') setProgress({ extract: skipped, merge: skipped, prepare: skipped, train: skipped, evaluate: first });
        else if (mode === 'prepare') setProgress({ extract: first, train: skipped, evaluate: skipped });
        else if (mode === 'reuse') setProgress({ extract: { ...skipped, detail: 'Using saved clips' }, merge: skipped, prepare: first });
        else setProgress({ extract: first });
    };
    const update = (stage: Stage, detail: string, fraction?: number, workers?: readonly ExtractionWorkerProgress[]) =>
        setProgress(previous => ({ ...previous, [stage]: { status: 'active', detail, fraction, workers } }));
    const finish = (stage: Stage, detail?: string, status: 'complete' | 'skipped' = 'complete') =>
        setProgress(previous => ({ ...previous, [stage]: { status, detail } }));
    const interrupt = (status: 'stopped' | 'failed') => setProgress(previous => {
        const stage = currentStage(previous);
        return stage ? { ...previous, [stage.id]: { ...previous[stage.id], status } } : previous;
    });
    return { progress, activeTitle: currentStage(progress)?.active, reset, begin, update, finish, interrupt };
}

const statusLabels = {
    pending: 'Waiting', active: 'In progress', complete: 'Complete', skipped: 'Skipped', stopped: 'Stopped', failed: 'Failed',
};
const statusIcons = { complete: CheckIcon, skipped: MinusIcon, stopped: StopIcon, failed: Cross2Icon };

function WorkerProgress({ worker, interrupted }: { worker: ExtractionWorkerProgress; interrupted: boolean }) {
    const { workerNumber, recordingNumber, recordingName, processedFrames, fraction } = worker;
    const status = interrupted && (worker.status === 'starting' || worker.status === 'extracting') ? 'stopped' : worker.status;
    const name = `Worker ${workerNumber}`;
    const frames = `${processedFrames.toLocaleString()} ${processedFrames === 1 ? 'frame' : 'frames'}`;
    const percent = `${Math.floor(fraction * 100)}%`;
    const label = {
        starting: 'Starting',
        extracting: percent,
        complete: statusLabels.complete,
        stopped: `${statusLabels.stopped} · ${percent}`,
        failed: `${statusLabels.failed} · ${percent}`,
    }[status];
    return <div className="driving-worker" role="group" aria-label={name} data-status={status}>
        <div className="driving-worker-title">
            <strong>{name}</strong>
            <span>{frames}</span>
            <span>{label}</span>
        </div>
        <div className="driving-worker-recording" title={recordingName}>Recording {recordingNumber} · {recordingName}</div>
        <progress max={1} value={fraction} aria-label={`${name} progress`}
            aria-valuetext={`${recordingName} · ${frames} · ${label}`} />
    </div>;
}

export default function RecordedTrainingProgress({ progress }: { progress: Progress }) {
    const interrupted = Object.values(progress).some(stage => stage?.status === 'failed' || stage?.status === 'stopped');
    return <section className="driving-stages" aria-label="Training progress">
        <h3>Training progress</h3>
        <ol>
            {stages.map(({ id, title, bar }, index) => {
                const stage = progress[id];
                const status = stage?.status ?? (interrupted ? 'skipped' : 'pending');
                const active = status === 'active';
                const Icon = status === 'pending' || status === 'active' ? null : statusIcons[status];
                const fraction = status === 'complete' ? 1 : stage?.fraction;
                // All batches can finish before the final checkpoint is saved.
                const percent = status === 'complete' ? '100%' : fraction !== undefined && fraction < 1
                    ? `${Math.floor(fraction * 100)}%` : undefined;
                const label = active && percent ? percent : percent ? `${statusLabels[status]} · ${percent}` : statusLabels[status];
                return <li key={id} data-status={status} aria-current={active ? 'step' : undefined}>
                    <span className="driving-stage-marker" aria-hidden="true">{Icon ? <Icon /> : index + 1}</span>
                    <div className="driving-stage-body">
                        <div className="driving-stage-title">
                            <strong>{title}</strong>
                            <span>{label}</span>
                        </div>
                        {active ? <progress max={1} value={fraction} aria-label={bar} aria-valuetext={stage?.detail} />
                            : <div className="driving-stage-track" aria-hidden="true">
                                <div style={{ width: `${(fraction ?? 0) * 100}%` }} />
                            </div>}
                        {stage?.detail && <span className="driving-stage-detail">{stage.detail}</span>}
                        {stage?.workers?.length ? <div className="driving-workers">
                            {stage.workers.map(worker => <WorkerProgress key={worker.workerNumber}
                                worker={worker} interrupted={interrupted} />)}
                        </div> : null}
                    </div>
                </li>;
            })}
        </ol>
    </section>;
}
