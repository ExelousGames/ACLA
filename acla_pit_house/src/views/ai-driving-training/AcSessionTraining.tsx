import React, { useEffect, useRef, useState } from 'react';
import frameSize from 'data/live-session-frame-size.json';
import type { AcTrainingProgress } from './ac-training';
import type { DrivingTrainingLoop } from './driving-training-loop';
import type { LiveDrivingVisionReader } from './live-driving-vision';
import type { TrainingAnnotation } from './RecordedTrainingRanges';

interface Props {
    workingFolder: string | null;
    driver: Pick<DrivingTrainingLoop, 'state' | 'drivingAC' | 'stop' | 'suspendForPlacement' | 'resumeAfterPlacement'> | null;
    liveVision: Pick<LiveDrivingVisionReader, 'reset'>;
    onBusyChange: (busy: boolean) => void;
    onExport: (folder: string, annotation: TrainingAnnotation) => void;
    automatic?: {
        blocker: string | null;
        cycle: number;
        status: string;
        stopping: boolean;
        start: (folder: string, capture: (signal: AbortSignal) => Promise<TrainingAnnotation | undefined>) => Promise<void>;
        stop: () => void;
    };
}

const message = (reason: unknown) => reason instanceof Error ? reason.message : String(reason);

export default function AcSessionTraining({ workingFolder, driver, liveVision, onBusyChange, onExport, automatic }: Props) {
    const api = window.acSessionTraining;
    const [folder, setFolder] = useState(workingFolder);
    const [installed, setInstalled] = useState(false);
    const [choosing, setChoosing] = useState(false);
    const [duration, setDuration] = useState('60');
    const seconds = Number(duration);
    const validDuration = Number.isSafeInteger(seconds) && seconds >= 6;
    const [progress, setProgress] = useState<AcTrainingProgress | null>(null);
    const [ending, setEnding] = useState<'finish' | 'cancel' | null>(null);
    const [error, setError] = useState('');
    const run = useRef<'active' | 'cancelling' | 'releasing' | null>(null);
    const release = useRef<Promise<void> | undefined>(undefined);
    const cycling = Boolean(automatic?.cycle);
    const disabled = !api || choosing || Boolean(progress) || cycling;
    const ready = driver?.drivingAC;
    const source = driver?.state.source;
    const phase = progress?.phase, episode = progress?.episode;
    const lostPlan = (phase === 'driving' || phase === 'waiting') && !ready;
    const starting = phase === 'waiting' && !progress?.frames;
    const resumed = phase === 'placed' && ready;

    useEffect(() => { setFolder(workingFolder); }, [workingFolder]);
    useEffect(() => {
        if (!api) return;
        const unsubscribe = api.onProgress(next => {
            if (run.current === 'active') setProgress(next);
        });
        return () => {
            unsubscribe();
            if (run.current === 'active') void api.cancel().catch(() => undefined);
            run.current = null;
        };
    }, [api]);

    useEffect(() => {
        if (!api || !driver || !phase || run.current !== 'active') return;
        const fail = (reason: unknown) => {
            if (run.current !== 'active') return;
            setError(message(reason));
            run.current = 'cancelling';
            void api.cancel().catch(() => undefined);
        };
        if (source === 'manual') {
            // A physical takeover can arrive between two CSP status updates.
            // Never publish those frames as a Kestrel training pair.
            fail('Human takeover ended AC capture. Any raw frames remain in the working folder.');
        } else if (phase === 'exporting') {
            if (source === 'ai') release.current = driver.stop();
        } else if (!ending) {
            if (cycling && (source !== 'ai' || lostPlan)) {
                fail('Kestrel lost control of the car. Automatic training stopped.');
            } else if (starting && lostPlan) {
                fail('Kestrel stopped before capture began.');
            } else if (source !== 'ai' || lostPlan) {
                setEnding('finish');
                void api.finish().catch(fail);
            } else if (phase === 'reset' && episode) {
                void driver.suspendForPlacement().then(neutral => {
                    if (neutral && run.current === 'active') return api.acknowledge('reset', episode);
                }).catch(fail);
            } else if (resumed && episode) {
                void api.acknowledge('placed', episode).catch(fail);
            } else if (phase === 'placed') {
                liveVision.reset();
                driver.resumeAfterPlacement();
            }
        }
    }, [api, driver, liveVision, phase, episode, source, lostPlan, starting, resumed, ending, cycling]);

    async function choose(action: 'chooseFolder' | 'install') {
        if (!api) return;
        setChoosing(true);
        setError('');
        try {
            const path = await api[action]();
            if (!path) return;
            if (action === 'install') setInstalled(true);
            else setFolder(path);
        } catch (reason) {
            setError(message(reason));
        } finally {
            setChoosing(false);
        }
    }

    async function capture(signal?: AbortSignal) {
        if (!api || !folder || run.current || !driver?.drivingAC || signal?.aborted) return;
        run.current = 'active';
        release.current = undefined;
        if (!signal) onBusyChange(true);
        setError('');
        setProgress({ phase: 'waiting', frames: 0, message: 'Connecting to Assetto Corsa…' });
        const cancel = () => {
            if (run.current !== 'active') return;
            run.current = 'cancelling';
            setEnding('cancel');
            void api.cancel().catch(reason => setError(message(reason)));
        };
        signal?.addEventListener('abort', cancel);
        let annotation: TrainingAnnotation | undefined;
        try {
            annotation = await (signal ? api.start(folder, seconds) : api.start(folder));
        } catch (reason) {
            if (run.current === 'active') setError(message(reason));
        } finally {
            signal?.removeEventListener('abort', cancel);
        }
        if (!run.current) return;
        const publish = run.current === 'active' && driver.state.source !== 'manual';
        run.current = 'releasing';
        if (driver.state.source === 'ai') release.current = driver.stop();
        await release.current;
        if (!run.current) return;
        run.current = null;
        setProgress(null);
        setEnding(null);
        if (signal) return publish && !signal.aborted ? annotation : undefined;
        onBusyChange(false);
        if (publish && annotation) onExport(folder, annotation);
    }

    function startAutomatic() {
        if (!automatic || disabled || !folder || !validDuration || automatic.blocker) return;
        setError('');
        void automatic.start(folder, capture);
    }

    async function end(action: 'finish' | 'cancel') {
        if (!api || run.current !== 'active') return;
        if (action === 'cancel') run.current = 'cancelling';
        setEnding(action);
        setError('');
        try {
            await api[action]();
        } catch (reason) {
            if (run.current) {
                run.current = 'active';
                setEnding(null);
                setError(message(reason));
            }
        }
    }

    return <div className="driving-grid">
        <section className="driving-card">
            <h2>Assetto Corsa setup</h2>
            <p>Install or update the Kestrel companion in the game folder containing acs.exe.
                Enable Custom Shaders Patch (CSP) and make sure FFmpeg with libx264 is on PATH.</p>
            <button type="button" disabled={disabled} onClick={() => choose('install')}>Install CSP companion</button>
            {installed && <p role="status">Companion installed. Restart the driving session if it cannot connect.</p>}
            <p>Open offline solo Practice with the player camera and hide the HUD. Bind AC to the same vJoy wheel
                as Pit House. Leave the game’s AI driver off.</p>
            <p>Start live telemetry, screen sharing and Track Vision with the saved circuit centerline.
                In AI control, connect the wheel and open or create a model.</p>
            <p>CSP moves a stranded car to a fresh track position and speed. Kestrel starts a new plan there.
                Taking over cancels capture to keep human inputs out of the training pair.</p>
        </section>
        <section className="driving-card">
            <h2>Recorded session working folder</h2>
            <div className="driving-buttons ac-training-folder">
                <button type="button" disabled={disabled} onClick={() => choose('chooseFolder')}>
                    {folder ? 'Change folder' : 'Choose folder'}
                </button>
                <span>{folder || 'Choose where to save each session.'}</span>
            </div>
            <p>Drive for at least six seconds between resets for a full plan. Pit House saves each drive in a new subfolder.
                The JPEG frames and exported video are both {frameSize.width}×{frameSize.height}.</p>
            {!api && <p>AC training requires the Windows desktop app.</p>}
            {automatic && <fieldset className="driving-settings">
                <legend>Automatic training</legend>
                <div className="driving-settings-fields">
                    <label>Exploration duration (seconds)
                        <input type="number" min="6" step="1" value={duration} disabled={disabled}
                            aria-invalid={!validDuration} onChange={event => setDuration(event.target.value)} />
                    </label>
                </div>
                <p>Each cycle explores for the selected driving time, trains on that drive using Recorded session settings,
                    saves the model and reloads it for the next cycle. Resets and training time are excluded.</p>
                {!validDuration && <p role="alert">Enter a whole number of at least 6 seconds.</p>}
                {cycling ? <>
                    <p role="status">Cycle {automatic.cycle} · {automatic.stopping ? 'Stopping…'
                        : !progress ? automatic.status : phase === 'exporting' ? 'Exporting drive…'
                        : `${Math.max(0, Math.ceil(seconds - (progress.elapsedSeconds ?? 0)))} s remaining`}</p>
                    {automatic.cycle > 1 && <p>Cycle {automatic.cycle - 1} complete. Checkpoint saved.</p>}
                    <button type="button" className="driving-stop" disabled={automatic.stopping}
                        onClick={automatic.stop}>Stop automatic training</button>
                </> : <>
                    {api && automatic.blocker && <p>{automatic.blocker}</p>}
                    <button type="button" className="driving-primary"
                        disabled={disabled || !folder || !validDuration || Boolean(automatic.blocker)}
                        onClick={startAutomatic}>Start automatic training</button>
                </>}
            </fieldset>}
            {progress && <div className="driving-status" role="status">
                <span data-active="true" />{ending === 'cancel' ? 'Cancelling…' : progress.message}
                {' · '}{progress.frames.toLocaleString()} frames
            </div>}
            {api && !progress && !cycling && <p>For a single recording, start Kestrel in AI control.
                After export, review the labels and select Start in Recorded session.</p>}
            {!cycling && <div className="driving-buttons">
                {progress ? <>
                    <button type="button" className="driving-primary" disabled={!progress.canFinish || !!ending}
                        onClick={() => end('finish')}>Finish driving and export</button>
                    <button type="button" className="driving-stop" disabled={ending === 'cancel'}
                        onClick={() => end('cancel')}>Cancel session</button>
                </> : <button type="button" className="driving-primary" disabled={disabled || !folder || !ready}
                    onClick={() => capture()}>Record Kestrel drive</button>}
            </div>}
            {error && <p className="driving-error" role="alert">{error}</p>}
        </section>
    </div>;
}
