import { MAX_EXTRACTION_WORKERS, type OpenPreparedClipWriter, type PreparedClipOutput } from './driving-prepared-clips';
import { loadRecordedVisionWeights } from './driving-vision';
import type { ExtractionCommand, ExtractionEvent, ExtractionJob } from './recorded-extraction';

export interface ExtractionWorkerProgress {
    workerNumber: number;
    recordingNumber: number;
    recordingName: string;
    processedFrames: number;
    fraction: number;
    status: 'starting' | 'extracting' | 'complete' | 'failed';
}

export interface RecordedExtractionPosition {
    completedRecordings: number;
    recordingCount: number;
    processedFrames: number;
    workerCount: number;
    workers: readonly ExtractionWorkerProgress[];
    /** Fraction across all selected clips, using the video clock within each clip. */
    fraction: number;
}

const cancelled = () => new DOMException('Recording operation cancelled.', 'AbortError');

export async function extractRecordings(jobs: ExtractionJob[], openWriter: OpenPreparedClipWriter, signal: AbortSignal,
    onProgress?: (position: RecordedExtractionPosition) => void, workerLimit = 1) {
    if (!Number.isInteger(workerLimit) || workerLimit < 1 || workerLimit > MAX_EXTRACTION_WORKERS) {
        throw new Error(`Choose between 1 and ${MAX_EXTRACTION_WORKERS} extraction workers.`);
    }
    if (signal.aborted) throw cancelled();
    const workerCount = Math.min(workerLimit, jobs.length);
    const clipCounts = jobs.map(({ selection }) => selection.ranges?.length ?? 1);
    const totalClips = clipCounts.reduce((sum, count) => sum + count, 0);
    if (!totalClips) throw new Error('Select at least one training annotation with footage.');
    let completedRecordings = 0;
    let processedFrames = 0;
    let processedClips = 0;
    const starting = (slot: number, index: number): ExtractionWorkerProgress => ({
        workerNumber: slot + 1, recordingNumber: index + 1, recordingName: jobs[index].name,
        processedFrames: 0, fraction: 0, status: 'starting',
    });
    // Replace each worker's entry on update so earlier snapshots keep their own assignments.
    const positions = Array.from({ length: workerCount }, (_, slot) => starting(slot, slot));
    const report = () => onProgress?.({ completedRecordings, recordingCount: jobs.length, processedFrames, workerCount,
        workers: positions.slice(),
        fraction: completedRecordings === jobs.length ? 1 : Math.min(1, processedClips / totalClips) });
    let closed = false;
    const failed = (slot: number, error: unknown): never => {
        if (!closed && !signal.aborted) {
            positions[slot] = { ...positions[slot], status: 'failed' };
            report();
            closed = true;
        }
        throw error;
    };
    report();
    if (signal.aborted) throw cancelled();

    // A snapshot fixes layer ordering across workers. Each worker builds its own two inference sessions.
    const workers: Worker[] = [];
    const outputs: PreparedClipOutput[] = [];
    const opening: Promise<PreparedClipOutput>[] = [];
    let abort!: () => void;
    const stopped = new Promise<never>((_, reject) => { abort = () => reject(cancelled()); });
    signal.addEventListener('abort', abort, { once: true });
    try {
        const [weights, { createRecordedWorker }] = await Promise.race([stopped,
            Promise.all([loadRecordedVisionWeights(), import('./create-recorded-worker')])]);
        for (let index = 0; index < workerCount; index++) {
            outputs.push(await openWriter(index).catch(error => failed(index, error)));
            if (signal.aborted) throw cancelled();
        }
        let next = workerCount;
        const run = (output: PreparedClipOutput, slot: number) => new Promise<void>((resolve, reject) => {
            let index = slot;
            const worker = createRecordedWorker();
            workers.push(worker);
            const send = (command: ExtractionCommand) => {
                if (!closed && !signal.aborted) worker.postMessage(command);
            };
            const fail = (message: string) => reject(new Error(`${jobs[index].name}: ${message}`));
            worker.onerror = event => fail(event.message || 'Could not run the extraction worker.');
            worker.onmessageerror = () => fail('Could not read the extraction worker result.');
            let previous = { clips: 0, frames: 0 };
            worker.onmessage = async ({ data }: MessageEvent<ExtractionEvent>) => {
                if (closed || signal.aborted) return;
                try {
                    switch (data.type) {
                        case 'batch':
                            await output.append(data.batch);
                            send({ type: 'appended' });
                            break;
                        case 'progress':
                            processedClips += data.position.clips - previous.clips;
                            processedFrames += data.position.frames - previous.frames;
                            previous = data.position;
                            positions[slot] = { ...positions[slot], status: 'extracting', processedFrames: previous.frames,
                                fraction: Math.min(1, previous.clips / Math.max(1, clipCounts[index])) };
                            report();
                            break;
                        case 'complete':
                            await output.finishRecording(data.recording);
                            if (closed || signal.aborted) return;
                            completedRecordings++;
                            if (next < jobs.length) {
                                index = next++;
                                previous = { clips: 0, frames: 0 };
                                positions[slot] = starting(slot, index);
                                report();
                                if (closed || signal.aborted) return;
                                opening[slot] = openWriter(index);
                                output = await opening[slot];
                                send({ type: 'extract', job: jobs[index] });
                            } else {
                                positions[slot] = { ...positions[slot], status: 'complete', fraction: 1 };
                                report();
                                send({ type: 'dispose' });
                            }
                            break;
                        case 'disposed': resolve(); break;
                        case 'error': fail(data.message); break;
                    }
                } catch (error) { reject(error); }
            };
            send({ type: 'extract', job: jobs[index], weights });
        }).catch(error => failed(slot, error));
        await Promise.race([stopped, Promise.all(outputs.map(run))]);
    } finally {
        closed = true;
        signal.removeEventListener('abort', abort);
        // A failed or cancelled recording must also stop workers blocked on GPU work, decoding or telemetry.
        for (const worker of workers) worker.terminate();
        // Let the caller see every writer token before it discards unfinished session files.
        await Promise.allSettled(opening);
    }
}
