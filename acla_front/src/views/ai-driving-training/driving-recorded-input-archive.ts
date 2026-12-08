import type { DrivingPolicyInput } from './driving-memory';
import type { DrivingVisionFrame } from './driving-vision-frame';

export interface ArchivedDrivingVisionFrame {
    readonly classNames: readonly string[];
    readonly features: Blob;
}

export type RecordedInputReads = Map<ArchivedDrivingVisionFrame, Promise<DrivingVisionFrame>>;
export type ArchivedRecordedInput = (reads: RecordedInputReads) => Promise<DrivingPolicyInput>;

function readTrainingBytes(blob: Blob): Promise<ArrayBuffer> {
    return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result as ArrayBuffer);
        reader.onerror = () => reject(reader.error ?? new Error('Could not read recorded training data.'));
        reader.readAsArrayBuffer(blob);
    });
}

export function archiveRecordedVisionFrame(frame: DrivingVisionFrame): ArchivedDrivingVisionFrame {
    return { classNames: frame.classNames, features: new Blob([frame.features]) };
}

export async function restoreRecordedVisionFrame({ classNames, features }: ArchivedDrivingVisionFrame): Promise<DrivingVisionFrame> {
    return { classNames, features: new Float32Array(await readTrainingBytes(features)) };
}

function restoreVision(vision: ArchivedDrivingVisionFrame, reads: RecordedInputReads): Promise<DrivingVisionFrame> {
    const cached = reads.get(vision);
    if (cached) return cached;
    const read = restoreRecordedVisionFrame(vision);
    reads.set(vision, read);
    return read;
}

/** Store each frame's vision features once across current observations and their histories. */
export class RecordedInputArchive {
    private frames = new WeakMap<DrivingVisionFrame, ArchivedDrivingVisionFrame>();

    private archiveVision(frame: DrivingVisionFrame): ArchivedDrivingVisionFrame {
        let archived = this.frames.get(frame);
        if (!archived) {
            archived = archiveRecordedVisionFrame(frame);
            this.frames.set(frame, archived);
        }
        return archived;
    }

    archive({ features, vision, history, recurrent }: DrivingPolicyInput): ArchivedRecordedInput {
        const archivedFeatures = new Blob([Float64Array.from(features)]);
        const archivedVision = this.archiveVision(vision);
        const archivedHistory = history.map(({ capturedAt, vision }) => ({ capturedAt, vision: this.archiveVision(vision) }));
        return async (reads) => {
            const [featureBytes, vision, history] = await Promise.all([
                readTrainingBytes(archivedFeatures),
                restoreVision(archivedVision, reads),
                Promise.all(archivedHistory.map(async ({ capturedAt, vision }) =>
                    ({ capturedAt, vision: await restoreVision(vision, reads) }))),
            ]);
            return { features: Array.from(new Float64Array(featureBytes)), vision, history, ...(recurrent && { recurrent }) };
        };
    }
}
