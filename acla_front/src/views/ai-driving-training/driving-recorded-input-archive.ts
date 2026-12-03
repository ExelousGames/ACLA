import type { DrivingPolicyInput } from './driving-memory';
import type { DrivingVisionFrame } from './driving-vision';

export type RecordedInputReads = Map<Blob, Promise<DrivingVisionFrame>>;
export type ArchivedRecordedInput = (reads: RecordedInputReads) => Promise<DrivingPolicyInput>;

function readTrainingBytes(blob: Blob): Promise<ArrayBuffer> {
    return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result as ArrayBuffer);
        reader.onerror = () => reject(reader.error ?? new Error('Could not read recorded training data.'));
        reader.readAsArrayBuffer(blob);
    });
}

function restoreVision(vision: Blob, reads: RecordedInputReads): Promise<DrivingVisionFrame> {
    const cached = reads.get(vision);
    if (cached) return cached;
    const read = readTrainingBytes(vision).then(bytes => ({ features: new Float32Array(bytes) }));
    reads.set(vision, read);
    return read;
}

/** Store each frame's vision features once across current observations and their histories. */
export class RecordedInputArchive {
    private frames = new WeakMap<DrivingVisionFrame, Blob>();

    private archiveVision(frame: DrivingVisionFrame): Blob {
        let archived = this.frames.get(frame);
        if (!archived) {
            archived = new Blob([frame.features]);
            this.frames.set(frame, archived);
        }
        return archived;
    }

    archive({ features, vision, recordedHistory, recurrent }: DrivingPolicyInput): ArchivedRecordedInput {
        const archivedFeatures = new Blob([Float64Array.from(features)]);
        const archivedVision = vision.map(frame => frame && this.archiveVision(frame));
        const archivedHistory = recordedHistory?.map(({ vision, ...frame }) => ({ ...frame, vision: this.archiveVision(vision) }));
        return async (reads) => {
            const [featureBytes, vision, recordedHistory] = await Promise.all([
                readTrainingBytes(archivedFeatures),
                Promise.all(archivedVision.map(frame => frame && restoreVision(frame, reads))),
                archivedHistory && Promise.all(archivedHistory.map(async ({ vision, ...frame }) =>
                    ({ ...frame, vision: await restoreVision(vision, reads) }))),
            ]);
            return { features: Array.from(new Float64Array(featureBytes)), vision, recurrent,
                ...(recordedHistory && { recordedHistory }) };
        };
    }
}
