import type { DrivingVisionFrame } from './driving-vision-frame';

export interface ArchivedDrivingVisionFrame {
    readonly classNames: readonly string[];
    readonly features: Blob;
}

export type RecordedInputReads = Map<ArchivedDrivingVisionFrame, Promise<DrivingVisionFrame>>;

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

export function restoreRecordedVisionFrame(vision: ArchivedDrivingVisionFrame, reads?: RecordedInputReads): Promise<DrivingVisionFrame> {
    const cached = reads?.get(vision);
    if (cached) return cached;
    const read = readTrainingBytes(vision.features).then((bytes) => ({ classNames: vision.classNames, features: new Float32Array(bytes) }));
    reads?.set(vision, read);
    return read;
}
