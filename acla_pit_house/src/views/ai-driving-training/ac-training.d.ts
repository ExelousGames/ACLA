import type { TrainingAnnotation } from './RecordedTrainingRanges';

export interface AcTrainingProgress {
    phase: 'waiting' | 'driving' | 'reset' | 'placed' | 'exporting';
    episode?: number;
    canFinish?: boolean;
    frames: number;
    elapsedSeconds?: number;
    message: string;
}

declare global {
    interface Window {
        acSessionTraining?: {
            chooseFolder(): Promise<string | null>;
            install(): Promise<string | null>;
            start(folder: string, durationSeconds?: number): Promise<TrainingAnnotation>;
            acknowledge(phase: 'reset' | 'placed', episode: number): Promise<void>;
            finish(): Promise<void>;
            cancel(): Promise<void>;
            onProgress(listener: (progress: AcTrainingProgress) => void): () => void;
        };
    }
}
