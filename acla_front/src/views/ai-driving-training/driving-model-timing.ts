import type { ControlSource } from './driving-control';

export const DRIVING_MODEL_TIMING_STAGES = [
    { id: 'inference', label: 'Driving policy inference' },
    { id: 'control', label: 'AI control output' },
    { id: 'learning', label: 'Training CPU preparation / submission' },
    { id: 'learningWait', label: 'Training GPU completion wait' },
] as const;

type DrivingModelTimingStage = typeof DRIVING_MODEL_TIMING_STAGES[number]['id'];
export interface DrivingModelTimingSnapshot {
    capturedAt: number;
    source: ControlSource;
    training: boolean;
    /** Populated history bins in this cycle's input, excluding the current observation. */
    historyLength?: number;
    stages: Partial<Record<DrivingModelTimingStage, number>>;
    currentStage: DrivingModelTimingStage | null;
    stageElapsedMs?: number;
    totalMs: number;
    finishedAt?: number;
    state: 'processing' | 'complete' | 'incomplete';
}

/** Elapsed CPU work and async waits, without adding GPU synchronization. */
export class DrivingModelTimer {
    historyLength?: number;
    private started = performance.now();
    private stageStarted = this.started;
    private stage: DrivingModelTimingStage | null = null;
    private stages: DrivingModelTimingSnapshot['stages'] = {};
    private finished?: number;
    private finishedAt?: number;
    private state: DrivingModelTimingSnapshot['state'] = 'processing';

    constructor(private capturedAt: number, private source: ControlSource, private training: boolean) {}

    start(stage: DrivingModelTimingStage) {
        if (this.finished !== undefined) return;
        const now = performance.now();
        this.end(now);
        this.stage = stage;
        this.stageStarted = now;
    }

    end(now?: number) {
        if (this.stage === null) return;
        this.stages[this.stage] = (now ?? performance.now()) - this.stageStarted;
        this.stage = null;
    }

    finish(complete: boolean) {
        if (this.finished !== undefined) return;
        this.finished = performance.now();
        this.end(this.finished);
        this.finishedAt = Date.now();
        this.state = complete ? 'complete' : 'incomplete';
    }

    snapshot(): DrivingModelTimingSnapshot {
        const now = this.finished ?? performance.now();
        return { capturedAt: this.capturedAt, source: this.source, training: this.training,
            historyLength: this.historyLength,
            stages: { ...this.stages }, currentStage: this.stage,
            stageElapsedMs: this.stage ? now - this.stageStarted : undefined,
            totalMs: now - this.started, finishedAt: this.finishedAt, state: this.state };
    }
}
