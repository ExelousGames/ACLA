import type { DrivingTrainingDocument } from './driving-policy';
import type { RecordedClipPlan, RecordedDrivingEvaluation, RecordedEvaluationClip, SavedPlanReference } from './driving-recorded-evaluation';

export type { SavedPlanReference };

export interface SavedRecordedEvaluation {
    filePath: string;
    clips: readonly (RecordedEvaluationClip & { plans: readonly SavedPlanReference[] })[];
    readPlan(reference: SavedPlanReference): Promise<RecordedClipPlan>;
}

type ValidationResult = RecordedDrivingEvaluation['result'];
interface ValidationMetadata {
    algorithm: DrivingTrainingDocument['algorithm'];
    modelSteps: number;
    forecastTimes: readonly number[];
    summary: string;
    metrics: ValidationResult['metrics'];
    clips: RecordedEvaluationClip[];
}

interface DrivingValidationFiles {
    begin(modelPath: string): Promise<string>;
    append(token: string, clipId: string, plan: RecordedClipPlan): Promise<{ offset: number; length: number }>;
    finish(token: string, metadata: ValidationMetadata): Promise<string>;
    abort(token: string): Promise<void>;
    read(filePath: string, offset: number, length: number): Promise<RecordedClipPlan>;
}

declare global {
    interface Window { drivingValidationFiles?: DrivingValidationFiles }
}

function writeFailure(reason: unknown): never {
    throw new Error(`Could not save validation results. ${reason instanceof Error ? reason.message : String(reason)}`);
}

export async function beginDrivingValidation(modelPath: string) {
    const files = window.drivingValidationFiles;
    if (!files) throw new Error('Saving validation results requires the updated desktop app. Restart the app after updating.');
    const token = await files.begin(modelPath).catch(writeFailure);
    let finished = false;
    return {
        append: (clipId: string, plan: RecordedClipPlan) => files.append(token, clipId, plan).catch(writeFailure),
        async finish({ clips, metrics }: ValidationResult, details: Omit<ValidationMetadata, 'clips' | 'metrics'>): Promise<SavedRecordedEvaluation> {
            // The byte ranges are only needed by the viewer. Plans in the JSON carry their clip ID.
            const filePath = await files.finish(token, {
                ...details, metrics, clips: clips.map(({ plans, ...clip }) => ({ ...clip, planCount: plans.length })),
            }).catch(writeFailure);
            finished = true;
            return { filePath, clips, readPlan: ({ offset, length }) => files.read(filePath, offset, length) };
        },
        async close() {
            if (!finished) await files.abort(token);
        },
    };
}
