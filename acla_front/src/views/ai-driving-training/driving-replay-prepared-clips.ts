import { ACC_STATUS } from 'data/live-analysis/live-map-data';
import type { RecordedReplayFrame } from './RecordedFrameViewer';
import type { PreparedClipFrameMetadata, PreparedRecordedClip } from './driving-prepared-clips';
import type { RecordedEpochPartition } from './driving-recorded-epochs';
import type { ArchivedDrivingVisionFrame } from './driving-recorded-input-archive';
import { findRecordedFrameTelemetry, projectRecordedReplayRow, recordedFrameRequests, type RecordedDrivingRow } from './recorded-driving-session';

export type PreparedClipReplayFrame = RecordedReplayFrame & {
    vision?: ArchivedDrivingVisionFrame;
    visionError?: string;
};

/** Rebuild the replay schedule for one partition from native frames and the source telemetry clock. */
export async function replayPreparedClip(clip: PreparedRecordedClip, frames: AsyncIterable<PreparedClipFrameMetadata>,
    partitionAt: (seconds: number) => RecordedEpochPartition, partition: RecordedEpochPartition,
    consume: (frame: PreparedClipReplayFrame) => Promise<void>, active: () => boolean) {
    const rawRows = clip.session.rows;
    const rows: RecordedDrivingRow[] = [];
    for (const row of rawRows) {
        if (partitionAt(row.timeSeconds) === partition) rows.push(projectRecordedReplayRow(row, clip.session.game));
    }
    if (!rows.length || !active()) return;
    const session = { ...clip.session, rows };
    const first = rows[0];
    const last = rows[rows.length - 1];
    const start = partitionAt(clip.startSeconds) === partition ? clip.startSeconds : first.timeSeconds;
    const end = partitionAt(clip.endSeconds) === partition ? clip.endSeconds : last.timeSeconds;
    const requests = recordedFrameRequests(session, start, end);
    let next = 0;
    let checkedRows = 0;
    let startsRange = true;
    let previousSegment: number | undefined;
    for await (const frame of frames) {
        if (!active()) return;
        if (next === requests.length) continue;
        if (partitionAt(frame.videoSampleTime) !== partition) continue;
        const telemetry = findRecordedFrameTelemetry(session, frame.videoSampleTime);
        if (!telemetry) continue;
        while (next < requests.length && requests[next].rowIndex < telemetry.index) {
            startsRange ||= requests[next].replayRole === 'origin';
            next++;
        }
        if (requests[next]?.rowIndex !== telemetry.index) continue;
        const { replayRole, sampleSeconds } = requests[next++];
        // A recorded pause can fall between requested frames. Never fill through it.
        if (partition === 'train') {
            while (rows[checkedRows].index < telemetry.index) {
                if (rows[checkedRows++].sample.Graphics_status !== ACC_STATUS.ACC_LIVE) startsRange = true;
            }
        }
        startsRange ||= previousSegment !== undefined && telemetry.segment !== previousSegment;
        await consume({ ...frame, session, telemetry, videoSeconds: telemetry.timeSeconds,
            recordingId: clip.recordingId, recordingName: clip.recordingName, sourceId: clip.sourceId,
            telemetrySourceId: clip.telemetrySourceId, clipId: clip.clipId, clipLabel: clip.clipLabel,
            clipLabels: clip.clipLabels, clipOutcome: clip.clipOutcome,
            clipStartSeconds: start, clipEndSeconds: end, startsRange,
            replayRole, sampleSeconds });
        startsRange = false;
        previousSegment = telemetry.segment;
    }
}
