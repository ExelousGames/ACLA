import { Card, Flex, Box, Heading, Grid, Text, Spinner, AlertDialog, Button } from '@radix-ui/themes';
import { useContext, useEffect, useRef, useState, useMemo, useCallback } from 'react';
import { createPortal } from 'react-dom';
import './liveAnalysisSessionRecording.css';
import { UploadReacingSessionInitDto } from 'data/live-analysis/live-analysis-type';
import { useAuth } from 'hooks/AuthProvider';
import { uploadRecording } from './upload-recording';
import { RecordingState, StopReason } from '../recording-state';
import { LiveSessionContext } from 'views/live-session/LiveSessionContext';
import type { LiveRecordingMetadata } from 'views/live-session/live-session-types';
import { liveTelemetryStore, useCommittedSampleCount } from 'views/live-session/live-telemetry-store';
import DataStructurePreview, { DataStructureSection } from 'components/data-structure/DataStructurePreview';
import { SessionScreenCaptureControls, useSessionScreenCapture } from './SessionScreenCapture';
import { useSessionVideo } from './use-session-video';

const POST_UPLOAD_RESET_DELAY_MS = 1200;
const POST_SUCCESS_DIALOG_CLOSE_MS = 800;

const PlayIcon = ({ size = 18 }: { size?: number }) => (
    <svg xmlns="http://www.w3.org/2000/svg" fill="currentColor" viewBox="0 0 30 30" width={size} height={size}>
        <path d="M 6 3 A 1 1 0 0 0 5 4 A 1 1 0 0 0 5 4.0039062 L 5 15 L 5 25.996094 A 1 1 0 0 0 5 26 A 1 1 0 0 0 6 27 A 1 1 0 0 0 6.5800781 26.8125 L 6.5820312 26.814453 L 26.416016 15.908203 A 1 1 0 0 0 27 15 A 1 1 0 0 0 26.388672 14.078125 L 6.5820312 3.1855469 L 6.5800781 3.1855469 A 1 1 0 0 0 6 3 z" />
    </svg>
);

const StopIcon = ({ size = 16 }: { size?: number }) => (
    <svg width={size} height={size} viewBox="0 0 15 15" fill="none" xmlns="http://www.w3.org/2000/svg">
        <path d="M2 2C1.44772 2 1 2.44772 1 3V12C1 12.5523 1.44772 13 2 13H13C13.5523 13 14 12.5523 14 12V3C14 2.44772 13.5523 2 13 2H2ZM3 3H12V12H3V3Z" fill="currentColor" />
    </svg>
);

const UploadIcon = ({ size = 16 }: { size?: number }) => (
    <svg width={size} height={size} viewBox="0 0 15 15" fill="none" xmlns="http://www.w3.org/2000/svg">
        <path d="M7.81825 1.18188C7.64251 1.00615 7.35759 1.00615 7.18185 1.18188L4.18185 4.18188C4.00611 4.35762 4.00611 4.64254 4.18185 4.81828C4.35759 4.99401 4.64251 4.99401 4.81825 4.81828L7.05005 2.58648V9.49996C7.05005 9.74849 7.25152 9.94996 7.50005 9.94996C7.74858 9.94996 7.95005 9.74849 7.95005 9.49996V2.58648L10.1819 4.81828C10.3576 4.99401 10.6425 4.99401 10.8182 4.81828C10.994 4.64254 10.994 4.35762 10.8182 4.18188L7.81825 1.18188ZM2.5 9.99997C2.77614 9.99997 3 10.2238 3 10.5V12C3 12.5538 3.44565 13 3.99635 13H11.0012C11.5529 13 12 12.5528 12 12V10.5C12 10.2238 12.2239 9.99997 12.5 9.99997C12.7761 9.99997 13 10.2238 13 10.5V12C13 13.104 12.1062 14 11.0012 14H3.99635C2.89019 14 2 13.103 2 12V10.5C2 10.2238 2.22386 9.99997 2.5 9.99997Z" fill="currentColor" />
    </svg>
);

type LiveAnalysisSessionRecordingProps = {
    recorderHostId?: string;
};

export default function LiveAnalysisSessionRecording({ recorderHostId }: LiveAnalysisSessionRecordingProps) {
    const analysisContext = useContext(LiveSessionContext);
    const recordedSampleCount = useCommittedSampleCount();
    const auth = useAuth();
    const state = analysisContext.recordingState;
    const registerRecorderControl = analysisContext.registerRecorderControl;
    const analysisContextRef = useRef(analysisContext);

    useEffect(() => {
        analysisContextRef.current = analysisContext;
    }, [analysisContext]);

    const canRecord = analysisContext.sessionGame !== null
        && (state === RecordingState.READY || state === RecordingState.RESUME_READY);

    const startInFlightRef = useRef(false);
    const [isStarting, setIsStarting] = useState(false);
    const stopInFlightRef = useRef<Promise<void> | null>(null);

    const [isUploading, setIsUploading] = useState(false);
    const [includeVideo, setIncludeVideo] = useState(true);
    const [uploadProgress, setUploadProgress] = useState(0);
    const capture = useSessionScreenCapture();
    const captureStream = capture?.stream ?? null;
    const [recordingWithVideo, setRecordingWithVideo] = useState(false);
    const videoStartLocked = isStarting || analysisContext.recordingActive || Boolean(analysisContext.recordingFileKey)
        || (state !== RecordingState.READY && state !== RecordingState.CHECKING);
    const captureStarting = capture?.state === 'starting';
    const video = useSessionVideo(recordingWithVideo ? captureStream : null, analysisContext.recordingFileKey,
        state === RecordingState.RECORDING && !isUploading && uploadProgress < 100);
    const { stop: stopVideo, refresh: refreshVideos } = video;
    const [uploadStatus, setUploadStatus] = useState('');
    const [uploadError, setUploadError] = useState<string | null>(null);
    const [showRetryButton, setShowRetryButton] = useState(false);
    const [uploadDialogOpen, setUploadDialogOpen] = useState(false);
    const [dataStructureOpen, setDataStructureOpen] = useState(false);
    const [recordingUnavailable, setRecordingUnavailable] = useState<string | null>(null);
    const [recorderHost, setRecorderHost] = useState<HTMLElement | null>(null);

    useEffect(() => {
        if (!recorderHostId) {
            setRecorderHost(null);
            return;
        }
        setRecorderHost(document.getElementById(recorderHostId));
        return () => setRecorderHost(null);
    }, [analysisContext.sessionGame, recorderHostId]);

    const uploadInFlightRef = useRef(false);
    const uploadCompletedRef = useRef(false);
    const hasRecordedData = Boolean(analysisContext.recordingFileKey)
        && (
            recordedSampleCount > 0
            || state === RecordingState.RECORDING
            || state === RecordingState.UPLOAD_READY
        );

    const uploadStatusLabel = isUploading
        ? 'Uploading...'
        : (state === RecordingState.HOLDING || state === RecordingState.RESUME_READY) && hasRecordedData
            ? 'Upload available (recording paused)'
            : hasRecordedData
                ? 'Ready to upload'
                : 'No data recorded';
    const uploadStatusColor = isUploading
        ? 'blue'
        : (state === RecordingState.HOLDING || state === RecordingState.RESUME_READY) && hasRecordedData
            ? 'amber'
            : hasRecordedData
                ? 'green'
                : 'gray';



    const stopRecordingProcess = useCallback(async (reason: StopReason) => {
        if (stopInFlightRef.current) return stopInFlightRef.current;
        stopInFlightRef.current = (async () => {
            try {
                await analysisContextRef.current.stopRecordingSession(reason);
            } finally {
                startInFlightRef.current = false;
                stopInFlightRef.current = null;
            }
        })();
        return stopInFlightRef.current;
    }, []);

    useEffect(() => {
        if (recordingWithVideo && state === RecordingState.RECORDING && (!captureStream || video.error)) {
            void stopRecordingProcess('complete').catch(() => undefined);
        }
    }, [captureStream, recordingWithVideo, state, stopRecordingProcess, video.error]);


    const startRecording = useCallback(async () => {
        if (!canRecord || captureStarting || startInFlightRef.current) {
            return;
        }

        startInFlightRef.current = true;
        const ctx = analysisContextRef.current;
        const sessionGame = ctx.sessionGame;
        if (!sessionGame) {
            startInFlightRef.current = false;
            return;
        }
        const newSessionName = `Racing Session ${new Date().toLocaleString()}`;
        const metadata: LiveRecordingMetadata = {
            sessionName: newSessionName,
            mapName: '',
            carName: '',
            gameRecordedFrom: sessionGame,
        };
        setRecordingUnavailable(null);
        setIncludeVideo(true);
        setRecordingWithVideo(Boolean(captureStream));
        setIsStarting(true);
        try {
            const result = captureStream
                ? await ctx.startRecordingSession(sessionGame, stopVideo)
                : await ctx.startRecordingSession(sessionGame);
            if (!result.ok) {
                if (result.error.type === 'unsupported-recording-game') {
                    setRecordingUnavailable('Live recording for this simulator is coming soon.');
                } else {
                    setRecordingUnavailable(result.error.message);
                }
            } else {
                ctx.setRecordingMetadata(metadata);
            }
        } catch (error) {
            console.error('Failed to start recording session', error);
            setRecordingUnavailable(error instanceof Error ? error.message : String(error));
        } finally {
            startInFlightRef.current = false;
            setIsStarting(false);
        }
    }, [canRecord, captureStarting, captureStream, stopVideo]);

    useEffect(() => {
        return () => {
            if (analysisContextRef.current.recordingActive) {
                void stopRecordingProcess('complete').catch(() => undefined);
            }
        };
    }, [stopRecordingProcess]);

    const cleanupRecordingFiles = useCallback(async (filePath: string) => {
        const videos = await window.sessionVideo?.list(filePath) ?? [];
        for (const clip of videos) await window.sessionVideo!.delete(clip.filePath);
        const result = await window.electronAPI?.deleteTempFile?.(filePath);
        if (!result?.success) throw new Error(result?.error || 'Could not delete the local telemetry file.');
    }, []);

    const resetRecorderUi = useCallback(() => {
        uploadInFlightRef.current = false;
        uploadCompletedRef.current = false;
        setDataStructureOpen(false);
        setUploadProgress(0); setUploadStatus(''); setUploadError(null); setShowRetryButton(false); setUploadDialogOpen(false); setIsUploading(false);
        startInFlightRef.current = false;
        setIsStarting(false);
        stopInFlightRef.current = null;
        setRecordingUnavailable(null);
        setRecordingWithVideo(false);
    }, []);

    const returnToDetectionGate = useCallback(() => {
        resetRecorderUi();
        analysisContextRef.current.endLiveSession();
    }, [resetRecorderUi]);

    useEffect(() => {
        if (analysisContext.sessionGame === null) {
            resetRecorderUi();
        }
    }, [analysisContext.sessionGame, resetRecorderUi]);

    const handleUpload = useCallback(async () => {
        if (uploadInFlightRef.current) return false;
        const initialContext = analysisContextRef.current;
        const canAttemptUpload = Boolean(initialContext.recordingFileKey)
            && (
                liveTelemetryStore.getSnapshot().committedSampleCount > 0
                || initialContext.recordingState === RecordingState.RECORDING
                || initialContext.recordingState === RecordingState.UPLOAD_READY
            );
        if (!canAttemptUpload) { setUploadError('No telemetry data available for upload'); setShowRetryButton(false); return false; }
        if (!initialContext.recordingMetadata?.sessionName || !initialContext.recordingMetadata?.mapName || !initialContext.sessionGame || !auth?.userEmail) { setUploadError('Missing required session or user information'); setShowRetryButton(false); return false; }
        uploadInFlightRef.current = true; setIsUploading(true); setUploadProgress(0); setUploadStatus('Preparing telemetry data...'); setUploadError(null); setShowRetryButton(false);
        try {
            if (!uploadCompletedRef.current) {
                try {
                    await stopVideo().catch((error) => { if (includeVideo) throw error; });
                } finally {
                    if (initialContext.recordingState === RecordingState.RECORDING) {
                        await initialContext.stopRecordingSession('manual');
                    }
                }
                const uploadContext = analysisContextRef.current;
                const videos = includeVideo ? await refreshVideos() : [];
                const metadata: UploadReacingSessionInitDto = {
                    sessionName: uploadContext.recordingMetadata!.sessionName,
                    mapName: uploadContext.recordingMetadata!.mapName,
                    carName: uploadContext.recordingMetadata!.carName,
                    userId: auth?.userProfile.id || 'unknown',
                    game_recorded_from: uploadContext.recordingMetadata!.gameRecordedFrom,
                };
                await uploadRecording({
                    metadata,
                    filePath: uploadContext.recordingFileKey!,
                    stream: uploadContext.streamRecordedTelemetry,
                    videos,
                    onProgress: (progress, status) => { setUploadProgress(progress); setUploadStatus(status); },
                });
                uploadCompletedRef.current = true;
            }
            const uploadContext = analysisContextRef.current;
            setUploadStatus('Removing local recording files...');
            if (uploadContext.recordingFileKey) await cleanupRecordingFiles(uploadContext.recordingFileKey);
            setUploadProgress(100); setUploadStatus('Upload completed successfully!');
            uploadContext.clearPersistedDraft?.();
            setTimeout(() => { setIsUploading(false); setTimeout(() => returnToDetectionGate(), POST_SUCCESS_DIALOG_CLOSE_MS); }, POST_UPLOAD_RESET_DELAY_MS);
            uploadInFlightRef.current = false;
            return true;
        } catch (e: any) {
            const errorMessage = e?.message || (e instanceof Error ? e.message : 'Upload failed');
            setUploadError(uploadCompletedRef.current ? `Upload succeeded, but local cleanup failed: ${errorMessage}` : errorMessage);
            setIsUploading(false);
            setShowRetryButton(true);
            uploadInFlightRef.current = false;
            return false;
        }
    }, [auth, cleanupRecordingFiles, returnToDetectionGate, stopVideo, refreshVideos, includeVideo]);

    const handleDiscardSession = useCallback(async () => {
        if (uploadInFlightRef.current) return;
        setDataStructureOpen(false);
        const discardContext = analysisContextRef.current;
        const fileKey = discardContext.recordingFileKey;
        await stopVideo().catch(() => undefined);
        if (discardContext.recordingState === RecordingState.RECORDING) {
            try {
                await stopRecordingProcess('manual');
            } catch { /* the main process has already torn down the failed pipeline */ }
        }
        if (fileKey) {
            try {
                await cleanupRecordingFiles(fileKey);
            } catch (error) {
                setUploadError(error instanceof Error ? error.message : String(error));
                return;
            }
        }
        discardContext.clearPersistedDraft?.();
        returnToDetectionGate();
    }, [cleanupRecordingFiles, returnToDetectionGate, stopRecordingProcess, stopVideo]);
    const handleRetryUpload = useCallback(() => { setUploadError(null); setShowRetryButton(false); setUploadProgress(0); handleUpload(); }, [handleUpload]);

    const openUploadDialog = useCallback(() => {
        if (isUploading) {
            return;
        }
        const ctx = analysisContextRef.current;
        if (ctx.recordingMetadata) {
            const trackName = ctx.staticData?.Static_track;
            const carName = ctx.staticData?.Static_car_model;
            ctx.setRecordingMetadata({
                ...ctx.recordingMetadata,
                mapName: typeof trackName === 'string' && trackName ? trackName : ctx.recordingMetadata.mapName || 'Unknown Track',
                carName: typeof carName === 'string' && carName ? carName : ctx.recordingMetadata.carName || 'Unknown Car',
            });
        }
        setUploadDialogOpen(true);
    }, [isUploading]);

    const closeUploadDialog = useCallback(() => {
        if (isUploading) {
            return;
        }
        setUploadDialogOpen(false);
    }, [isUploading]);

    const handleDialogOpenChange = useCallback((open: boolean) => {
        if (!open && isUploading) {
            return;
        }
        setUploadDialogOpen(open);
    }, [isUploading]);

    const { streamRecordedTelemetry, recordingFileKey } = analysisContext;
    const readRecordedStructure = useCallback((onChunk: (records: unknown[]) => void) => (
        streamRecordedTelemetry(onChunk, undefined, recordingFileKey ?? undefined)
    ), [streamRecordedTelemetry, recordingFileKey]);

    useEffect(() => {
        if (!uploadDialogOpen) setDataStructureOpen(false);
    }, [uploadDialogOpen]);

    useEffect(() => {
        const control = { openUploadFlow: openUploadDialog };
        registerRecorderControl(control);
        return () => registerRecorderControl(null);
    }, [openUploadDialog, registerRecorderControl]);

    const uploadDialog = (
        <AlertDialog.Root open={uploadDialogOpen} onOpenChange={handleDialogOpenChange}>
            <AlertDialog.Content maxWidth="600px" onEscapeKeyDown={(e) => { if (isUploading) e.preventDefault(); }}>
                <AlertDialog.Title>Finish Live Session</AlertDialog.Title>
                <AlertDialog.Description size="2">
                    Upload the telemetry and recorded video, discard them, or keep the current session open.
                </AlertDialog.Description>
                {(isUploading || showRetryButton || uploadError) && (
                    <Box my="4">
                        {isUploading && (
                            <>
                                <Flex justify="between" mb="2"><Text size="2" weight="medium">{uploadStatus}</Text><Text size="2" color="gray">{uploadProgress}%</Text></Flex>
                                <Box width="100%" height="8px" style={{ backgroundColor: 'var(--gray-a5)', borderRadius: 'var(--radius-2)', overflow: 'hidden' }}>
                                    <Box height="100%" style={{ width: `${uploadProgress}%`, backgroundColor: uploadError ? 'var(--red-9)' : 'var(--blue-9)', transition: 'width 0.3s ease' }} />
                                </Box>
                            </>
                        )}
                        {uploadError && <Text size="2" color="red" mt="2">{uploadError}</Text>}
                        {showRetryButton && !isUploading && <Flex mt="2" gap="2"><Button size="1" variant="outline" onClick={handleRetryUpload}>{uploadCompletedRef.current ? 'Retry Cleanup' : 'Retry Upload'}</Button></Flex>}
                    </Box>
                )}
                <Card size="4">
                    <Heading as="h3" size="6" trim="start" mb="5">Session <Text as="div" size="3" weight="bold" color="blue">{analysisContext.recordingMetadata?.sessionName || 'Unknown Session'}</Text></Heading>
                    <Grid columns="2" gapX="4" gapY="5">
                        <Box>
                            <Text as="div" size="2" mb="1" color="gray">Map</Text>
                            <Text as="div" size="3" mb="1" weight="bold">{analysisContext.recordingMetadata?.mapName || analysisContext.staticData.Static_track || 'Unknown Map'}</Text>
                            <Text as="div" size="2">Practice session</Text>
                        </Box>
                        <Box>
                            <Text as="div" size="2" mb="1" color="gray">Car</Text>
                            <Text as="div" size="3" weight="bold">{analysisContext.recordingMetadata?.carName || analysisContext.staticData.Static_car_model || 'Unknown Car'}</Text>
                        </Box>
                        <Flex direction="column" gap="1" gridColumn="1 / -1">
                            <Flex justify="between"><Text size="3" mb="1" weight="bold">Status</Text><Text size="2" color={uploadStatusColor}>{uploadStatusLabel}</Text></Flex>
                        </Flex>
                    </Grid>
                </Card>
                <Box my="3">
                    <label>
                        <input type="checkbox" checked={includeVideo} disabled={isUploading}
                            onChange={(event) => setIncludeVideo(event.target.checked)} /> Include recorded video
                    </label>
                    <Text as="p" size="2" color="gray">
                        {video.saving ? 'The video will be saved before uploading.' : video.clips.length
                            ? `Local video, ${(video.clips[0].size / 1048576).toFixed(1)} MB.`
                            : 'No video recorded. Share your game screen before starting a new session recording to include video.'}
                    </Text>
                    <Text as="p" size="2" color="gray">Local telemetry and video are deleted after upload or discard, even if video is excluded.</Text>
                    {video.error && <Text as="p" size="2" color="red" role="alert">{video.error} Uncheck “Include recorded video” to upload telemetry only.</Text>}
                </Box>
                <details className="data-structure" open={dataStructureOpen} onToggle={(event) => setDataStructureOpen(event.currentTarget.open)}>
                    <summary>Telemetry data structure</summary>
                    {dataStructureOpen && (
                        <>
                            <p className="data-structure__message">Field names and types in the upload data. Expand objects and arrays to inspect nested fields.</p>
                            {analysisContext.sessionGame === 'iracing' ? (
                                <div key={recordingFileKey}>
                                    <DataStructureSection title="iracing_live" description="Data recorded live by the app." readRecords={readRecordedStructure} />
                                </div>
                            ) : (
                                <DataStructurePreview key={recordingFileKey} readRecords={readRecordedStructure} />
                            )}
                        </>
                    )}
                </details>
                <Flex gap="3" mt="4" justify="end" wrap="wrap">
                    {!isUploading && uploadProgress < 100 && (
                        <>
                            <Button variant="outline" color="gray" onClick={closeUploadDialog}>Keep Session</Button>
                            <Button variant="outline" color="red" onClick={() => { void handleDiscardSession(); }}>Discard Session</Button>
                            <Button onClick={() => { void handleUpload(); }} disabled={isUploading || !hasRecordedData || uploadCompletedRef.current}>Upload Session</Button>
                        </>
                    )}
                    {isUploading && uploadProgress < 100 && (<Button variant="outline" disabled><Spinner size="1" />Uploading...</Button>)}
                    {!isUploading && uploadProgress === 100 && (<Button onClick={closeUploadDialog}>Close</Button>)}
                </Flex>
            </AlertDialog.Content>
        </AlertDialog.Root>
    );

    const controlButtons = useMemo(() => {
        switch (state) {
            case RecordingState.CHECKING:
                return (
                    <Button radius="full" variant="outline" color="gray" disabled>
                        <Flex align="center" gap="2">
                            <Spinner size="1" />
                            <span>Looking for live session…</span>
                        </Flex>
                    </Button>
                );
            case RecordingState.READY:
                return (
                    <Button radius="full" color="blue" disabled={!canRecord || isStarting || captureStarting} onClick={() => { if (canRecord) { void startRecording(); } }}>
                        <Flex align="center" gap="2">
                            <PlayIcon size={14} />
                            <span>Start Recording</span>
                        </Flex>
                    </Button>
                );
            case RecordingState.RECORDING:
                return (
                    <Button radius="full" color="red" onClick={() => {
                        void stopRecordingProcess('manual').catch((error) => {
                            setRecordingUnavailable(error instanceof Error ? error.message : String(error));
                        });
                    }}>
                        <Flex align="center" gap="2">
                            <StopIcon size={14} />
                            <span>Stop Recording</span>
                        </Flex>
                    </Button>
                );
            case RecordingState.HOLDING:
            case RecordingState.RESUME_READY: {
                return (
                    <Flex align="center" gap="2">
                        <Button radius="full" variant="outline" color="blue" disabled={!canRecord || isStarting || captureStarting || isUploading} onClick={() => { void startRecording(); }}>
                            <Flex align="center" gap="2">
                                <PlayIcon size={14} />
                                <span>Resume</span>
                            </Flex>
                        </Button>
                        <Button radius="full" color="green" onClick={openUploadDialog} disabled={!hasRecordedData || isUploading}>
                            <Flex align="center" gap="2">
                                <UploadIcon size={14} />
                                <span>Upload Session</span>
                            </Flex>
                        </Button>
                    </Flex>
                );
            }
            case RecordingState.UPLOAD_READY:
                return (
                    <Flex align="center" gap="2">
                        <Button radius="full" color="green" onClick={openUploadDialog} disabled={!hasRecordedData || isUploading}>
                            <Flex align="center" gap="2">
                                <UploadIcon size={14} />
                                <span>Upload Session</span>
                            </Flex>
                        </Button>
                        <Button radius="full" variant="outline" color="gray" onClick={() => { void handleDiscardSession(); }} disabled={isUploading}>
                            <span>Discard</span>
                        </Button>
                    </Flex>
                );
            default:
                return null;
        }
    }, [state, canRecord, isStarting, captureStarting, startRecording, stopRecordingProcess, hasRecordedData, isUploading, openUploadDialog, handleDiscardSession]);

    const isRecording = state === RecordingState.RECORDING;
    const isPaused = state === RecordingState.HOLDING || state === RecordingState.RESUME_READY;
    const channelLabel =
        state === RecordingState.CHECKING ? 'TELEMETRY · SCANNING' :
        state === RecordingState.READY ? 'TELEMETRY · LIVE' :
        state === RecordingState.RECORDING ? 'REC · LIVE' :
        state === RecordingState.HOLDING ? 'REC · PAUSED' :
        state === RecordingState.RESUME_READY ? 'REC · STANDBY' :
        state === RecordingState.UPLOAD_READY ? 'REC · STOPPED' :
        'TELEMETRY';
    const channelMod =
        isRecording ? 'live-recording-bar__channel--rec' :
        isPaused ? 'live-recording-bar__channel--paused' :
        state === RecordingState.READY ? 'live-recording-bar__channel--live' :
        state === RecordingState.UPLOAD_READY ? 'live-recording-bar__channel--stopped' :
        '';
    if (!recorderHost) return null;

    return createPortal(
        <Box className={`live-recording-bar ${isRecording ? 'live-recording-bar--rec' : ''}`} position="relative" mb="5" style={{ marginLeft: 'max(24px, 10%)', marginRight: 'max(24px, 10%)' }}>
            <Flex align="center" wrap="wrap" position="relative" className="live-recording-bar__inner">
                <Flex gap="3" align="center" wrap="wrap" p="3" style={{ minWidth: 0, flex: 1 }}>

                    <div className={`live-recording-bar__channel ${channelMod}`}>
                        <span className="live-recording-bar__channel-dot" />
                        {channelLabel}
                    </div>

                    {controlButtons}
                    {recordingUnavailable && (
                        <Text size="2" color="amber">{recordingUnavailable}</Text>
                    )}
                    {uploadDialog}

                </Flex>
                <div className="live-recording-bar__status">
                    <div className="live-recording-bar__status-row">
                        <span className="live-recording-bar__status-label">SAMPLES</span>
                        <span className="live-recording-bar__status-value live-recording-bar__status-value--mono">
                            {recordedSampleCount.toLocaleString()}
                        </span>
                    </div>
                </div>

            </Flex>
                    <SessionScreenCaptureControls startDisabled={videoStartLocked} />
                    <Text size="1" color={video.saving ? 'red' : 'gray'} role="status">
                        {video.saving ? 'Recording video with one telemetry sample per frame' : video.clips.length ? 'Video saved locally'
                            : videoStartLocked ? 'Video can only start with a new session recording.'
                                : 'Share a screen before Start Recording to record video with telemetry.'}
                    </Text>
                    {video.clips.length > 0 && <Button size="1" variant="outline" onClick={() => {
                        void window.sessionVideo?.reveal(video.clips[0].filePath).catch((error) => setRecordingUnavailable(error.message));
                    }}>Show local video</Button>}
                    {video.error && <Text size="1" color="red" role="alert">{video.error}</Text>}
        </Box>,
        recorderHost,
    );
}
