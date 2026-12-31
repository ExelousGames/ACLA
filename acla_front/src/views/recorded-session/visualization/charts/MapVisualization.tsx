import React, { forwardRef, useCallback, useContext, useEffect, useImperativeHandle, useMemo, useRef, useState } from 'react';
import { Badge, Box, Button, Card, Flex, Select, Slider, Text } from '@radix-ui/themes';
import { PauseIcon, PlayIcon, ReloadIcon } from '@radix-ui/react-icons';
import { AnalysisContext } from '../../analysis-context';
import { useRecordedSessionData } from '../../data/RecordedSessionDataProvider';
import { useAiLabels } from 'contexts/AiLabelsContext';
import { useCircuitMaps } from 'contexts/CircuitMapsContext';
import { CircuitMapDto } from 'views/circuit-maps/circuit-map-types';
import { VisualizationProps } from 'views/session-shared/visualization/visualization-types';
import { NamedOperationComponentHandle } from 'contexts/OperationComponentRefContext';
import { runVisualizationBooleanCallback } from '../../../session-shared/visualization/visualization-component-callbacks';
import { ComponentDisableFailedError, VisualizationUpdateFailedError } from 'contexts/OperationComponentError';
import {
    buildCircuitTrackLayout,
    buildSessionPointsTrackLayout,
    CircuitTrackLayout,
    getAccTelemetryTrackKey
} from '../../../session-shared/visualization/charts/circuitTrackLayout';
import {
    CarPoint,
    getPlaybackFrameIndex,
    parseTelemetryFrames,
    segmentVisiblePoints,
    TelemetryFrame,
    Vec3,
    VisibilitySample
} from '../../../session-shared/visualization/charts/mapTelemetry';
import {
    getSegmentTrackSectionText,
    resolveActiveSegmentLabelTexts,
    resolveSegmentLabelTexts,
    SegmentClassificationSegment
} from '../../../session-shared/visualization/charts/segmentClassificationDisplay';
import {
    RecordedActiveSegmentSummary,
} from 'views/recorded-session/recorded-session-analysis';
import {
    SegmentClassificationResult,
} from 'views/session-shared/segment-classification';
import '../../../session-shared/visualization/charts/MapVisualization.css';
import TelemetryOverview from './TelemetryOverview';
import './MapVisualization.css';

type LoadState = {
    status: 'idle' | 'loading' | 'ready' | 'empty' | 'error';
    message?: string;
};

type SegmentOverlayRun = {
    color: string;
    points: Vec3[];
};

type ProjectedPoint = Vec3 & {
    screenX: number;
    screenY: number;
    depth: number;
};

const AXES = ['x', 'y', 'z'] as const;
type AxisName = typeof AXES[number];
type AxisFlipState = Record<AxisName, boolean>;
type CameraMode = 'driver' | 'fit';

const RECORDED_RENDER_FRAME_LIMIT = 900;
const MAX_PLAYBACK_DELTA_SECONDS = 0.25;
const FIT_ZOOM = 1;
const DRIVER_FOCUS_ZOOM = 2.8;
const MIN_ZOOM = 0.35;
const MAX_ZOOM = 24;
const PLAYER_COLOR = '#00e676';
const OPPONENT_COLORS = ['#29b6f6', '#ffca28', '#ef5350', '#ab47bc', '#ff8a65', '#26c6da'];
const SEGMENT_OVERLAY_COLORS = ['#ffca28', '#29b6f6', '#ef5350', '#ab47bc', '#ff8a65', '#26c6da', '#ec407a', '#66bb6a'];

const getCarColor = (carKey: string, isPlayer: boolean): string => {
    if (isPlayer) return PLAYER_COLOR;

    let hash = 0;
    for (let index = 0; index < carKey.length; index += 1) {
        hash = ((hash << 5) - hash + carKey.charCodeAt(index)) | 0;
    }

    return OPPONENT_COLORS[Math.abs(hash) % OPPONENT_COLORS.length];
};

const getSegmentColor = (segment: SegmentClassificationSegment, index: number): string => {
    const key = segment.labels?.map((label) => label.label_name).join('|') || segment.track_section || segment.id || String(index);
    let hash = index;

    for (let charIndex = 0; charIndex < key.length; charIndex += 1) {
        hash = ((hash << 5) - hash + key.charCodeAt(charIndex)) | 0;
    }

    return SEGMENT_OVERLAY_COLORS[Math.abs(hash) % SEGMENT_OVERLAY_COLORS.length];
};

const getLastFrameIndex = (frames: TelemetryFrame[]): number => Math.max(0, frames.length - 1);

const formatTime = (seconds: number): string => {
    if (!Number.isFinite(seconds) || seconds < 0) return '0:00.0';
    const minutes = Math.floor(seconds / 60);
    const wholeSeconds = Math.floor(seconds % 60).toString().padStart(2, '0');
    const tenths = Math.floor((seconds % 1) * 10);
    return `${minutes}:${wholeSeconds}.${tenths}`;
};

const getBounds = (frames: TelemetryFrame[], trackLayout: CircuitTrackLayout, verticalAxis: 'y' | 'z') => {
    const positions: Vec3[] = [];
    frames.forEach((frame) => frame.cars.forEach((car) => positions.push(car.position)));
    positions.push(...trackLayout.allPoints);

    if (positions.length === 0) {
        return {
            minX: -100,
            maxX: 100,
            minY: -100,
            maxY: 100,
            minZ: -100,
            maxZ: 100,
            center: { x: 0, y: 0, z: 0 },
            span: 200
        };
    }

    const first = positions[0];
    let minX = first.x;
    let maxX = first.x;
    let minY = first.y;
    let maxY = first.y;
    let minZ = first.z;
    let maxZ = first.z;

    positions.forEach((point) => {
        minX = Math.min(minX, point.x);
        maxX = Math.max(maxX, point.x);
        minY = Math.min(minY, point.y);
        maxY = Math.max(maxY, point.y);
        minZ = Math.min(minZ, point.z);
        maxZ = Math.max(maxZ, point.z);
    });

    const span = Math.max(maxX - minX, verticalAxis === 'y' ? maxY - minY : maxZ - minZ, 1);

    return {
        minX,
        maxX,
        minY,
        maxY,
        minZ,
        maxZ,
        center: {
            x: (minX + maxX) / 2,
            y: (minY + maxY) / 2,
            z: (minZ + maxZ) / 2
        },
        span
    };
};

export interface MapVisualizationHandle extends NamedOperationComponentHandle {
    updateMap(data: any, config?: any): true;
    disableMap(): true;
}

const MapVisualization = forwardRef<MapVisualizationHandle, VisualizationProps>(({
    name,
    width = '100%',
    height = '100%',
    onUpdate,
    onDisable,
}, forwardedRef) => {
    const analysisContext = useContext(AnalysisContext);
    const recordedSessionData = useRecordedSessionData();
    const { runRecordedAiAnalysis, setRecordedPlaybackSummary } = analysisContext;
    const { getLabelName } = useAiLabels();
    const { getCircuitMapByTrack } = useCircuitMaps();
    const canvasRef = useRef<HTMLCanvasElement | null>(null);
    const wrapperRef = useRef<HTMLDivElement | null>(null);
    const currentPlaybackTimeRef = useRef(0);
    const playbackRef = useRef<{ animationId: number | null; lastTick: number | null; elapsed: number }>({
        animationId: null,
        lastTick: null,
        elapsed: 0
    });

    const [canvasSize, setCanvasSize] = useState({ width: 800, height: 520 });
    // Keep original row indices so the overview follows the same sample as the map.
    const recordedFrames = useMemo(() => recordedSessionData.status === 'ready'
        ? parseTelemetryFrames(recordedSessionData.table) : [], [recordedSessionData]);
    const [loadState, setLoadState] = useState<LoadState>({ status: 'idle' });
    const [playbackIndex, setPlaybackIndex] = useState(0);
    const [isPlaying, setIsPlaying] = useState(false);
    const [playbackSpeed, setPlaybackSpeed] = useState(1);
    const [cameraMode, setCameraMode] = useState<CameraMode>('driver');
    const [zoom, setZoom] = useState(DRIVER_FOCUS_ZOOM);
    const [axisFlip, setAxisFlip] = useState<AxisFlipState>({ x: false, y: false, z: false });
    const [circuitMap, setCircuitMap] = useState<CircuitMapDto | null>(null);
    const handle = useMemo<MapVisualizationHandle>(() => ({
        getComponentName: () => name,
        updateMap: (data, config) => runVisualizationBooleanCallback(
            name,
            VisualizationUpdateFailedError,
            `Failed to update chart '${name}'.`,
            onUpdate ? () => onUpdate(data, config) : undefined,
        ),
        disableMap: () => runVisualizationBooleanCallback(
            name,
            ComponentDisableFailedError,
            `Component '${name}' could not be disabled.`,
            onDisable,
        ),
    }), [name, onDisable, onUpdate]);
    useImperativeHandle(forwardedRef, () => handle, [handle]);

    const selectedSessionId = analysisContext.sessionSelected?.SessionId || '';
    const isLocalSession = analysisContext.sessionSelected?.storage === 'local';
    const sessionGame = analysisContext.sessionSelected?.game_recorded_from ?? (isLocalSession ? 'iracing_recorded' : 'acc');
    // Both Assetto Corsa adapters store the track plane in X/Y and altitude in Z.
    const verticalAxis = sessionGame === 'ac' || sessionGame === 'acc' ? 'y' : 'z';
    const depthAxis = verticalAxis === 'y' ? 'z' : 'y';
    const circuitSourceTrackKey = useMemo(() => getAccTelemetryTrackKey(
        analysisContext.sessionSelected?.map,
        analysisContext.mapSelected
    ), [
        analysisContext.mapSelected,
        analysisContext.sessionSelected?.map
    ]);
    const circuitTrackLayout = useMemo(() => (
        circuitMap
            ? buildCircuitTrackLayout(circuitMap)
            : buildSessionPointsTrackLayout(analysisContext.sessionSelected?.points, verticalAxis)
    ), [analysisContext.sessionSelected?.points, circuitMap, verticalAxis]);
    const frames = recordedFrames;
    const currentFrame = recordedFrames[playbackIndex];
    const currentTelemetry = currentFrame?.sourceIndex !== undefined
        ? recordedSessionData.table[currentFrame.sourceIndex] : undefined;
    const recordedAiAnalysis = analysisContext.recordedAiAnalysis;
    const isCurrentRecordedAnalysis = Boolean(selectedSessionId)
        && recordedAiAnalysis.sessionId === selectedSessionId;
    const segmentClassification: SegmentClassificationResult | null = isCurrentRecordedAnalysis
        ? recordedAiAnalysis.result
        : null;
    const segmentLoadState = useMemo<LoadState>(() => {
        if (!selectedSessionId) {
            return { status: 'idle' };
        }
        if (!isCurrentRecordedAnalysis) {
            return { status: 'idle' };
        }
        if (recordedAiAnalysis.status === 'loading') {
            return { status: 'loading', message: recordedAiAnalysis.message || 'Running AI segment analysis...' };
        }
        if (recordedAiAnalysis.status === 'ready') {
            return { status: 'ready', message: recordedAiAnalysis.message };
        }
        if (recordedAiAnalysis.status === 'empty') {
            return { status: 'empty', message: recordedAiAnalysis.message || 'AI analysis found no classified segments.' };
        }
        if (recordedAiAnalysis.status === 'error') {
            return { status: 'error', message: recordedAiAnalysis.message || 'Failed to run AI segment analysis.' };
        }
        return { status: 'idle' };
    }, [
        isCurrentRecordedAnalysis,
        recordedAiAnalysis.message,
        recordedAiAnalysis.status,
        selectedSessionId
    ]);
    const renderStartIndex = Math.max(0, playbackIndex - RECORDED_RENDER_FRAME_LIMIT + 1);
    const visibleFrames = useMemo(() => (
        recordedFrames.slice(renderStartIndex, playbackIndex + 1)
    ), [playbackIndex, recordedFrames, renderStartIndex]);
    const bounds = useMemo(() => (
        getBounds(frames, circuitTrackLayout, verticalAxis)
    ), [circuitTrackLayout, frames, verticalAxis]);
    const duration = recordedFrames.length > 1
        ? Math.max(0, recordedFrames[recordedFrames.length - 1].time - recordedFrames[0].time)
        : 0;
    const currentPlaybackTime = currentFrame && recordedFrames.length > 0
        ? Math.max(0, currentFrame.time - recordedFrames[0].time)
        : 0;
    const currentPlayerKey = currentFrame?.playerKey || 'slot:0';
    const driverCameraTarget = useMemo(() => (
        currentFrame?.cars.find((car) => car.key === currentPlayerKey)?.position || null
    ), [currentFrame, currentPlayerKey]);
    const segmentOverlayRuns = useMemo<SegmentOverlayRun[]>(() => {
        if (!segmentClassification?.segments?.length) {
            return [];
        }

        return segmentClassification.segments
            .map((segment, index) => {
                const points: Vec3[] = [];

                visibleFrames.forEach((frame) => {
                    const sourceIndex = frame.sourceIndex;
                    if (sourceIndex === undefined || sourceIndex < segment.start_index || sourceIndex >= segment.end_index) {
                        return;
                    }

                    const playerKey = frame.playerKey || 'slot:0';
                    const playerCar = frame.cars.find((car) => car.key === playerKey) || frame.cars[0];
                    if (playerCar) {
                        points.push(playerCar.position);
                    }
                });

                return {
                    color: getSegmentColor(segment, index),
                    points
                };
            })
            .filter((run) => run.points.length > 1);
    }, [segmentClassification, visibleFrames]);
    const activeSegmentSummary = useMemo<RecordedActiveSegmentSummary | null>(() => {
        if (!currentFrame || !segmentClassification?.segments?.length || currentFrame.sourceIndex === undefined) {
            return null;
        }

        const activeSegment = segmentClassification.segments.find((segment) => (
            currentFrame.sourceIndex !== undefined
            && currentFrame.sourceIndex >= segment.start_index
            && currentFrame.sourceIndex < segment.end_index
        ));

        if (!activeSegment || currentFrame.sourceIndex === undefined) {
            return null;
        }

        return {
            segmentId: activeSegment.id,
            startIndex: activeSegment.start_index,
            endIndex: activeSegment.end_index,
            trackSection: getSegmentTrackSectionText(activeSegment),
            labels: resolveActiveSegmentLabelTexts(activeSegment, currentFrame.sourceIndex, getLabelName)
        };
    }, [currentFrame, getLabelName, segmentClassification]);

    useEffect(() => {
        currentPlaybackTimeRef.current = currentPlaybackTime;
        if (!isPlaying) {
            playbackRef.current.elapsed = currentPlaybackTime;
        }
    }, [currentPlaybackTime, isPlaying]);

    useEffect(() => {
        let cancelled = false;

        if (!circuitSourceTrackKey || isLocalSession || sessionGame !== 'acc') {
            setCircuitMap(null);
            return;
        }

        const loadCircuitMap = async () => {
            const map = await getCircuitMapByTrack('acc', circuitSourceTrackKey);
            if (!cancelled) {
                setCircuitMap(map);
            }
        };

        void loadCircuitMap();

        return () => {
            cancelled = true;
        };
    }, [circuitSourceTrackKey, getCircuitMapByTrack, isLocalSession, sessionGame]);

    useEffect(() => {
        const wrapper = wrapperRef.current;
        if (!wrapper) return;

        const observer = new ResizeObserver((entries) => {
            const entry = entries[0];
            if (!entry) return;
            const nextWidth = Math.max(1, Math.floor(entry.contentRect.width));
            const nextHeight = Math.max(1, Math.floor(entry.contentRect.height));
            setCanvasSize({ width: nextWidth, height: nextHeight });
        });

        observer.observe(wrapper);
        return () => observer.disconnect();
    }, []);

    useEffect(() => {
        setPlaybackIndex(getLastFrameIndex(recordedFrames));
        setIsPlaying(false);
        setLoadState(recordedSessionData.status === 'ready'
            ? recordedFrames.length > 0
                ? { status: 'ready' }
                : { status: 'empty', message: 'No drawable trajectory data was found in this session.' }
            : { status: recordedSessionData.status, message: recordedSessionData.message });
    }, [recordedFrames, recordedSessionData]);

    const handleRunSegmentClassification = useCallback(async () => {
        if (!selectedSessionId || segmentLoadState.status === 'loading') {
            return;
        }

        try {
            await runRecordedAiAnalysis();
        } catch {
            // The session-analysis owner has already published its rendered error state.
        }
    }, [runRecordedAiAnalysis, selectedSessionId, segmentLoadState.status]);

    useEffect(() => {
        setRecordedPlaybackSummary({
            sessionId: selectedSessionId || null,
            sampleCount: recordedFrames.length,
            durationSeconds: duration,
            playbackIndex,
            playbackTimeSeconds: currentPlaybackTime,
            activeSegment: activeSegmentSummary
        });
    }, [
        activeSegmentSummary,
        currentPlaybackTime,
        duration,
        playbackIndex,
        recordedFrames.length,
        selectedSessionId,
        setRecordedPlaybackSummary
    ]);

    useEffect(() => {
        const playbackState = playbackRef.current;

        if (playbackState.animationId !== null) {
            cancelAnimationFrame(playbackState.animationId);
            playbackState.animationId = null;
        }

        if (!isPlaying || recordedFrames.length < 2) {
            playbackState.lastTick = null;
            playbackState.elapsed = currentPlaybackTimeRef.current;
            return;
        }

        let active = true;
        playbackState.lastTick = null;

        const tick = (now: number) => {
            if (!active) return;

            const state = playbackRef.current;
            const deltaSeconds = state.lastTick === null
                ? 0
                : Math.min((now - state.lastTick) / 1000, MAX_PLAYBACK_DELTA_SECONDS) * playbackSpeed;
            state.lastTick = now;
            state.elapsed += deltaSeconds;

            const nextIndex = getPlaybackFrameIndex(recordedFrames, state.elapsed);

            if (nextIndex === -1) {
                setPlaybackIndex(recordedFrames.length - 1);
                setIsPlaying(false);
                state.animationId = null;
                return;
            }

            setPlaybackIndex(nextIndex);
            state.animationId = requestAnimationFrame(tick);
        };

        playbackState.animationId = requestAnimationFrame(tick);

        return () => {
            active = false;
            if (playbackState.animationId !== null) {
                cancelAnimationFrame(playbackState.animationId);
                playbackState.animationId = null;
            }
        };
    }, [isPlaying, playbackSpeed, recordedFrames]);

    const projectPoint = useCallback((point: Vec3, size = canvasSize): ProjectedPoint => {
        const center = cameraMode === 'driver' && driverCameraTarget ? driverCameraTarget : bounds.center;
        const dx = (point.x - center.x) * (axisFlip.x ? -1 : 1);
        const vertical = (point[verticalAxis] - center[verticalAxis]) * (axisFlip[verticalAxis] ? -1 : 1);
        const padding = Math.max(24, Math.min(size.width, size.height) * 0.06);
        const spanX = Math.max(bounds.maxX - bounds.minX, 1);
        const spanVertical = Math.max(verticalAxis === 'y' ? bounds.maxY - bounds.minY : bounds.maxZ - bounds.minZ, 1);
        const scaleX = Math.max(1, size.width - padding * 2) / spanX;
        const scaleVertical = Math.max(1, size.height - padding * 2) / spanVertical;
        const scale = Math.min(scaleX, scaleVertical) * zoom;

        return {
            ...point,
            screenX: size.width / 2 + dx * scale,
            screenY: size.height / 2 - vertical * scale,
            depth: point[depthAxis] * (axisFlip[depthAxis] ? -1 : 1)
        };
    }, [axisFlip, bounds, cameraMode, canvasSize, depthAxis, driverCameraTarget, verticalAxis, zoom]);

    useEffect(() => {
        const canvas = canvasRef.current;
        if (!canvas) return;

        const context = canvas.getContext('2d');
        if (!context) return;

        const ratio = window.devicePixelRatio || 1;
        canvas.width = canvasSize.width * ratio;
        canvas.height = canvasSize.height * ratio;
        canvas.style.width = `${canvasSize.width}px`;
        canvas.style.height = `${canvasSize.height}px`;
        context.setTransform(ratio, 0, 0, ratio, 0, 0);

        const widthPx = canvasSize.width;
        const heightPx = canvasSize.height;
        context.clearRect(0, 0, widthPx, heightPx);

        const background = context.createLinearGradient(0, 0, widthPx, heightPx);
        background.addColorStop(0, '#070b10');
        background.addColorStop(0.55, '#0d151b');
        background.addColorStop(1, '#050608');
        context.fillStyle = background;
        context.fillRect(0, 0, widthPx, heightPx);

        const drawLine = (points: Vec3[], color: string, width: number, alpha = 1, dash?: number[]) => {
            if (points.length < 2) return;
            context.save();
            context.globalAlpha = alpha;
            context.strokeStyle = color;
            context.lineWidth = width;
            context.lineCap = 'round';
            context.lineJoin = 'round';
            if (dash) context.setLineDash(dash);
            context.beginPath();
            points.forEach((point, index) => {
                const projected = projectPoint(point);
                if (index === 0) {
                    context.moveTo(projected.screenX, projected.screenY);
                } else {
                    context.lineTo(projected.screenX, projected.screenY);
                }
            });
            context.stroke();
            context.restore();
        };

        const drawSegments = (segments: Vec3[][], color: string, width: number, alpha = 1, dash?: number[]) => {
            segments.forEach((segment) => drawLine(segment, color, width, alpha, dash));
        };

        const drawGrid = () => {
            const margin = bounds.span * 0.16;
            const minX = bounds.minX - margin;
            const maxX = bounds.maxX + margin;
            const minVertical = (verticalAxis === 'y' ? bounds.minY : bounds.minZ) - margin;
            const maxVertical = (verticalAxis === 'y' ? bounds.maxY : bounds.maxZ) + margin;
            const gridCount = 10;
            const groundPoint = (x: number, vertical: number): Vec3 => (
                verticalAxis === 'y' ? { x, y: vertical, z: 0 } : { x, y: 0, z: vertical }
            );

            context.save();
            context.lineWidth = 1;
            context.strokeStyle = 'rgba(255, 255, 255, 0.08)';
            for (let index = 0; index <= gridCount; index += 1) {
                const x = minX + ((maxX - minX) * index) / gridCount;
                const vertical = minVertical + ((maxVertical - minVertical) * index) / gridCount;
                drawLine([groundPoint(x, minVertical), groundPoint(x, maxVertical)], 'rgba(255,255,255,0.08)', 1);
                drawLine([groundPoint(minX, vertical), groundPoint(maxX, vertical)], 'rgba(255,255,255,0.08)', 1);
            }
            context.restore();
        };

        drawGrid();

        if (circuitTrackLayout.allPoints.length > 0) {
            circuitTrackLayout.surface.forEach((surface) => {
                if (surface.length < 3) return;

                context.save();
                context.fillStyle = 'rgba(18, 23, 26, 0.92)';
                context.strokeStyle = 'rgba(255,255,255,0.08)';
                context.lineWidth = 1;
                context.beginPath();
                surface.forEach((point, index) => {
                    const projected = projectPoint(point);
                    if (index === 0) {
                        context.moveTo(projected.screenX, projected.screenY);
                    } else {
                        context.lineTo(projected.screenX, projected.screenY);
                    }
                });
                context.closePath();
                context.fill();
                context.stroke();
                context.restore();
            });

            drawSegments(circuitTrackLayout.leftBoundary, 'rgba(255,255,255,0.34)', 4, 0.82);
            drawSegments(circuitTrackLayout.rightBoundary, 'rgba(255,255,255,0.34)', 4, 0.82);
            drawSegments(circuitTrackLayout.pitLane, 'rgba(102,187,106,0.46)', 4, 0.75, [10, 8]);
            drawSegments(circuitTrackLayout.centerLine, 'rgba(255,255,255,0.22)', 2, 0.72, [8, 14]);
        }

        const grouped = new Map<string, { car: CarPoint; samples: VisibilitySample[] }>();
        visibleFrames.forEach((frame) => {
            frame.cars.forEach((car) => {
                const existing = grouped.get(car.key);
                const sample = {
                    position: car.position,
                    visible: true
                };

                if (existing) {
                    existing.samples.push(sample);
                    existing.car = car;
                } else {
                    grouped.set(car.key, { car, samples: [sample] });
                }
            });
        });

        const playerKey = currentFrame?.playerKey || visibleFrames.find((frame) => frame.playerKey)?.playerKey || 'slot:0';
        const groupedEntries = Array.from(grouped.entries()).sort(([keyA], [keyB]) => {
            if (keyA === playerKey) return 1;
            if (keyB === playerKey) return -1;
            return keyA.localeCompare(keyB);
        });

        groupedEntries.forEach(([key, item]) => {
            const isPlayer = key === playerKey;
            const color = getCarColor(key, isPlayer);
            const segments = segmentVisiblePoints(item.samples);
            const shadowSegments = segments.map((segment) => segment.map((point) => ({ ...point, y: 0 })));
            const tailSegments = segmentVisiblePoints(item.samples.slice(-80));

            drawSegments(shadowSegments, 'rgba(0,0,0,0.4)', isPlayer ? 8 : 5, isPlayer ? 0.42 : 0.24);
            drawSegments(segments, color, isPlayer ? 5 : 3, isPlayer ? 0.95 : 0.7);
            drawSegments(tailSegments, '#ffffff', isPlayer ? 1.4 : 0.8, isPlayer ? 0.55 : 0.25);
        });

        segmentOverlayRuns.forEach((run) => {
            drawLine(run.points, 'rgba(0,0,0,0.66)', 12, 0.7);
            drawLine(run.points, run.color, 7, 0.9);
            drawLine(run.points, 'rgba(255,255,255,0.76)', 1.5, 0.72);
        });

        const currentCars = currentFrame?.cars || [];
        currentCars
            .map((car) => ({
                car,
                projected: projectPoint(car.position),
                isPlayer: car.key === (currentFrame?.playerKey || 'slot:0')
            }))
            .sort((a, b) => a.projected.depth - b.projected.depth)
            .forEach(({ car, projected, isPlayer }, index) => {
                const color = getCarColor(car.key, isPlayer);
                const markerSize = isPlayer ? 8 : 6;
                context.save();
                context.translate(projected.screenX, projected.screenY);
                context.fillStyle = color;
                context.strokeStyle = 'rgba(255,255,255,0.9)';
                context.lineWidth = 1.5;
                context.beginPath();
                context.arc(0, 0, markerSize * 0.72, 0, Math.PI * 2);
                context.fill();
                context.stroke();
                context.restore();

                if (isPlayer || index < 5) {
                    context.save();
                    context.font = '11px monospace';
                    context.fillStyle = 'rgba(235,255,245,0.86)';
                    context.fillText(isPlayer ? 'DRIVER' : `OPP ${car.slot}`, projected.screenX + 10, projected.screenY - 10);
                    context.restore();
                }
            });
    }, [bounds, canvasSize, circuitTrackLayout, currentFrame, projectPoint, segmentOverlayRuns, verticalAxis, visibleFrames]);

    useEffect(() => {
        const canvas = canvasRef.current;
        if (!canvas) return;

        const handleWheel = (event: WheelEvent) => {
            event.preventDefault();
            setCameraMode('driver');
            setZoom((previousZoom) => {
                const nextZoom = event.deltaY > 0 ? previousZoom / 1.08 : previousZoom * 1.08;
                return Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, nextZoom));
            });
        };

        canvas.addEventListener('wheel', handleWheel, { passive: false });
        return () => canvas.removeEventListener('wheel', handleWheel);
    }, []);

    const resetPlayback = () => {
        setIsPlaying(false);
        setPlaybackIndex(0);
        playbackRef.current.elapsed = 0;
        playbackRef.current.lastTick = null;
    };

    const handleScrub = (value: number[]) => {
        const nextIndex = Math.max(0, Math.min(recordedFrames.length - 1, value[0] || 0));
        setPlaybackIndex(nextIndex);
        playbackRef.current.elapsed = recordedFrames[nextIndex]
            ? recordedFrames[nextIndex].time - recordedFrames[0].time
            : 0;
        playbackRef.current.lastTick = null;
    };

    const togglePlayback = () => {
        if (recordedFrames.length < 2) return;
        if (playbackIndex >= recordedFrames.length - 1) {
            setPlaybackIndex(0);
            playbackRef.current.elapsed = 0;
        } else {
            playbackRef.current.elapsed = currentPlaybackTime;
        }
        playbackRef.current.lastTick = null;
        setIsPlaying((previous) => !previous);
    };

    const toggleAxisFlip = (axis: AxisName) => {
        setAxisFlip((previous) => ({
            ...previous,
            [axis]: !previous[axis]
        }));
    };

    const focusDriver = () => {
        setCameraMode('driver');
        setZoom(DRIVER_FOCUS_ZOOM);
    };

    const fitTrack = () => {
        setCameraMode('fit');
        setZoom(FIT_ZOOM);
    };

    return (
        <Card className="map-visualization-card recorded-telemetry-card" style={{ width, height }}>
            <div className="recorded-telemetry-layout">
                <Box ref={wrapperRef} className="map-visualization">
                    <canvas
                        ref={canvasRef}
                        className="map-visualization__canvas"
                    />

                    <div className="map-visualization__hud map-visualization__hud--top map-visualization__hud--recorded">
                        <Flex align="center" gap="2" wrap="wrap">
                            <Badge color="blue" variant="soft">Recorded Telemetry</Badge>
                            <Text size="1" className="map-visualization__metric">
                                {frames.length.toLocaleString()} samples
                            </Text>
                            <Text size="1" className="map-visualization__metric">
                                {Math.max(0, (currentFrame?.cars.length || 1) - 1)} opponents
                            </Text>
                            <Button
                                size="1"
                                variant="soft"
                                onClick={handleRunSegmentClassification}
                                disabled={!selectedSessionId || recordedSessionData.status !== 'ready'
                                    || recordedSessionData.table.length === 0 || segmentLoadState.status === 'loading'}
                            >
                                {segmentLoadState.status === 'loading' ? 'Analyzing...' : 'Run AI Analysis'}
                            </Button>
                        </Flex>
                    </div>

                    {segmentLoadState.status !== 'idle' && (
                        <div className="map-visualization__hud map-visualization__hud--segments">
                            <Flex direction="column" gap="2">
                                <Flex align="center" gap="2" wrap="wrap">
                                    <Badge
                                        color={segmentLoadState.status === 'error' ? 'red' : segmentLoadState.status === 'empty' ? 'gray' : 'amber'}
                                        variant="soft"
                                    >
                                        {segmentLoadState.status === 'loading'
                                            ? 'AI analyzing'
                                            : segmentLoadState.status === 'error'
                                                ? 'AI analysis failed'
                                                : segmentLoadState.status === 'empty'
                                                    ? 'No AI segments'
                                                    : 'AI analysis ready'}
                                    </Badge>
                                    {segmentLoadState.status === 'ready' && activeSegmentSummary && (
                                        <Text size="1" className="map-visualization__metric">
                                            Section: {activeSegmentSummary.trackSection}
                                            {activeSegmentSummary.labels.length > 0
                                                ? ` - Labels: ${activeSegmentSummary.labels.join(', ')}`
                                                : ''}
                                        </Text>
                                    )}
                                </Flex>
                                {segmentLoadState.message && (
                                    <Text size="1" className="map-visualization__segment-message">
                                        {segmentLoadState.message}
                                    </Text>
                                )}
                                {segmentLoadState.status === 'ready' && segmentClassification?.segments?.length ? (
                                    <div className="map-visualization__segment-legend">
                                        {segmentClassification.segments.slice(0, 6).map((segment, index) => {
                                            const labelTexts = resolveSegmentLabelTexts(segment, getLabelName);

                                            return (
                                                <span key={segment.id || `${segment.start_index}-${segment.end_index}`} className="map-visualization__segment-legend-item">
                                                    <span
                                                        className="map-visualization__segment-swatch"
                                                        style={{ backgroundColor: getSegmentColor(segment, index) }}
                                                    />
                                                    <span className="map-visualization__segment-copy">
                                                        <span className="map-visualization__segment-parent-label">
                                                            Section: {getSegmentTrackSectionText(segment)}
                                                        </span>
                                                        {labelTexts.length > 0 && (
                                                            <span className="map-visualization__segment-sub-labels">
                                                                Labels: {labelTexts.join(', ')}
                                                            </span>
                                                        )}
                                                    </span>
                                                </span>
                                            );
                                        })}
                                    </div>
                                ) : null}
                            </Flex>
                        </div>
                    )}

                    <div className="map-visualization__hud map-visualization__hud--camera">
                        <Flex align="center" gap="2" justify="end" wrap="wrap">
                            <Flex align="center" gap="1" className="map-visualization__axis-flips">
                                {AXES.map((axis) => (
                                    <Button
                                        key={axis}
                                        size="1"
                                        variant={axisFlip[axis] ? 'solid' : 'soft'}
                                        color={axisFlip[axis] ? 'orange' : undefined}
                                        aria-pressed={axisFlip[axis]}
                                        aria-label={`Flip ${axis.toUpperCase()} axis`}
                                        className="map-visualization__axis-button"
                                        onClick={() => toggleAxisFlip(axis)}
                                    >
                                        {axis.toUpperCase()}
                                    </Button>
                                ))}
                            </Flex>
                            <Button
                                size="1"
                                variant={cameraMode === 'driver' ? 'solid' : 'soft'}
                                onClick={focusDriver}
                            >
                                Driver
                            </Button>
                            <Button size="1" variant={cameraMode === 'fit' ? 'solid' : 'soft'} onClick={fitTrack}>
                                Fit
                            </Button>
                        </Flex>
                    </div>

                    <div className="map-visualization__player">
                            <Flex align="center" gap="2" className="map-visualization__player-row">
                                <Button size="2" variant="soft" aria-label={isPlaying ? 'Pause playback' : 'Play trajectory'} onClick={togglePlayback} disabled={recordedFrames.length < 2}>
                                    {isPlaying ? <PauseIcon /> : <PlayIcon />}
                                </Button>
                                <Button size="2" variant="ghost" aria-label="Restart playback" onClick={resetPlayback} disabled={recordedFrames.length < 2}>
                                    <ReloadIcon />
                                </Button>
                                <Text size="1" className="map-visualization__time">
                                    {formatTime(currentPlaybackTime)} / {formatTime(duration)}
                                </Text>
                                <Select.Root value={String(playbackSpeed)} onValueChange={(value) => setPlaybackSpeed(Number(value))}>
                                    <Select.Trigger className="map-visualization__speed" aria-label="Playback speed" />
                                    <Select.Content>
                                        <Select.Item value="0.5">0.5x</Select.Item>
                                        <Select.Item value="1">1x</Select.Item>
                                        <Select.Item value="2">2x</Select.Item>
                                    </Select.Content>
                                </Select.Root>
                            </Flex>
                            <Slider
                                role="group"
                                aria-label="Playback position"
                                value={[playbackIndex]}
                                min={0}
                                max={Math.max(0, recordedFrames.length - 1)}
                                step={1}
                                disabled={recordedFrames.length < 2}
                                onValueChange={handleScrub}
                            />
                    </div>

                    {loadState.status !== 'ready' && (
                        <div className="map-visualization__state">
                            <Text size="2" weight="bold">
                                {loadState.status === 'loading' ? 'Loading telemetry' : loadState.status === 'error' ? 'Telemetry unavailable' : 'No telemetry'}
                            </Text>
                            <Text size="1">{loadState.message || 'Select a recorded backend session to replay telemetry.'}</Text>
                        </div>
                    )}

                </Box>
                <TelemetryOverview
                    data={currentTelemetry}
                    sampleIndex={currentFrame?.sourceIndex}
                    sampleCount={recordedSessionData.table.length}
                />
            </div>
        </Card>
    );
});

MapVisualization.displayName = 'MapVisualization';

export default MapVisualization;
