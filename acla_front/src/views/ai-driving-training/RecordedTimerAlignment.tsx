import React, { useId, useLayoutEffect, useRef, useState } from 'react';
import { RECORDED_TIMER_PARTS, type RecordedOcrTelemetryField, type RecordedTimerPart } from './recorded-ocr-timing';
import type { RecordedTimerRegion } from './RecordedTrainingRanges';
import './RecordedTimerAlignment.css';

export type RecordedTimerAlignmentDraft = {
    field: RecordedOcrTelemetryField;
    regions: Partial<Record<RecordedTimerPart, RecordedTimerRegion>>;
} | null;
export interface RecordedTimerAlignmentStatus {
    kind: 'pending' | 'success' | 'error';
    message: string;
}

interface Props {
    videoRef: React.RefObject<HTMLVideoElement | null>;
    children: React.ReactNode;
    disabled: boolean;
    ready: boolean;
    value: RecordedTimerAlignmentDraft;
    fields: readonly { field: RecordedOcrTelemetryField; label: string }[];
    onChange: (value: RecordedTimerAlignmentDraft) => void;
    onPreview?: () => void;
    status?: RecordedTimerAlignmentStatus | null;
}

interface Point { x: number; y: number }

function frameBounds(video: HTMLVideoElement, container: HTMLElement): RecordedTimerRegion | undefined {
    const { width, height, left, top } = video.getBoundingClientRect();
    const { videoWidth, videoHeight } = video;
    if (!width || !height || !videoWidth || !videoHeight) return;
    const scale = Math.min(width / videoWidth, height / videoHeight);
    const frameWidth = videoWidth * scale;
    const frameHeight = videoHeight * scale;
    const containerBounds = container.getBoundingClientRect();
    return { x: left - containerBounds.left + (width - frameWidth) / 2,
        y: top - containerBounds.top + (height - frameHeight) / 2, width: frameWidth, height: frameHeight };
}

const clamp = (value: number) => Math.max(0, Math.min(1, value));
const rectangle = (start: Point, end: Point): RecordedTimerRegion => ({
    x: Math.min(start.x, end.x), y: Math.min(start.y, end.y), width: Math.abs(end.x - start.x), height: Math.abs(end.y - start.y),
});
const rectStyle = ({ x, y, width, height }: RecordedTimerRegion, unit: 'px' | '%'): React.CSSProperties => {
    const distance = (value: number) => `${unit === '%' ? 100 * value : value}${unit}`;
    return { left: distance(x), top: distance(y), width: distance(width), height: distance(height) };
};

const coordinates = ['Left (%)', 'Top (%)', 'Right (%)', 'Bottom (%)'];
const timerPartLabels: Record<RecordedTimerPart, string> = { minutes: 'Minutes', seconds: 'Seconds', milliseconds: 'Milliseconds' };

function regionEdges(region?: RecordedTimerRegion) {
    const positions = region ? [region.x, region.y, region.x + region.width, region.y + region.height] : [0, 0, 1, 1];
    return positions.map((position) => String(Number((position * 100).toFixed(3))));
}

function TimerRegionFields({ part, region, change }: {
    part: RecordedTimerPart; region?: RecordedTimerRegion; change: (region: RecordedTimerRegion) => void;
}) {
    const [edges, setEdges] = useState(() => regionEdges(region));
    useLayoutEffect(() => { setEdges(regionEdges(region)); }, [region]);
    const ratios = edges.map((edge) => edge.trim() ? Number(edge) / 100 : NaN);
    const [left, top, right, bottom] = ratios;
    const valid = ratios.every((value) => value >= 0 && value <= 1) && right > left && bottom > top;
    return <details className="recorded-timer-coordinates">
        <summary>Enter {part} area coordinates</summary>
        <div>
            {coordinates.map((label, index) => <label key={label}>{label}
                <input type="number" min="0" max="100" step="any" value={edges[index]} onChange={(event) => {
                    const next = [...edges];
                    next[index] = event.currentTarget.value;
                    setEdges(next);
                }} />
            </label>)}
        </div>
        <button type="button" disabled={!valid} onClick={() => change({ x: left, y: top, width: right - left, height: bottom - top })}>
            Apply {part} area
        </button>
    </details>;
}

export default function RecordedTimerAlignment({ videoRef, children, disabled, ready, value, fields, onChange, onPreview, status }: Props) {
    const container = useRef<HTMLDivElement>(null);
    const overlay = useRef<HTMLDivElement>(null);
    const chooseButton = useRef<HTMLButtonElement>(null);
    const gesture = useRef<{ id: number; point: Point } | null>(null);
    const instruction = useId();
    const [bounds, setBounds] = useState<RecordedTimerRegion>();
    const [choosing, setChoosing] = useState<RecordedTimerPart>();
    const [draftRegion, setDraftRegion] = useState<RecordedTimerRegion>();
    const canDraw = Boolean(value && !disabled && ready && bounds);
    const drawing = canDraw ? choosing : undefined;
    const allRegionsSet = RECORDED_TIMER_PARTS.every((part) => Boolean(value?.regions[part]));
    const availableField = fields.some(({ field }) => field === value?.field);
    const videoKey = React.isValidElement(children) ? children.key : undefined;

    useLayoutEffect(() => {
        const player = videoRef.current;
        const parent = container.current;
        if (!player || !parent) return;
        const resize = () => setBounds(frameBounds(player, parent));
        const observer = typeof ResizeObserver === 'undefined' ? undefined : new ResizeObserver(resize);
        observer?.observe(player);
        player.addEventListener('loadedmetadata', resize);
        player.addEventListener('resize', resize);
        window.addEventListener('resize', resize);
        resize();
        return () => {
            observer?.disconnect();
            player.removeEventListener('loadedmetadata', resize);
            player.removeEventListener('resize', resize);
            window.removeEventListener('resize', resize);
        };
    }, [videoKey, videoRef]);

    useLayoutEffect(() => {
        if (drawing) overlay.current?.focus({ preventScroll: true });
        if (!canDraw && choosing) {
            gesture.current = null;
            setChoosing(undefined);
            setDraftRegion(undefined);
        }
    }, [canDraw, choosing, drawing]);

    const endDrawing = () => {
        gesture.current = null;
        setChoosing(undefined);
        setDraftRegion(undefined);
        chooseButton.current?.focus({ preventScroll: true });
    };
    const applyRegion = (part: RecordedTimerPart, region: RecordedTimerRegion) => {
        if (value) onChange({ ...value, regions: { ...value.regions, [part]: region } });
    };

    const point = (event: React.PointerEvent<HTMLDivElement>): Point => {
        const { left, top, width, height } = event.currentTarget.getBoundingClientRect();
        return { x: clamp((event.clientX - left) / width), y: clamp((event.clientY - top) / height) };
    };

    const clearGesture = (event: React.PointerEvent<HTMLDivElement>) => {
        if (gesture.current?.id !== event.pointerId) return;
        gesture.current = null;
        setDraftRegion(undefined);
    };

    return <>
        <div className="recorded-timer-video" ref={container}>
            {children}
            {bounds && value && <div className="recorded-timer-overlay" ref={overlay} style={rectStyle(bounds, 'px')}
                data-drawing={drawing || undefined} role={drawing ? 'group' : undefined} tabIndex={drawing ? -1 : undefined}
                aria-hidden={!drawing || undefined} aria-label={drawing ? `${timerPartLabels[drawing]} area selection` : undefined}
                aria-describedby={drawing ? instruction : undefined}
                onKeyDown={(event) => { if (event.key === 'Escape') { event.preventDefault(); endDrawing(); } }}
                onPointerDown={(event) => {
                    if (!drawing || gesture.current || event.button !== 0) return;
                    event.preventDefault();
                    const start = point(event);
                    gesture.current = { id: event.pointerId, point: start };
                    setDraftRegion(rectangle(start, start));
                    event.currentTarget.setPointerCapture?.(event.pointerId);
                }}
                onPointerMove={(event) => {
                    if (drawing && gesture.current?.id === event.pointerId) {
                        setDraftRegion(rectangle(gesture.current.point, point(event)));
                    }
                }}
                onPointerUp={(event) => {
                    if (!drawing || gesture.current?.id !== event.pointerId) return;
                    const region = rectangle(gesture.current.point, point(event));
                    clearGesture(event);
                    if (region.width * bounds.width < 4 || region.height * bounds.height < 4) return;
                    applyRegion(drawing, region);
                    endDrawing();
                }}
                onPointerCancel={clearGesture} onLostPointerCapture={clearGesture}>
                {RECORDED_TIMER_PARTS.map((part) => {
                    const region = drawing === part && draftRegion ? draftRegion : value.regions[part];
                    return region && <span key={part} className="recorded-timer-region" data-timer-part={part}
                        data-label-above={region.y + region.height > 0.9 || undefined} style={rectStyle(region, '%')}>
                        <span>{timerPartLabels[part]}</span>
                    </span>;
                })}
            </div>}
        </div>
        <fieldset className="recorded-timer-alignment" disabled={disabled || !ready}>
            <legend>Video timer alignment</legend>
            <label className="recorded-timer-enable">
                <input type="checkbox" checked={Boolean(value)} disabled={!value && !fields.length}
                    onChange={(event) => onChange(event.currentTarget.checked && fields.length ? { field: fields[0].field, regions: {} } : null)} />
                Read the timer to match video frames to telemetry
            </label>
            {!fields.length && <p className="driving-note">{ready ? 'This recording has no supported telemetry clock.' : 'Load the video and telemetry to configure timer alignment.'}</p>}
            {value && <>
                <label className="recorded-timer-field">Telemetry variable
                    <select value={value.field} disabled={!fields.length} onChange={(event) => {
                        const variable = fields.find(({ field }) => field === event.currentTarget.value);
                        if (variable) onChange({ ...value, field: variable.field });
                    }}>
                        {!availableField && <option value={value.field} disabled>{value.field} (unavailable)</option>}
                        {fields.map(({ field, label }) => <option key={field} value={field}>{label}</option>)}
                    </select>
                </label>
                <p className="driving-note" id={instruction}>{drawing
                    ? `Drag around the ${drawing} digits in the video. Escape cancels selection.`
                    : 'Draw a separate box around each field’s digits. Keep separators outside the boxes.'}</p>
                <div className="recorded-timer-parts">
                    {RECORDED_TIMER_PARTS.map((part) => {
                        const region = value.regions[part];
                        return <div key={part} className="recorded-timer-part" data-timer-part={part} role="group" aria-label={timerPartLabels[part]}>
                            <div className="recorded-timer-part-header">
                                <strong>{timerPartLabels[part]}</strong>
                                <button type="button" disabled={!canDraw} aria-pressed={drawing === part} onClick={(event) => {
                                    if (drawing === part) { endDrawing(); return; }
                                    const player = videoRef.current;
                                    if (player && !player.paused) player.pause();
                                    chooseButton.current = event.currentTarget;
                                    gesture.current = null;
                                    setDraftRegion(undefined);
                                    setChoosing(part);
                                }}>{drawing === part ? `Cancel ${part} selection` : `${region ? 'Redraw' : 'Select'} ${part} area`}</button>
                            </div>
                            <TimerRegionFields part={part} region={region} change={(next) => {
                                applyRegion(part, next);
                                if (drawing) endDrawing();
                            }} />
                        </div>;
                    })}
                </div>
                <div className="driving-buttons">
                    {onPreview && <button type="button" disabled={Boolean(drawing) || !allRegionsSet || !availableField || status?.kind === 'pending'}
                        onClick={onPreview}>Test current frame</button>}
                </div>
                {status && <p role={status.kind === 'error' ? 'alert' : 'status'}
                    className={status.kind === 'error' ? 'driving-error' : 'recorded-timer-status'}>{status.message}</p>}
            </>}
        </fieldset>
    </>;
}
