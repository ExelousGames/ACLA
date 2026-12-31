import React from 'react';
import type { AmodalMask } from './amodal-masks';
import { countLabelsWithDepth, PipelineStep } from './pipeline-visuals';
import type { TrackVisionFrame } from './track-vision-types';
import { createDepthMap, formatDepth } from './depth-map';

import { VISION_DEPTH_COLORS, VISION_LABEL_COLORS as COLORS } from 'common/vision/vision-colors';

export default function PipelineDetails({ step, frame, masks, classNames, filterConfidence, depthMap, segmentEnabled, depthEnabled }: {
    step: PipelineStep; frame: TrackVisionFrame | null; masks: AmodalMask[]; classNames: string[];
    depthMap: ReturnType<typeof createDepthMap>;
    filterConfidence: number;
    segmentEnabled: boolean;
    depthEnabled: boolean;
}) {
    const segment = frame?.detections.segment;
    const depth = frame?.detections.depth;
    const scale = depth?.task === 'depth' ? depth.scale : undefined;
    const reading = (value: number | null) => formatDepth(value, scale);
    const instances = segment?.task === 'segment' ? segment.instances : [];
    if (!segmentEnabled && ['segmentation', 'filtering', 'scene', 'birds-eye'].includes(step)) return <p className="track-vision__hint">
        Segmentation model is disabled. Enable it in Settings to view masks and reconstructed track boundaries.
    </p>;
    if (!depthEnabled && step === 'depth-map') return <p className="track-vision__hint">
        Depth model is disabled. Enable it in Settings to view depth.
    </p>;
    if (step === 'segmentation') return <div className="track-vision__legend" aria-label="Segmentation label legend">
        {classNames.map((label, classId) => <span key={classId}>
            <i style={{ background: COLORS[classId % COLORS.length] }} />{label}
            <b>{instances.filter((item) => item.classId === classId).length}</b>
        </span>)}
        {!classNames.length && <p className="track-vision__hint">Waiting for segmentation.</p>}
    </div>;
    if (step === 'filtering') return <div className="track-vision__filter-details">
        <dl className="track-vision__metrics">
            <div><dt>Detected masks</dt><dd>{frame ? instances.length : '—'}</dd></div>
            <div><dt>Retained masks</dt><dd>{frame ? masks.length : '—'}</dd></div>
            <div><dt>Labels with depth</dt><dd>{frame ? countLabelsWithDepth(masks) : '—'}</dd></div>
        </dl>
        <ul className="track-vision__filter-list" aria-label="Applied filters">
            <li><strong>Confidence ≥ {Math.round(filterConfidence * 100)}%</strong></li>
            <li><strong>Car interior retained</strong></li>
            <li><strong>{depthEnabled ? 'Overlaps resolved by depth' : 'Overlaps resolved by mask size'}</strong></li>
            {depthEnabled && <li><strong>Valid depth only</strong></li>}
        </ul>
        {!segment && <p className="track-vision__hint">Waiting for segmentation.</p>}
    </div>;
    if (step === 'depth-map') return <div className="track-vision__depth-details">
        <div className="track-vision__depth-scale" aria-label="Depth map color scale">
            <span>Near {reading(depthMap?.near ?? null)}</span><i style={{ background: `linear-gradient(90deg, ${VISION_DEPTH_COLORS.join(', ')})` }} /><span>Far {reading(depthMap?.far ?? null)}</span>
        </div>
        {!depthMap && <p className="track-vision__hint">Waiting for depth.</p>}
        {depthMap && depthMap.near === null && (!depthMap.depth.gpu || depthMap.depth.gpu.rangeValues)
            && <p className="track-vision__hint">No valid depth in this frame.</p>}
    </div>;
    return null;
}
