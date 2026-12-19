"""PyTorch counterpart of Kestrel's recorded CNN/GRU and full-plan readout.

For paired-history checkpoints, each preceding packet entry supplies both
its camera reference and its own encoded features in capture order.
Cache camera projections separately so recurrent training needn't reread video.
"""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def linear(x, rows):
    """Kestrel stores the bias in each row's last column."""
    return F.linear(x, rows[:, :-1], rows[:, -1])


def current_step(features, lengths):
    if lengths is None:
        return slice(None), -1
    return torch.arange(len(features), device=features.device), lengths - 1


class Kestrel(nn.Module):
    """Recorded 51-step policy with a frozen camera and trainable GRU and heads."""

    def __init__(self, document, *, target=False):
        super().__init__()
        config, model = document["configuration"], document["model"]
        obs, net = config["observation"], config["network"]
        encoding = config["memory"]["encoding"]
        if encoding not in ("consecutive-vision-frames", "consecutive-vision-telemetry-frames"):
            raise ValueError("Unsupported Kestrel history encoding")
        self.paired_history = encoding == "consecutive-vision-telemetry-frames"
        # Exactly the layout produced by driving-observation.ts. Position is
        # sin/cos lap progress. Centerline is relative road geometry.
        fields = ("localVelocity speed game car map position controls gear rpm yawRate "
                  "gForce vision centerline aggression referenceSpeed targetSpeed").split()
        if (obs["features"] != fields or obs["categoryBits"] != 16 or obs["centerlineStepsPerSide"] != 50
                or not net["cameraLayerNorm"] or not net["gruLayerNorm"]
                or config["actions"]["outputs"] != ["pedal-tanh", "steering-tanh", "gear-reverse-logit", "gear-forward-logit"]
                or len(config["actions"]["planTimesSeconds"]) != 51
                or model["inputs"] != 2 + 366 + net["cameraProjectionUnits"]):
            raise ValueError("Unsupported Kestrel observation, normalization or action layout")
        self.inputs = model["inputs"]
        self.channels = len(config["segmentationLabels"]) + 1
        self.hidden = net["hiddenUnits"]
        self.epsilon = net["layerNormEpsilon"]
        self.register_buffer("units", torch.tensor([obs["speedScale"]] + [obs["velocityScale"]] * 3, dtype=torch.float32))
        self.register_buffer("calibration", torch.tensor(model["recordedPlanCalibration"], dtype=torch.float32))
        encoder = model["sac"]["targetEncoder"] if target else model
        self.register_buffer("conv", torch.tensor(encoder["cameraConvolutionWeights"], dtype=torch.float32))
        self.register_buffer("projection", torch.tensor(encoder["cameraProjectionWeights"], dtype=torch.float32))
        self.register_buffer("camera_norm", torch.tensor(encoder["cameraNormWeights"], dtype=torch.float32))
        self.gru = nn.Parameter(torch.tensor(encoder["gruWeights"], dtype=torch.float32))
        self.gru_norm = nn.Parameter(torch.tensor(encoder["gruNormWeights"], dtype=torch.float32))
        self.output = nn.Parameter(torch.tensor(model["outputWeights"], dtype=torch.float32))
        self.motion = nn.Parameter(torch.tensor(model["recordedMotionWeights"], dtype=torch.float32))

    def project(self, vision):
        """Project channel-major [batch, time, channels, 36, 64] camera frames."""
        images = vision.reshape(-1, self.channels, 36, 64)
        kernels = self.conv[:, :-1].reshape(-1, self.channels, 4, 4)
        conv = F.conv2d(images, kernels, self.conv[:, -1], stride=4).clamp(-10, 10).tanh()
        result = linear(conv.flatten(1), self.projection)
        normalized = F.layer_norm(result, (result.size(-1),), *self.camera_norm, self.epsilon)
        return normalized.reshape(*vision.shape[:2], -1)

    def encode(self, features, vision, lengths=None, *, projected=False):
        """Encode [batch, time, 366] telemetry and corresponding camera projections."""
        camera = vision if projected else self.project(vision)
        batch, time, width = camera.shape
        shape = (batch, time, 366) if self.paired_history else (batch, 366)
        if features.shape != shape or width + 368 != self.inputs or not 1 <= time <= 4:
            raise ValueError("Invalid Kestrel observation or camera history")
        if lengths is not None and (lengths.shape != (batch,) or ((lengths < 1) | (lengths > time)).any()):
            raise ValueError("Invalid right-padded history lengths")
        x = features.new_zeros(batch, time, self.inputs)
        x[:, :, 0] = 1  # constant [1, 0] prefix from assembleDrivingInput
        x[:, :, 65:65 + width] = camera
        # Preserve the original placement for analysis of vision-only checkpoints.
        rows, steps = (slice(None), slice(None)) if self.paired_history else current_step(features, lengths)
        x[rows, steps, 2:65] = features[..., :63]
        x[rows, steps, 65 + width:] = features[..., 63:]
        h = self.hidden
        measured = F.linear(x, self.gru[:, :self.inputs], self.gru[:, -1]).reshape(batch, time, 3, h)
        state = features.new_zeros(batch, h)
        norm = self.gru_norm.reshape(2, 3, h)

        def normalize(values, gate):
            return F.layer_norm(values, (h,), norm[0, gate], norm[1, gate], self.epsilon)

        for t, affine in enumerate(measured.unbind(1)):
            recurrent = F.linear(state, self.gru[:, self.inputs:-1]).reshape(batch, 3, h)
            update = normalize(affine[:, 0] + recurrent[:, 0], 0).sigmoid()
            reset = normalize(affine[:, 1] + recurrent[:, 1], 1).sigmoid()
            candidate = normalize(affine[:, 2] + reset * recurrent[:, 2], 2).clamp(-10, 10).tanh()
            result = update * state + (1 - update) * candidate
            state = result if lengths is None else torch.where(lengths[:, None] > t, result, state)
        return state

    def raw(self, hidden):
        """Control logits and calibrated motion residuals for all steps in parallel."""
        controls = linear(hidden, self.output[:-1]).reshape(-1, 51, 8)[:, :, :4]
        return torch.cat((controls, linear(hidden, self.motion).reshape(-1, 51, 4)), -1)

    def decode(self, features, raw, lengths=None):
        """Return [pedal, steering, direction, km/h, three local velocities in m/s]."""
        if features.ndim == 3:
            features = features[current_step(features, lengths)]
        origin = features[:, None, [3, 0, 1, 2]]
        motion = (origin + raw[:, :, 4:] * self.calibration[2:]) * self.units
        direction = raw[:, :, 2:4].argmax(-1, keepdim=True) * 2 - 1
        return torch.cat((raw[:, :, :2].tanh(), direction, motion[:, :, :1].clamp_min(0), motion[:, :, 1:]), -1)

    def forward(self, features, vision, lengths=None, *, projected=False):
        hidden = self.encode(features, vision, lengths, projected=projected)
        return self.decode(features, self.raw(hidden), lengths)

    def export(self, document):
        """Synchronize the target encoder. Caller manages training counters and critic state."""
        model = document["model"]
        encoder = dict(cameraConvolutionWeights=self.conv.tolist(), cameraProjectionWeights=self.projection.tolist(),
                       cameraNormWeights=self.camera_norm.tolist(), gruWeights=self.gru.tolist(),
                       gruNormWeights=self.gru_norm.tolist())
        return dict(document, model=dict(model, **encoder, outputWeights=self.output.tolist(),
                    recordedMotionWeights=self.motion.tolist(), recordedPlanCalibration=self.calibration.tolist(),
                    sac=dict(model["sac"], targetEncoder=encoder)))


def encode_packet(cases, indices, frames, online, target):
    lookup = {frame: i for i, frame in enumerate(indices)}

    def history(rows):
        return torch.tensor([[lookup[f["reference"]] for f in row["preceding"]] + [lookup[row["visionIndex"]]]
                             for row in rows], dtype=torch.long)

    def telemetry(rows):
        if not online.paired_history:
            return torch.tensor([row["features"] for row in rows], dtype=torch.float32)
        if any("features" not in frame for row in rows for frame in row["preceding"]):
            raise ValueError("Rebuild the packet with telemetry features for each preceding frame")
        return torch.tensor([[f["features"] for f in row["preceding"]] + [row["features"]]
                             for row in rows], dtype=torch.float32)

    fields = ("clipIndex label source telemetry outcome partition time row map measured reward discount "
              "stepReward stepDiscount targetRow").split()
    data = {key: np.asarray([row[key] for row in cases]) for key in fields}
    data["values"] = np.asarray([row["values"] for row in cases], dtype=np.float32)
    x = telemetry(cases)
    cameras = online.project(frames)[:, 0]
    cam = cameras[history(cases)]
    h = online.encode(x, cam, projected=True)
    data.update(x=x.numpy(), cam=cam.numpy(), h=h.numpy(), xnext=np.zeros_like(x.numpy()),
                hnext=np.zeros_like(h.numpy()), tnext=np.zeros_like(h.numpy()))
    successors = [row["target"] for row in cases if "target" in row]
    if successors:
        valid = ["target" in row for row in cases]
        nxt = telemetry(successors)
        ids = history(successors)
        data["xnext"][valid] = nxt.numpy()
        data["hnext"][valid] = online.encode(nxt, cameras[ids], projected=True).numpy()
        data["tnext"][valid] = target.encode(nxt, target.project(frames)[:, 0][ids], projected=True).numpy()
    return data


@torch.inference_mode()
def prepare(checkpoint, output, stream):
    manifest = json.loads(stream.readline())
    raw = checkpoint.read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest["sha256"]:
        raise ValueError("Checkpoint hash differs from preparation manifest")
    document = json.loads(raw)
    online, target = Kestrel(document), Kestrel(document, target=True)
    batches = []
    # Each clip has a length-prefixed JSON header and a packed camera tensor per unique frame.
    while size := stream.read(4):
        header = json.loads(stream.read(struct.unpack("<I", size)[0]))
        ids = header["indices"]
        shape = (len(ids), 1, online.channels, 36, 64)
        frames = torch.empty(shape, dtype=torch.float32)
        if stream.readinto(frames.numpy()) != frames.numel() * frames.element_size():
            raise EOFError("Truncated prepared camera packet")
        batches.append(encode_packet(header["cases"], ids, frames, online, target))
    if not batches:
        raise ValueError("No usable Kestrel samples")
    arrays = {key: np.concatenate([b[key] for b in batches]) for key in batches[0]}
    for key, values in arrays.items():
        if values.dtype.kind == "f" and not np.isfinite(values).all():
            raise ValueError(f"Nonfinite values in {key}")
    np.savez(output, **arrays, sha=manifest["sha256"], manifest=json.dumps(manifest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    prepare(args.checkpoint, args.output, sys.stdin.buffer)
