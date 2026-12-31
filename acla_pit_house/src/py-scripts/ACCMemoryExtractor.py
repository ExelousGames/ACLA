import pyaccsharedmemory
from pyaccsharedmemory import accSharedMemory
from acc_broadcasting import ACCBroadcasting
from capture_clock import capture_time_us
import sched, time
import json
import os
import sys
import enum

recordedData = []


def serialize_shared_memory(value):
    """Encode SDK objects for transport without flattening or cleaning fields."""
    if isinstance(value, enum.Enum):
        return value.value
    if hasattr(value, '__dict__'):
        return {key: item for key, item in vars(value).items() if not key.startswith('_')}
    raise TypeError(f'Object of type {type(value).__name__} is not JSON serializable')


class ACCRecording:
    def __init__(self, target_fps: int = 60, *, paired_video: bool = False):
        self.asm = accSharedMemory()
        self.broadcasting = ACCBroadcasting()
        self.paired_video = paired_video
        self.target_fps = target_fps if target_fps > 0 else 60
        self._frame_delay = 1.0 / float(self.target_fps)
        return

    def read_sample(self):
        if not self.paired_video:
            sample = self.asm.read_shared_memory()
            return sample, capture_time_us() if sample is not None else None

        # Some installed versions suppress new physics packets when suspension travel is unchanged.
        physics_memory = self.asm.physicSM
        physics = pyaccsharedmemory.read_physic_map(physics_memory)
        captured_at_us = capture_time_us()
        physics_memory.seek(0)
        if physics.packed_id != physics_memory.unpack_value('i'):
            return None, None

        graphics = pyaccsharedmemory.read_graphics_map(self.asm.graphicSM)
        statics = pyaccsharedmemory.read_static_map(self.asm.staticSM)
        if graphics.status == pyaccsharedmemory.ACC_STATUS.ACC_OFF:
            captured_at_us = None
        return pyaccsharedmemory.ACC_map(physics, graphics, statics), captured_at_us

    def startRecording(self,full_path):
        my_scheduler = sched.scheduler(time.time, time.sleep)
        # 60 FPS = 1/60 seconds delay between calls
        my_scheduler.enter(self._frame_delay, 1, self.recordOnce, (my_scheduler,full_path))
        try:
            my_scheduler.run()
        finally:
            self.broadcasting.close()

    def recordOnce(self,scheduler,full_path): 
        # schedule the next call first
        scheduler.enter(self._frame_delay, 1, self.recordOnce, (scheduler,full_path))

        # Broadcasting belongs to the reader, even while shared memory has no fresh sample.
        positions = self.broadcasting.poll()
        sm, captured_at_us = self.read_sample()
        if sm is not None:
            packet = {
                'type': 'sample',
                'sharedMemory': sm,
                'broadcasting': {
                    'positions': positions,
                    'sessionTime': self.broadcasting.get_session_time(),
                },
            }
            if captured_at_us is not None:
                packet['capturedAtUs'] = captured_at_us
            # The Electron ACC adapter owns all application field conversions.
            print(json.dumps(packet, default=serialize_shared_memory, separators=(',', ':')), flush=True)
        else:
            print(json.dumps({"available": False}).rstrip(), flush=True)
            

if __name__ == "__main__":
    streaming = "--stream" in sys.argv[1:]
    recorder = ACCRecording(paired_video=streaming and "--paired-video" in sys.argv[1:])
    # The Electron recording reader uses this script as a stream-only telemetry
    # source. Legacy positional output arguments remain accepted for unrelated
    # callers, but this process never owns persistence.
    if streaming:
        recorder.startRecording(None)
    elif len(sys.argv) >= 3:
        folder = sys.argv[1]
        filename = sys.argv[2]
        full_path = os.path.join(folder, filename)
        os.makedirs(folder, exist_ok=True)
        recorder.startRecording(full_path)
    else:
        raise SystemExit("Use --stream or provide an output folder and filename")
