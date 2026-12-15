"""Convert the four OpenVLA no-op-filtered LIBERO training sets."""

import io
from contextlib import ExitStack

import av
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from .phase import motion_phase

SUITES = {
    "10": ("liber_o10", 32),
    "goal": ("libero_goal", 16),
    "object": ("libero_object", 32),
    "spatial": ("libero_spatial", 16),
}
CAMERAS = ("image", "wrist_image")
# Stable order for breaking ties in the Goal task quotas.
GOAL_TASKS = (
    "put the bowl on the plate",
    "put the wine bottle on the rack",
    "open the top drawer and put the bowl inside",
    "put the cream cheese in the bowl",
    "put the wine bottle on top of the cabinet",
    "push the plate to the front of the stove",
    "turn on the stove",
    "put the bowl on the stove",
    "put the bowl on top of the cabinet",
    "open the middle drawer of the cabinet",
)


def controls(state, command):
    """Each RLDS action acts on the observation in the same row."""
    rotation = Rotation.from_rotvec(state[:, 3:6])
    target = Rotation.from_rotvec(0.5 * command[:, 3:6]) * rotation
    xyz = state[:, :3]
    current = np.column_stack((xyz, rotation.as_quat(), (state[:, 6] / 0.04).clip(0, 1)))
    goal = np.column_stack((xyz + 0.05 * command[:, :3], target.as_quat(), (1 - command[:, 6]) / 2))
    return np.column_stack((current, goal)).astype(np.float32)


def _frame(jpeg):
    with Image.open(io.BytesIO(jpeg)) as image:
        rgb = image.convert("RGB").transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        return rgb.resize((128, 128), Image.Resampling.BOX)


def _convert_shard(path, out, shard):
    from tfrecord.example_pb2 import Example
    from tfrecord.reader import tfrecord_iterator

    offset = 0
    with ExitStack() as stack:
        cameras = {}
        paths = []
        for name in CAMERAS:
            filename = f"media/{shard:03d}_{name}.mp4"
            container = stack.enter_context(av.open(str(out / filename), "w"))
            stream = container.add_stream("libx264", rate=20, options={"crf": "20", "g": "16"})
            stream.width = stream.height = 128
            stream.pix_fmt = "yuv420p"
            cameras[name] = container, stream
            paths.append(filename)
        for index, raw in enumerate(tfrecord_iterator(str(path), index_path=None)):
            fields = Example.FromString(bytes(raw)).features.feature
            language = fields["steps/language_instruction"].bytes_list.value[0].decode()
            state = np.asarray(fields["steps/observation/state"].float_list.value, np.float32)
            command = np.asarray(fields["steps/action"].float_list.value, np.float32)
            table = controls(state.reshape(-1, 8), command.reshape(-1, 7))
            filename = f"controls/{shard:03d}_{index:03d}.npy"
            np.save(out / filename, table)
            for name, (container, stream) in cameras.items():
                for jpeg in fields[f"steps/observation/{name}"].bytes_list.value:
                    container.mux(stream.encode(av.VideoFrame.from_image(_frame(jpeg))))
            record = {
                "task": language,
                "instructions": [language],
                "media": paths,
                "start": offset,
                "controls": filename,
            }
            phase = motion_phase(table[:, :7], table[:, 7])
            yield record, np.arange(len(table)), phase.round(4)
            offset += len(table)
        for container, stream in cameras.values():
            container.mux(stream.encode())


def demonstrations(raw, out):
    (out / "media").mkdir()
    (out / "controls").mkdir()
    shard = 0
    for suite, (name, count) in SUITES.items():
        root = raw / f"libero_{suite}_no_noops" / "1.0.0"
        for i in range(count):
            path = root / f"{name}-train.tfrecord-{i:05d}-of-{count:05d}"
            yield from _convert_shard(path, out, shard)
            shard += 1


def _decode(path, indices):
    with av.open(str(path)) as source:
        stream = source.streams.video[0]
        stream.thread_count = 1
        source.seek(int(indices[0] / (20 * stream.time_base)), stream=stream)
        frames = []
        for frame in source.decode(stream):
            if round(frame.time * 20) == indices[len(frames)]:
                frames.append(frame.to_ndarray(format="rgb24"))
                if len(frames) == len(indices):
                    break
        return np.stack(frames)


def read_clip(directory, record, rows):
    table = np.load(directory / record["controls"])
    indices = record["start"] + rows[::4]
    views = [_decode(directory / name, indices) for name in record["media"]]
    return {
        "images": np.stack(views, axis=1),
        "state": table[rows[0], :8],
        "goals": table[rows[:-1], 8:],
    }
