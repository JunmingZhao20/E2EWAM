"""Keep a single GPU policy in its own Python environment during evaluation."""

from __future__ import annotations

import json
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np


class PolicyWorker:
    """Send JSON requests and raw RGB bytes through a local pair of pipes."""

    def __init__(self, args, benchmark):
        command = [
            args.policy_python,
            str(Path(__file__).resolve()),
            benchmark,
            str(args.policy.resolve()),
            str(args.text.resolve()),
        ]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.info = self._reply()

    def _reply(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"Policy worker exited with status {self.process.wait()}")
        return json.loads(line)

    def _request(self, op, images=None, **fields):
        stream = self.process.stdin
        if images is not None:
            fields["shape"] = images.shape
        stream.write((json.dumps(dict(op=op, **fields), allow_nan=False) + "\n").encode())
        if images is not None:
            stream.write(images.tobytes())
        stream.flush()
        return self._reply()

    def reset(self):
        self._request("reset")
        self.chunk = 0

    def predict(self, images, state, instruction):
        result = self._request(
            "predict", images, state=state, instruction=instruction, seed=self.info["seed"] + self.chunk
        )
        self.chunk += 1
        return np.asarray(result, dtype=np.float32)

    def osc(self, goal, state):
        return np.asarray(self._request("osc", state=state, goal=goal.tolist()), dtype=np.float32)

    def close(self):
        self.process.stdin.close()
        self.process.stdout.close()
        self.process.wait()


def serve(benchmark, path, text_dir, output):
    import torch

    from e2ewam import LIBEROPolicy, RoboTwinPolicy, libero_command, libero_state

    cls = {"libero": LIBEROPolicy, "robotwin": RoboTwinPolicy}[benchmark]
    policy = cls.from_pretrained(path, text_dir=text_dir, device="cuda")
    inference = policy.config
    print(
        json.dumps(
            dict(
                inference,
                python=sys.version.split()[0],
                torch=torch.__version__,
                device=torch.cuda.get_device_name(),
                autocast="bfloat16",
            )
        ),
        file=output,
        flush=True,
    )
    stream = sys.stdin.buffer
    for line in stream:
        request = json.loads(line)
        op = request["op"]
        if op == "reset":
            policy.reset()
            result = None
        else:
            raw = request["state"]
            if benchmark == "libero":
                state = libero_state({key: np.asarray(values) for key, values in raw.items()})
            else:
                state = np.asarray(raw, dtype=np.float32)
            if op == "osc":
                result = libero_command(np.asarray(request["goal"], dtype=np.float32), state)
            else:
                shape = request["shape"]
                data = stream.read(int(np.prod(shape)))
                images = np.frombuffer(data, dtype=np.uint8).reshape(shape).copy()
                result = policy.predict_action(
                    images, state, request["instruction"], seed=request["seed"]
                )
        print(
            json.dumps(None if result is None else result.tolist(), allow_nan=False),
            file=output,
            flush=True,
        )


if __name__ == "__main__":
    output = sys.stdout
    with redirect_stdout(sys.stderr):
        serve(*sys.argv[1:], output)
