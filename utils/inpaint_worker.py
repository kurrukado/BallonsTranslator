import json
import math
import os
import subprocess
import time
from multiprocessing.shared_memory import SharedMemory
from queue import Empty, Queue
from threading import Lock, Thread

import numpy as np


_MAX_REQUEST = 256 * 1024
_MAX_RESPONSE = 4096


def _buffer_sizes(shape):
    if (len(shape) != 3 or any(type(dim) is not int or dim <= 0 for dim in shape)
            or shape[2] not in (3, 4)):
        raise ValueError('Worker requires a nonempty RGB or RGBA image.')
    mask_size = shape[0] * shape[1]
    image_size = mask_size * shape[2]
    total = image_size + mask_size
    # ponytail: cap a job at 1 GiB of shared pages; very large canvases need tiled IPC.
    if total > 1024 ** 3:
        raise ValueError('Inpainting page is too large for worker shared memory.')
    return image_size, total


def _arrays(memory, shape):
    image_size, _ = _buffer_sizes(shape)
    image = np.ndarray(shape, dtype=np.uint8, buffer=memory.buf)
    mask = np.ndarray(shape[:2], dtype=np.uint8, buffer=memory.buf, offset=image_size)
    return image, mask


class _Broker:
    def __init__(self, executable):
        self.process = subprocess.Popen(
            [executable, '--inpaint-worker', str(os.getpid())],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )
        self.requests = Queue()
        self.thread = Thread(target=self._communicate, name='inpaint-worker-io', daemon=True)
        try:
            self.thread.start()
        except RuntimeError:
            self._kill()
            self.process.stdin.close()
            self.process.stdout.close()
            raise

    def _communicate(self):
        with self.process.stdin as stdin, self.process.stdout as stdout:
            while (job := self.requests.get()) is not None:
                request, response = job
                try:
                    stdin.write(request)
                    stdin.flush()
                    line = stdout.readline(_MAX_RESPONSE + 1)
                    if not line:
                        raise EOFError('Inpainting worker exited before returning a result.')
                    if len(line) > _MAX_RESPONSE or not line.endswith(b'\n'):
                        raise ValueError('Invalid inpainting worker response length.')
                    reply = json.loads(line)
                    if not isinstance(reply, dict) or type(reply.get('ok')) is not bool:
                        raise ValueError('Invalid inpainting worker response.')
                    if not reply['ok'] and not isinstance(reply.get('error'), str):
                        raise ValueError('Inpainting worker did not provide an error message.')
                    response.put(reply)
                except (OSError, EOFError, ValueError, RecursionError) as error:
                    response.put(error)
                    return

    def _kill(self):
        try:
            self.process.kill()
        except ProcessLookupError:
            pass
        self.process.wait()

    def close(self):
        self.requests.put(None)
        self._kill()
        # The Rust broker's job object also closes the child's copies of the pipes.
        self.thread.join(timeout=1)


class InpaintWorker:
    """Lazily start and reuse one supervised inpainting process."""

    def __init__(self, executable, timeout=180.0):
        self.executable = os.path.abspath(executable)
        self.timeout = float(timeout)
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError('Inpainting worker timeout must be positive and finite.')
        self._broker = None
        self._generation = 0
        self._worker_lock = Lock()
        self._job_lock = Lock()

    def _discard(self, broker=None):
        with self._worker_lock:
            if broker is None:
                self._generation += 1
                broker = self._broker
            if broker is not None and self._broker is broker:
                self._broker = None
                broker.close()

    def close(self):
        self._discard()

    def _check_cancelled(self, stop_event, generation):
        if self._generation != generation:
            raise InterruptedError('Inpainting worker was closed.')
        if stop_event is not None and stop_event.is_set():
            raise InterruptedError('Inpainting was cancelled.')

    def inpaint(self, module_name, params, img, mask, blocks=None, *, stop_event=None,
                check_need_inpaint=True):
        generation = self._generation
        self._check_cancelled(stop_event, generation)
        if img is None or mask is None or img.size == 0 or mask.size == 0:
            return img
        if img.dtype != np.uint8 or mask.dtype != np.uint8 or mask.shape != img.shape[:2]:
            raise ValueError('Inpainting worker requires a uint8 image and a matching uint8 mask.')
        _, size = _buffer_sizes(img.shape)
        # Parameter schema types are Python objects. Values, including alias-specific options,
        # travel as JSON and the worker has its own local parameter schemas.
        params = {
            key: {field: value for field, value in setting.items() if field != 'data_type'}
            if isinstance(setting, dict) else setting
            for key, setting in (params or {}).items()
        }
        geometry = None
        if blocks is not None:
            geometry = []
            for block in blocks:
                balloon = getattr(block, 'is_balloon', True)
                geometry.append({'xyxy': [int(value) for value in block.xyxy],
                                 'is_balloon': None if balloon is None else bool(balloon),
                                 'label': getattr(block, 'label', None)})
        # ponytail: one request per process keeps responses in order; parallel jobs need separate workers.
        while not self._job_lock.acquire(timeout=0.05):
            self._check_cancelled(stop_event, generation)
        try:
            self._check_cancelled(stop_event, generation)
            memory = SharedMemory(create=True, size=size)
            try:
                request = json.dumps({
                    'module': module_name, 'params': params, 'blocks': geometry,
                    'memory': memory.name, 'shape': img.shape,
                    'mask_writeable': bool(mask.flags.writeable),
                    'check_need_inpaint': bool(check_need_inpaint),
                }, allow_nan=False, separators=(',', ':')).encode() + b'\n'
                if len(request) > _MAX_REQUEST:
                    raise ValueError('Inpainting worker request metadata is too large.')
                shared_image, shared_mask = _arrays(memory, img.shape)
                shared_image[:] = img
                shared_mask[:] = mask
                broker = self._run(request, stop_event, generation)
                try:
                    result = shared_image.copy()
                    with self._worker_lock:
                        self._check_cancelled(stop_event, generation)
                        if mask.flags.writeable:
                            mask[:] = shared_mask
                    return result
                except InterruptedError:
                    self._discard(broker)
                    raise
            finally:
                shared_image = shared_mask = None
                try:
                    memory.close()
                finally:
                    memory.unlink()
        finally:
            self._job_lock.release()

    def _run(self, request, stop_event, generation):
        response = Queue()
        with self._worker_lock:
            self._check_cancelled(stop_event, generation)
            if self._broker is not None and self._broker.process.poll() is not None:
                exited, self._broker = self._broker, None
                exited.close()
            if self._broker is None:
                self._broker = _Broker(self.executable)
            broker = self._broker
            broker.requests.put((request, response))

        deadline = time.monotonic() + self.timeout
        try:
            while True:
                self._check_cancelled(stop_event, generation)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f'Inpainting worker timed out after {self.timeout:g} seconds.')
                try:
                    reply = response.get(timeout=min(remaining, 0.05))
                    break
                except Empty:
                    continue
            self._check_cancelled(stop_event, generation)
            if isinstance(reply, Exception):
                raise RuntimeError(f'Inpainting worker connection failed: {reply}') from reply
        except (OSError, RuntimeError):
            self._discard(broker)
            raise

        if not reply['ok']:
            raise RuntimeError(reply['error'])
        return broker
