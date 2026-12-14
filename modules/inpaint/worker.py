"""Child process entry point for the Windows inpainting broker."""

import os
import sys


def _serve(stdin, stdout):
    import json
    import mmap
    import re
    import traceback
    from copy import deepcopy
    from multiprocessing.shared_memory import SharedMemory

    import numpy as np

    from modules.base import init_module_registries
    from modules.inpaint import INPAINTERS
    from utils.inpaint_worker import _MAX_REQUEST, _arrays, _buffer_sizes
    from utils.textblock import TextBlock

    init_module_registries(target_modules='inpainter')
    model, model_key = None, None
    while line := stdin.readline(_MAX_REQUEST + 1):
        if len(line) > _MAX_REQUEST or not line.endswith(b'\n'):
            raise ValueError('Invalid inpainting worker request length.')
        memory = None
        try:
            request = json.loads(line)
            shape = request['shape']
            _, size = _buffer_sizes(shape)
            name = request['memory']
            if not re.fullmatch(r'(?:wnsm|psm)_[0-9a-f]+', name):
                raise ValueError('Invalid inpainting shared memory name.')
            params = request['params']
            key = (request['module'], params)
            blocks = request['blocks']
            if blocks is not None:
                blocks = [TextBlock(**block) for block in blocks]
            memory = SharedMemory(name=name)
            if not size <= memory.size < size + mmap.PAGESIZE:
                raise ValueError('Inpainting shared memory size does not match the image.')
            image, mask = _arrays(memory, shape)
            mask.flags.writeable = request['mask_writeable']
            if model_key != key:
                model, model_key = None, None
                model_type = INPAINTERS.module_dict[key[0]]
                # BaseModule patches class defaults in place when applying parameters.
                defaults = model_type.params
                model_type.params = deepcopy(defaults)
                try:
                    model = model_type(**deepcopy(params))
                    configured_params = model.params
                finally:
                    model_type.params = defaults
                model.params = configured_params
                model_key = key
            inpainted = model.inpaint(image, mask, blocks, check_need_inpaint=request['check_need_inpaint'])
            if not isinstance(inpainted, np.ndarray) or inpainted.shape != image.shape or inpainted.dtype != image.dtype:
                raise ValueError('Inpainting worker received an invalid result from the engine.')
            # The engine has finished reading the original. Reuse its slot for the result.
            image[:] = inpainted
            response = {'ok': True}
        except Exception as error:
            traceback.print_exc()
            model, model_key = None, None
            response = {'ok': False, 'error': f'{type(error).__name__}: {error}'[:512]}
        finally:
            image = mask = inpainted = None
            if memory is not None:
                memory.close()
        stdout.write(json.dumps(response, ensure_ascii=False).encode('utf-8', errors='replace') + b'\n')
        stdout.flush()


def main():
    # Preserve the protocol pipe and move Python and native stdout to the log stream
    # before importing any project or model code.
    with os.fdopen(os.dup(sys.stdout.fileno()), 'wb') as stdout:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        sys.stdout = sys.__stdout__ = sys.stderr
        _serve(sys.stdin.buffer, stdout)


if __name__ == '__main__':
    main()
