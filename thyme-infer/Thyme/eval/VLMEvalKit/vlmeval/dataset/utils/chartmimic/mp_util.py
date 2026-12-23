# Modified for ReVuE.
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import traceback
import os
from typing import Callable, Iterable
from ....smp import *

logger = get_logger("ChartMimic/mp_util")


def track_progress_rich_new(
    func: Callable,
    tasks: Iterable = tuple(),
    nproc: int = 1,
    save=None,
    keys=None,
    **kwargs
) -> list:
    if save:
        os.makedirs(os.path.dirname(save), exist_ok=True)
        if not os.path.exists(save):
            dump({}, save)
        res = load(save)
    else:
        res = {}

    results = [None] * len(tasks)
    future_to_idx = {}

    with ProcessPoolExecutor(max_workers=nproc) as executor:
        for idx, inp in enumerate(tasks):
            if isinstance(inp, dict):
                future = executor.submit(func, **inp)
            elif isinstance(inp, (list, tuple)):
                future = executor.submit(func, *inp)
            else:
                future = executor.submit(func, inp)
            future_to_idx[future] = idx

        with tqdm(total=len(tasks)) as pbar:
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                key = keys[idx] if keys else None
                try:
                    result = future.result()
                except Exception as e:
                    exc_type = type(e).__name__
                    err_msg = f"[{exc_type}] Exception in task {key or idx}: {str(e)}"
                    logger.error(err_msg)
                    logger.error("Full traceback:")
                    logger.error(traceback.format_exc())

                    result = getattr(e, 'result', (-1, {
                        'msg': err_msg,
                        'traceback': traceback.format_exc(),
                    }))

                results[idx] = result
                if keys and key is not None:
                    res[key] = result
                if save:
                    dump(res, save)

                pbar.update(1)

    return results
