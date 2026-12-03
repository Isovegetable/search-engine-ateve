"""Run one validated dataset with its actual query total."""
import gc
from time import perf_counter
import torch
from launch_round import CudaUnavailable, DEVICE, GpuSampler, MIB, load_and_verify, release, score_query


def run_group(result, adapter, logger, record):
    key, year = result.model, result.dataset.year
    expected = result.dataset.counts.queries
    pending = result.pending()
    log_prefix = f"model={key} year={year}"
    logger.info("stage=group_start %s completed_queries=%d pending_queries=%d",
                log_prefix, expected - len(pending), len(pending))
    if not pending:
        result.finalize()
        logger.info("status=complete %s resumed=true", log_prefix)
        return
    completed = expected - len(pending)
    with GpuSampler(logger, key, year) as sampler:
        try:
            for attempt in (1, 2):
                if not pending:
                    break
                retry = []
                try:
                    load_and_verify(adapter, key, year, logger)
                except CudaUnavailable:
                    raise
                except Exception as exc:
                    logger.exception("stage=load %s affected_qids=%s", log_prefix, ",".join(pending))
                    record("load_failure", model=key, year=year, qids=pending,
                           oom=isinstance(exc, torch.cuda.OutOfMemoryError), error=str(exc))
                    break
                for qid in pending:
                    torch.cuda.reset_peak_memory_stats(DEVICE)
                    started = perf_counter()
                    error = None
                    try:
                        rows = score_query(adapter, key, result.dataset, qid)
                        torch.cuda.synchronize(DEVICE)
                    except Exception as exc:
                        oom = isinstance(exc, torch.cuda.OutOfMemoryError) or "cuda out of memory" in str(exc).lower()
                        error = (str(exc), oom)
                        logger.exception("stage=score %s qid=%s attempt=%s cuda_oom=%s",
                                         log_prefix, qid, attempt, oom)
                    seconds = perf_counter() - started
                    peak = torch.cuda.max_memory_allocated(DEVICE)
                    reserved = torch.cuda.max_memory_reserved(DEVICE)
                    if error:
                        reason, oom = error
                        record("query", model=key, year=year, qid=qid, ok=False, oom=oom,
                               seconds=seconds, peak=peak, reserved=reserved, error=reason)
                        if oom and attempt == 1:
                            retry.append(qid)
                        gc.collect()
                        torch.cuda.empty_cache()
                        continue
                    result.save_query(qid, rows)
                    record("query", model=key, year=year, qid=qid, ok=True, oom=False,
                           seconds=seconds, peak=peak, reserved=reserved, candidates=len(rows))
                    completed += 1
                    logger.info("stage=query_complete %s qid=%s progress=%d/%d candidates=%d "
                                "inference_seconds=%.4f peak_allocated_mib=%.2f peak_reserved_mib=%.2f",
                                log_prefix, qid, completed, expected, len(rows), seconds, peak / MIB, reserved / MIB)
                release(adapter)
                pending = retry
        finally:
            release(adapter)
    record("sampler", model=key, year=year, samples=sampler.samples)
    if completed == expected:
        result.finalize()
        logger.info("status=complete %s", log_prefix)
    else:
        logger.error("status=incomplete %s completed_queries=%d", log_prefix, completed)

