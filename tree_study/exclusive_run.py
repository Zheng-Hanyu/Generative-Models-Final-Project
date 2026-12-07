"""Run one single-process benchmark while monitoring its physical GPU via NVML."""
import os
import signal
import subprocess
import sys
import time

import pynvml as nvml


def main():
    index = int(sys.argv[1])
    nvml.nvmlInit()
    gpu = nvml.nvmlDeviceGetHandleByIndex(index)
    initial = nvml.nvmlDeviceGetMemoryInfo(gpu).used
    query = subprocess.check_output(["nvidia-smi", "-i", str(index),
                                     "--query-gpu=memory.used,utilization.gpu",
                                     "--format=csv,noheader,nounits"], text=True)
    used, util = map(int, query.split(","))
    if used > 4 or util or nvml.nvmlDeviceGetComputeRunningProcesses(gpu):
        print(f"GPU {index} is occupied at admission", flush=True)
        return 75

    proc = subprocess.Popen(sys.argv[2:], start_new_session=True,
                            env={**os.environ, "CUDA_VISIBLE_DEVICES": str(index)})
    unmatched = 0
    try:
        while proc.poll() is None:
            used = nvml.nvmlDeviceGetMemoryInfo(gpu).used - initial
            processes = nvml.nvmlDeviceGetComputeRunningProcesses(gpu)
            foreign = [p.pid for p in processes if p.pid != proc.pid]
            own = sum(p.usedGpuMemory or 0 for p in processes if p.pid == proc.pid)
            # A container may hide foreign PIDs. A sustained unaccounted
            # allocation also invalidates the measurement. Two samples avoid
            # racing the model loader between the independent NVML queries.
            unmatched = unmatched + 1 if used - own > 128 * 2**20 else 0
            if foreign or unmatched >= 2:
                print(f"GPU {index} contention, other PIDs={foreign}, "
                      f"unaccounted MiB={(used-own)//2**20}; discarding attempt", flush=True)
                return 75
            time.sleep(0.25)
        return proc.returncode
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        nvml.nvmlShutdown()


if __name__ == "__main__":
    sys.exit(main())
