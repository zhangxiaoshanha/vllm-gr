from itertools import groupby
import json, platform, statistics, time
def grouped(roots):
    runs = [root for root, _ in groupby(roots)]
    return len(set(runs)) == len(runs)
small = (0,) * 4 + (1,) * 4
large = (0,) * 512 + (1,) * 512
def full():
    grouped(small)
    grouped(large)
    grouped(large)
def bench(fn):
    for _ in range(500): fn()
    times = []
    for _ in range(10000):
        start = time.perf_counter_ns()
        fn()
        times.append((time.perf_counter_ns() - start) / 1000)
    times.sort()
    return dict(samples=len(times), median_us=statistics.median(times), p99_us=times[9899])
print(json.dumps(dict(python=platform.python_version(), arch=platform.machine(), eight=bench(lambda: grouped(small)), thousand_twenty_four=bench(lambda: grouped(large)), steps_8_1024_1024=bench(full)), indent=2))
