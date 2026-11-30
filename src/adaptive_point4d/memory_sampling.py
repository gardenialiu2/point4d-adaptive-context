"""Time-weighted live allocator usage; deliberately separate from pass peaks."""
import math
import threading
import time


def weighted_memory(samples, bounds=None):
    if len(samples) < 2:
        raise ValueError('at least two timestamped memory samples required')
    if bounds is not None:
        start,end=bounds
        if not samples[0]['seconds']<=start<end<=samples[-1]['seconds']:
            raise ValueError('samples must bracket the measured runtime window')
        points=[start]+[r['seconds'] for r in samples if start<r['seconds']<end]+[end]
        clipped=[];index=0
        for t in points:
            while index+1<len(samples)-1 and samples[index+1]['seconds']<t:index+=1
            a,b=samples[index:index+2];fraction=(t-a['seconds'])/(b['seconds']-a['seconds'])
            clipped.append({'seconds':t,**{key:a[key]+fraction*(b[key]-a[key]) for key in ('allocated_bytes','reserved_bytes')}})
        samples=clipped
    area = {'allocated_bytes': 0., 'reserved_bytes': 0.}
    elapsed = 0.
    for a, b in zip(samples, samples[1:]):
        dt = b['seconds'] - a['seconds']
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError('memory samples must have strictly increasing timestamps')
        elapsed += dt
        for key in area:
            for row in (a, b):
                if not math.isfinite(row[key]) or row[key] < 0:
                    raise ValueError('memory samples must be finite nonnegative bytes')
            area[key] += dt * (a[key] + b[key]) / 2
    return {'duration_seconds': elapsed, 'sample_count': len(samples),
            'time_average_allocated_bytes': area['allocated_bytes'] / elapsed,
            'time_average_reserved_bytes': area['reserved_bytes'] / elapsed,
            'integration': 'trapezoidal time-weighted samples; resident model included',
            'peak_definition': 'use allocator peaks in pass ledger, not sampled maxima'}


class PolicyMemorySampler:
    def __init__(self, read, interval_seconds=.1):
        self.read = read
        self.interval = interval_seconds
        self.samples = []
        self.error = None
        self.stop_event = threading.Event()

    def sample(self):
        values = self.read()
        self.samples.append({'seconds': time.perf_counter(),
            'allocated_bytes': int(values['allocated_bytes']), 'reserved_bytes': int(values['reserved_bytes'])})

    def loop(self):
        try:
            while not self.stop_event.wait(self.interval): self.sample()
        except Exception as e:
            self.error = e
            self.stop_event.set()

    def start(self):
        self.sample()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def stop(self, bounds=None):
        self.stop_event.set()
        self.thread.join()
        self.sample()
        if self.error: raise RuntimeError('memory sampling failed') from self.error
        return {**weighted_memory(self.samples,bounds), 'nominal_interval_seconds': self.interval,
                'scope': 'measured policy rollout; excludes model loading, warmup, final export'}
