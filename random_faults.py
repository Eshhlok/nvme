import random


def timed_pcie(env, pipeline, duration_ms, num_hogs=2, hog_time_ms=10.0, intensity=1.0):
    rest_ms = 1.0 if intensity >= 1.0 else (hog_time_ms + 1.0) / intensity - hog_time_ms

    def hog():
        end = env.now + duration_ms
        while env.now < end:
            with pipeline.host_pcie.request() as req:
                yield req
                rem = max(0.0, end - env.now)
                if rem > 0:
                    yield env.timeout(min(hog_time_ms, rem))
            if rest_ms > 0:
                rem = max(0.0, end - env.now)
                if rem > 0:
                    yield env.timeout(min(rest_ms, rem))

    procs = [env.process(hog()) for _ in range(num_hogs)]
    yield env.all_of(procs)


def timed_cpu(env, pipeline, duration_ms, num_hogs=4, slice_ms=20.0, intensity=1.0):
    """Unified 20 ms hold slice across all intensities (rest_ms=0.0 at 1.0x)."""
    rest_ms = 0.0 if intensity >= 1.0 else slice_ms * (1.0 - intensity) / intensity

    def hog():
        end = env.now + duration_ms
        while env.now < end:
            with pipeline.host_cpu.request() as req:
                yield req
                rem = max(0.0, end - env.now)
                if rem > 0:
                    yield env.timeout(min(slice_ms, rem))
            if rest_ms > 0:
                rem = max(0.0, end - env.now)
                if rem > 0:
                    yield env.timeout(min(rest_ms, rem))

    procs = [env.process(hog()) for _ in range(num_hogs)]
    yield env.all_of(procs)


def timed_ssd(env, pipeline, duration_ms, hog_time_ms=5.0, intensity=1.0):
    rest_ms = 1.0 if intensity >= 1.0 else (hog_time_ms + 1.0) / intensity - hog_time_ms
    end = env.now + duration_ms
    while env.now < end:
        with pipeline.ssd.request() as req:
            yield req
            rem = max(0.0, end - env.now)
            if rem > 0:
                yield env.timeout(min(hog_time_ms, rem))
        if rest_ms > 0:
            rem = max(0.0, end - env.now)
            if rem > 0:
                yield env.timeout(min(rest_ms, rem))


def timed_network(env, pipeline, duration_ms, hog_time_ms=3.0, intensity=1.0):
    rest_ms = 1.0 if intensity >= 1.0 else (hog_time_ms + 1.0) / intensity - hog_time_ms
    end = env.now + duration_ms
    while env.now < end:
        with pipeline.network.request() as req:
            yield req
            rem = max(0.0, end - env.now)
            if rem > 0:
                yield env.timeout(min(hog_time_ms, rem))
        if rest_ms > 0:
            rem = max(0.0, end - env.now)
            if rem > 0:
                yield env.timeout(min(rest_ms, rem))


def timed_noisy_neighbour(env, pipeline, duration_ms, rate_per_sec=1500.0, intensity=1.0):
    effective_rate = rate_per_sec * intensity
    if effective_rate <= 0:
        yield env.timeout(duration_ms)
        return
    end = env.now + duration_ms

    def noise_req():
        with pipeline.target_nic.request() as r1:
            yield r1
            yield env.timeout(pipeline.service_time(1.0))
        with pipeline.target_pcie.request() as r2:
            yield r2
            yield env.timeout(pipeline.service_time(1.0))

    while env.now < end:
        inter = random.expovariate(effective_rate / 1000.0)
        rem = max(0.0, end - env.now)
        if inter >= rem:
            yield env.timeout(rem)
            break
        yield env.timeout(inter)
        env.process(noise_req())