import random


def _validate_intensity(intensity):
    if not (0.0 < intensity <= 1.0):
        raise ValueError(f"intensity must be in (0.0, 1.0], got {intensity}")


def timed_pcie(env, pipeline, duration_ms, num_hogs=2, hog_time_ms=10, intensity=1.0):
    _validate_intensity(intensity)
    rest_time_ms = (hog_time_ms + 1.0) / intensity - hog_time_ms

    def hog_process():
        end = env.now + duration_ms

        while env.now < end:
            with pipeline.host_pcie.request() as req:
                yield req

                remaining = max(0.0, end - env.now)
                if remaining > 0:
                    yield env.timeout(min(hog_time_ms, remaining))

            remaining = max(0.0, end - env.now)
            if remaining > 0:
                yield env.timeout(min(rest_time_ms, remaining))

    processes = [env.process(hog_process()) for _ in range(num_hogs)]
    yield env.all_of(processes)


def timed_cpu(env, pipeline, duration_ms, num_hogs=4, hog_time_ms=100, intensity=1.0):
    _validate_intensity(intensity)
    effective_hog_ms = hog_time_ms if intensity >= 1.0 else min(hog_time_ms, 20.0)
    rest_time_ms = (
        0.0
        if intensity >= 1.0
        else effective_hog_ms * (1.0 - intensity) / intensity
    )

    def hog_process():
        end = env.now + duration_ms

        while env.now < end:
            with pipeline.host_cpu.request() as req:
                yield req

                remaining = max(0.0, end - env.now)
                if remaining > 0:
                    yield env.timeout(min(effective_hog_ms, remaining))

            if rest_time_ms > 0:
                remaining = max(0.0, end - env.now)
                if remaining > 0:
                    yield env.timeout(min(rest_time_ms, remaining))

    processes = [env.process(hog_process()) for _ in range(num_hogs)]
    yield env.all_of(processes)


def timed_ssd(env, pipeline, duration_ms, hog_time_ms=5, intensity=1.0):
    _validate_intensity(intensity)
    rest_time_ms = (hog_time_ms + 1.0) / intensity - hog_time_ms
    end = env.now + duration_ms

    while env.now < end:
        with pipeline.ssd.request() as req:
            yield req

            remaining = max(0.0, end - env.now)
            if remaining > 0:
                yield env.timeout(min(hog_time_ms, remaining))

        remaining = max(0.0, end - env.now)
        if remaining > 0:
            yield env.timeout(min(rest_time_ms, remaining))


def timed_network(env, pipeline, duration_ms, hog_time_ms=3, intensity=1.0):
    _validate_intensity(intensity)
    rest_time_ms = (hog_time_ms + 1.0) / intensity - hog_time_ms
    end = env.now + duration_ms

    while env.now < end:
        with pipeline.network.request() as req:
            yield req

            remaining = max(0.0, end - env.now)
            if remaining > 0:
                yield env.timeout(min(hog_time_ms, remaining))

        remaining = max(0.0, end - env.now)
        if remaining > 0:
            yield env.timeout(min(rest_time_ms, remaining))


def timed_noisy_neighbour(
    env,
    pipeline,
    duration_ms,
    rate_per_sec=1500,
    intensity=1.0,
):
    _validate_intensity(intensity)
    effective_rate = rate_per_sec * intensity
    end = env.now + duration_ms

    def neighbour_request():
        for stage_name, mean_time in [
            ("target_nic", 1.0),
            ("target_pcie", 1.0),
        ]:
            resource = getattr(pipeline, stage_name)

            with resource.request() as req:
                yield req
                yield env.timeout(pipeline.service_time(mean_time))

    while env.now < end:
        gap = random.expovariate(effective_rate / 1000.0)
        remaining = end - env.now

        if gap > remaining:
            yield env.timeout(remaining)
            break

        yield env.timeout(gap)

        if env.now < end:
            env.process(neighbour_request())