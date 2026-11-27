"""Stage-wise curriculum adapted to the current 1000-iteration VGG16 script."""


def validate_states(states, stage_interval):
    if stage_interval <= 0:
        raise ValueError("stage_interval must be positive")
    required = {"Gauss", "Jigsaw", "Perlin"}
    if set(states) != required:
        raise ValueError(f"states must contain exactly {sorted(required)}")
    if any(state.prior_batch < 1 for state in states.values()):
        raise ValueError("prior_batch must be at least 1")


def advance_curriculum(iteration, states, stage_interval=400):
    """Double difficulty and batch size at each nonzero stage boundary.

    The three priors use different difficulty directions:
    - Gaussian: ``std`` doubles, capped at 127.
    - Jigsaw: ``fre`` doubles.
    - Perlin: ``perlin_scale`` halves, floored at 10.
    - Every prior: ``prior_batch`` doubles.

    The supplied namespaces are mutated and retained across iterations.
    Returns ``True`` only when a new curriculum stage is entered.
    """
    validate_states(states, stage_interval)
    if iteration <= 0 or iteration % stage_interval != 0:
        return False

    states["Gauss"].std = min(states["Gauss"].std * 2, 127)
    states["Jigsaw"].fre *= 2
    states["Perlin"].perlin_scale = max(states["Perlin"].perlin_scale / 2, 10)

    for state in states.values():
        state.prior_batch *= 2
    return True


def expected_samples_per_prior(iterations, stage_interval=400, initial_batch=1):
    """Return the number of generated samples for one prior."""
    if iterations < 1:
        return 0
    batch = initial_batch
    total = 0
    for iteration in range(iterations):
        if iteration > 0 and iteration % stage_interval == 0:
            batch *= 2
        total += batch
    return total
