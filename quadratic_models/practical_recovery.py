from pathlib import Path

import numpy as np
import pandas as pd


FAULT_STEPS = (10, 25, 50, 75)
DETECTION_DELAYS = (0, 4, 16)
ERRORS = (10, 50, 100, 1000)
OBSERVATION_STEPS = 50
CHECKPOINT_INTERVAL = 10
STRATEGIES = ("Continue training", "Reset moments", "Restart Adam", "Rollback and replay")
OUTPUT = Path(__file__).resolve().parent / "importance_analysis" / "practical_recovery_results.csv"


def loss(weights):
    if len(weights) == 1:
        return weights[0] ** 2
    return weights[0] ** 2 + weights[0] * weights[1] + weights[1] ** 2


def gradient(weights):
    if len(weights) == 1:
        return 2 * weights
    return np.array([2 * weights[0] + weights[1], weights[0] + 2 * weights[1]])


def adam_step(weights, m, v, step, error=0):
    grad = gradient(weights)
    grad[0] += error
    m = 0.9 * m + 0.1 * grad
    v = 0.99 * v + 0.01 * grad**2
    m_hat = m / (1 - 0.9 ** step)
    v_hat = v / (1 - 0.99 ** step)
    weights = weights - 0.1 * m_hat / (np.sqrt(v_hat) + 1e-8)
    return weights, m, v


def simulate(dimension, fault_step, delay, error, strategy):
    total_steps = fault_step + delay + 1 + OBSERVATION_STEPS
    initial = np.full(dimension, 5.0)
    weights = initial.copy()
    m = np.zeros(dimension)
    v = np.zeros(dimension)
    clean_weights = initial.copy()
    clean_m = np.zeros(dimension)
    clean_v = np.zeros(dimension)
    clean_states = [(clean_weights.copy(), clean_m.copy(), clean_v.copy())]
    clean_losses = [loss(clean_weights)]
    for step in range(total_steps):
        clean_weights, clean_m, clean_v = adam_step(clean_weights, clean_m, clean_v, step + 1)
        clean_states.append((clean_weights.copy(), clean_m.copy(), clean_v.copy()))
        clean_losses.append(loss(clean_weights))

    losses = [loss(weights)]
    optimizer_step = 0
    replay_steps = 0
    detection_step = fault_step + delay + 1
    for step in range(total_steps):
        if step == detection_step:
            if strategy in ("Reset moments", "Restart Adam"):
                m = np.zeros(dimension)
                v = np.zeros(dimension)
                if strategy == "Restart Adam":
                    optimizer_step = 0
            elif strategy == "Rollback and replay":
                checkpoint = (fault_step // CHECKPOINT_INTERVAL) * CHECKPOINT_INTERVAL
                weights, m, v = (state.copy() for state in clean_states[checkpoint])
                optimizer_step = checkpoint
                for replay_step in range(checkpoint, detection_step):
                    optimizer_step += 1
                    weights, m, v = adam_step(weights, m, v, optimizer_step)
                    replay_steps += 1
                losses[-1] = loss(weights)
        optimizer_step += 1
        injected_error = error if step == fault_step else 0
        weights, m, v = adam_step(weights, m, v, optimizer_step, injected_error)
        losses.append(loss(weights))

    start = detection_step + 1
    excess = np.array(losses[start:start + OBSERVATION_STEPS]) - np.array(
        clean_losses[start:start + OBSERVATION_STEPS]
    )
    return {
        "positive cumulative excess loss": np.maximum(excess, 0).sum(),
        "signed cumulative excess loss": excess.sum(),
        "peak excess loss": excess.max(),
        "final loss": losses[start + OBSERVATION_STEPS - 1],
        "replay steps": replay_steps,
        "total optimizer steps": total_steps + replay_steps,
    }


def run_analysis():
    rows = []
    for dimension in (1, 2):
        for fault_step in FAULT_STEPS:
            for delay in DETECTION_DELAYS:
                for error in (0, *ERRORS):
                    signs = ("False alarm",) if error == 0 else ("Positive", "Negative")
                    for sign in signs:
                        signed_error = -error if sign == "Negative" else error
                        for strategy in STRATEGIES:
                            metrics = simulate(dimension, fault_step, delay, signed_error, strategy)
                            rows.append({
                                "dimension": f"{dimension}D",
                                "fault step": fault_step,
                                "detection delay": delay,
                                "error": error,
                                "direction": sign,
                                "strategy": strategy,
                                **metrics,
                            })
    results = pd.DataFrame(rows)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT, index=False)
    return results


if __name__ == "__main__":
    run_analysis()
