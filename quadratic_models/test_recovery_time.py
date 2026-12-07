import numpy as np

from helpers import DETECTION_DELAYS, NUM_TIMESTEPS, T_CORRUPTION, calculate_metrics


epsilon = 0.01


def recovery_time_for(excess_loss, detection_delay):
    clean_loss = np.zeros(NUM_TIMESTEPS + detection_delay + 1)
    corrupted_loss = clean_loss.copy()
    detection_step = T_CORRUPTION + detection_delay + 1
    corrupted_loss[detection_step:] = excess_loss
    return calculate_metrics(
        clean_loss,
        corrupted_loss,
        T_CORRUPTION,
        epsilon,
        detection_delay,
    )[2]


for detection_delay in DETECTION_DELAYS:
    assert recovery_time_for(0, detection_delay) == 0, detection_delay


for detection_delay in DETECTION_DELAYS:
    excess_loss = np.zeros(NUM_TIMESTEPS - T_CORRUPTION)
    excess_loss[:3] = epsilon + 1
    assert recovery_time_for(excess_loss, detection_delay) == 3, detection_delay


for detection_delay in DETECTION_DELAYS:
    assert recovery_time_for(epsilon + 1, detection_delay) is None, detection_delay
