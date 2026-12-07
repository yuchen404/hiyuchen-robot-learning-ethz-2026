import numpy as np


def generate_quintic_spline_waypoints(start, end, num_points):

    """
    # TODO:

    Steps:
    1. Generate `num_points` linearly spaced time steps `s` between 0 and 1.
    2. Apply the quintic time scaling polynomial function which can be found in the slides to get `f_s`.
    3. Interpolate between `start` and `end` using `start + (end - start) * f_s`.
    
    Args:
        start (np.ndarray): Starting waypoint.
        end (np.ndarray): Ending waypoint.
        num_points (int): Number of points in the trajectory.
        
    Returns:
        np.ndarray: Generated waypoints.
    """
    s = np.linspace(0.0, 1.0, num_points)
    f_s = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5

    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)

    scale = f_s.reshape((num_points, ) + (1, ) * start.ndim)

    return start + (end - start) * scale

def pid_control(tracking_error_history, timestep, Kp=150.0, Ki=0.0, Kd=0.01):
    """
    # TODO:
    Compute the PID control signal based on the tracking error history.
    
    Steps:
    1. The Proportional (P) term is the most recent error.
    2. The Integral (I) term is the sum of all past errors, multiplied by the simulation timestep.
    3. The Derivative (D) term is the rate of change of the error (difference between the last two errors divided by the timestep).
       If there is only one error in history, the D term should be zero.
    4. Compute the final control signal: Kp * P + Ki * I + Kd * D.
    
    Args:
        tracking_error_history (np.ndarray): History of tracking errors.
        timestep (float): Simulation timestep.
        Kp (float): Proportional gain.
        Ki (float): Integral gain.
        Kd (float): Derivative gain.
        
    Returns:
        np.ndarray: Control signal.
    """
    trac_history = np.asarray(tracking_error_history, dtype=np.float64)
    if trac_history.size == 0:
        return np.zeros_like(start)

    error = history[-1]
    integral = np.sum(trac_history, axis=0) * timestep

    if trac_history.size > 1:
        derivative = (trac_history[-1] - trac_history[-2]) / timestep
    else:
        derivative = np.zeros_like(error)

    return Kp * error + Ki * integral + Kd * derivative
    
            