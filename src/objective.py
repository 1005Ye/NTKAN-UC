"""One factor only: decouple the binary-capacity scale from smooth physics."""


def physical_objectives(smooth, hard, config, ramp):
    smooth_scale = config['physics_scale'] * ramp
    capacity_scale = config['capacity_scale'] * ramp
    return smooth_scale * smooth, capacity_scale * config['hard_capacity_weight'] * hard
