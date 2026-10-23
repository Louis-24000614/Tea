def flow_proxy(previous_fill, current_fill, previous_timestamp_ns, current_timestamp_ns, max_abs_rate=2.0):
    dt = (current_timestamp_ns - previous_timestamp_ns) / 1e9
    if dt <= 0: return 0.0
    return max(-max_abs_rate, min(max_abs_rate, (current_fill - previous_fill) / dt))
