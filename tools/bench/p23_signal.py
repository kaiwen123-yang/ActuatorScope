"""P23 offline position references in feedback degrees and seconds. No device access."""
import math

CENTER = 31.5
BINS = (0.1, 0.2, 0.4, 0.7, 1.1, 1.6, 2.0)
AMP = (0.62, 0.42, 0.29, 0.18, 0.11, 0.064, 0.044)
PHASE = (4.68905276, 5.15754184, 5.03199131, 2.34254722, 5.44960291, 4.22976158, 3.79428398)
K = math.log(20)/50
DURATION = {"align": 3.0, "chirp": 54.0, "multisine": 34.0}


def fade(x):
    u = min(1., max(x, 0.))
    return u**3*(10+u*(-15+6*u))


def position(kind, t):
    """The 2 s shoulders are excluded from the main frequency-domain analysis."""
    if kind == "align":
        return 34.8+(CENTER-34.8)*fade(t/3)
    s = t-2
    if kind == "chirp":
        f = .1*math.exp(K*s)
        omega = 2*math.pi*f
        envelope = 1/math.sqrt((1/1.8)**2 + (omega/3.6)**2 + (omega**2/16.)**2)
        delta = envelope*math.sin(2*math.pi*(f-.1)/K)
    elif kind == "multisine":
        delta = sum(a*math.sin(2*math.pi*f*s+p) for f, a, p in zip(BINS, AMP, PHASE))
    else:
        raise ValueError(kind)
    return CENTER + delta*fade(t/2)*fade((DURATION[kind]-t)/2)


def unwrap_step(old_count, new_count):
    """Smallest signed increment for adjacent 0.1° readings. Reject implausible gaps."""
    delta = new_count-old_count
    if abs(delta) <= 5:
        return delta, 0
    for boundary in (0, -1800):
        if min(old_count, new_count) < boundary-1 or max(old_count, new_count) > boundary+3601:
            continue
        for sign in (-1, 1):
            if abs(delta+sign*3600) <= 5:
                return delta+sign*3600, sign
    raise ValueError("ambiguous angular discontinuity")


if __name__ == "__main__":
    import numpy as np
    for label, duration in DURATION.items():
        times = np.linspace(0., duration, 1000*int(duration)+1)
        q = np.array([position(label, t) for t in times])
        v = np.diff(q)*1000
        acc = np.diff(v)*1000
        print(label, len(times), "deg range", q.min(), q.max(), "deg/s", abs(v).max(),
              "deg/s^2", abs(acc).max())
