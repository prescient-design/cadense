import torch


class StickTimeSampler(torch.nn.Module):
    """Module for sampling time from a stick distribution.

    Implements sampling from a probability density that linearly increases
    from t_min to t_transition and then stays constant until t_max.

    Parameters
    ----------
    t_min : float
        Minimum time point.
    t_max : float
        Maximum time point.
    t_transition : float
        Time point where the distribution transitions from linear to constant.
    """

    def __init__(self, t_min=0.0, t_max=1.0, t_transition=0.25):
        super(StickTimeSampler, self).__init__()
        assert t_min < t_transition < t_max, "Ensure t_min < t_transition < t_max"
        self.t_min = t_min
        self.t_max = t_max
        self.t_transition = t_transition

        # Precompute constants
        self.h = 1.0 / ((t_transition - t_min) / 2.0 + (t_max - t_transition))
        self.a = self.h * (t_transition - t_min) / 2.0  # CDF at t_transition

    def forward(self, B: torch.Size, device: torch.device):
        """Sample from the distribution."""
        u = torch.rand(B, device=device)
        return torch.where(
            u > self.a,
            self.t_transition + (u - self.a) / self.h * (self.t_max - self.t_transition),
            self.t_min + (2.0 * u / self.h * (self.t_transition - self.t_min)).sqrt(),
        )
