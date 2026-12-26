class RouterError(Exception):
    pass


class InvalidConfigError(RouterError):
    pass


class BudgetExceededError(RouterError):
    def __init__(self, requested: float, remaining: float):
        self.requested = requested
        self.remaining = remaining
        super().__init__(
            f"Estimated cost ${requested:.4f} exceeds remaining budget ${remaining:.4f}"
        )