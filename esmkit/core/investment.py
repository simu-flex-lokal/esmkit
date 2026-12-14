"""Annualisation of investment costs."""


def annuity_factor(lifetime: float, wacc: float) -> float:
    """The capital recovery factor (1/a) for a lifetime in years and a weighted average cost of capital (-)."""
    if wacc > 0:
        return ((1 + wacc) ** lifetime) * wacc / (((1 + wacc) ** lifetime) - 1)
    # Without a cost of capital the annuity is straight-line repayment.
    return 1.0 / lifetime
