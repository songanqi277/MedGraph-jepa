"""Cox partial likelihood with Breslow tied event times.

Save as src/utils/survival_loss_breslow.py in OS_JEPA.
No clipping: logcumsumexp computes the denominator stably.
"""
import torch


def deepsurv_cox_loss(risk, time, event, eps=1e-7):
    # Keep the old signature; eps is not needed by logcumsumexp.
    risk = risk.reshape(-1).float()
    time = time.reshape(-1).to(device=risk.device)
    event = event.reshape(-1).to(device=risk.device, dtype=risk.dtype)
    if risk.numel() != time.numel() or risk.numel() != event.numel():
        raise ValueError("risk, time and event must have the same length")
    if not (torch.isfinite(risk).all() and torch.isfinite(time).all()
            and torch.isfinite(event).all()):
        raise ValueError("risk, time or event contains NaN/Inf")
    if not ((event == 0) | (event == 1)).all():
        raise ValueError("event must contain only 0 (censored) or 1 (event)")
    if risk.numel() == 0:
        return risk.sum() * 0.0
    n_events = event.sum()
    if n_events.item() == 0:
        return risk.sum() * 0.0

    order = torch.argsort(time, descending=True)
    sorted_time, sorted_risk, sorted_event = time[order], risk[order], event[order]
    _, counts = torch.unique_consecutive(sorted_time, return_counts=True)
    # All patients at the same time share the denominator at the group's end.
    # Patients censored at that time also belong to that time's risk set.
    group_end = counts.cumsum(0) - 1
    log_denominator = torch.logcumsumexp(sorted_risk, dim=0)[group_end]
    row_denominator = torch.repeat_interleave(log_denominator, counts)
    return ((row_denominator - sorted_risk) * sorted_event).sum() / n_events


def self_test():
    risk = torch.tensor([0.2, 1.5, -0.7, 0.4], requires_grad=True)
    time = torch.tensor([5., 5., 8., 2.])
    event = torch.tensor([1., 1., 0., 1.])
    actual = deepsurv_cox_loss(risk, time, event)
    # Independent direct risk-set expression for each observed event.
    oracle = torch.stack([
        torch.logsumexp(risk[time >= time[i]], dim=0) - risk[i]
        for i in range(len(risk)) if event[i] == 1
    ]).mean()
    torch.testing.assert_close(actual, oracle)
    actual.backward()
    base_gradient = risk.grad.clone()
    for perm in [torch.tensor([1, 0, 2, 3]), torch.tensor([3, 2, 0, 1])]:
        permuted = risk.detach()[perm].clone().requires_grad_(True)
        value = deepsurv_cox_loss(permuted, time[perm], event[perm])
        torch.testing.assert_close(actual.detach(), value)
        value.backward()
        torch.testing.assert_close(base_gradient, permuted.grad[torch.argsort(perm)])
    shifted = deepsurv_cox_loss(risk.detach() + 100., time, event)
    torch.testing.assert_close(actual.detach(), shifted, atol=1e-5, rtol=1e-5)
    zero = deepsurv_cox_loss(risk.detach().requires_grad_(True), time, torch.zeros(4))
    torch.testing.assert_close(zero, torch.tensor(0.))
    zero.backward()
    large = torch.tensor([1000., -1000., 500., -500.], requires_grad=True)
    extreme_loss = deepsurv_cox_loss(large, time, event)
    extreme_loss.backward()
    assert torch.isfinite(extreme_loss) and torch.isfinite(large.grad).all()
    print(f"PASS: direct risk-set oracle; tied-row loss/gradient invariance; "
          f"constant-shift invariance; no events; extreme-risk stability. Loss={actual.item():.8f}")


if __name__ == "__main__":
    self_test()
