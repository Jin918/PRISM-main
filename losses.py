"""Core training objectives. Contrastive supervision here is illustrative."""
import torch
import torch.nn.functional as F


def cox_loss(risk, time, event):
    """Negative Cox partial log-likelihood with Breslow handling of tied times.

    Supply a complete risk set (not arbitrary independent mini-batches).
    """
    risk, time, event = risk.reshape(-1), time.reshape(-1), event.reshape(-1)
    if not (risk.shape == time.shape == event.shape):
        raise ValueError('Risk, time and event must have equal lengths.')
    if not torch.all((event == 0) | (event == 1)):
        raise ValueError('Event indicators must be 0 or 1.')
    observed = event.bool()
    if not observed.any():
        raise ValueError('Cox loss requires at least one observed event.')
    # Row i contains the patients at risk at event time i.
    eligible = time[None, :] >= time[observed, None]
    denominator = torch.logsumexp(risk[None, :].masked_fill(~eligible, -torch.inf), dim=1)
    return (denominator - risk[observed]).mean()


def proto_diversity_loss(P):
    Pn = F.normalize(P, dim=-1)
    gram = Pn @ Pn.T
    K = gram.size(0)
    off_diag = gram - torch.eye(K, device=gram.device, dtype=gram.dtype)
    return off_diag.square().sum() / (K * (K - 1) + 1e-6)


def assignment_balance_loss(assign):
    usage = assign.mean(dim=(0, 1))
    return (usage - 1.0 / usage.numel()).square().mean()


def contrastive_loss(morph, gene, temperature=0.1):
    """Illustrative paired-patient symmetric InfoNCE, not the original loss."""
    a = F.normalize(morph.mean(dim=1), dim=-1)
    b = F.normalize(gene.mean(dim=1), dim=-1)
    logits = a @ b.T / temperature
    target = torch.arange(a.size(0), device=a.device)
    return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target))


def objective(model, output, time, event, alignment_weight=1.0,
              diversity_weight=0.0, balance_weight=0.1):
    return (cox_loss(output['risk'], time, event)
            + alignment_weight * contrastive_loss(output['morph'], output['gene'])
            + diversity_weight * proto_diversity_loss(model.apl.prototypes)
            + balance_weight * assignment_balance_loss(output['assignment']))
