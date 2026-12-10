"""Illustrative pathway token construction from an already aligned gene matrix."""
import torch


class PathwayTokenizer:
    def fit(self, expression_train, membership):
        """expression_train [N, G], binary membership [P, G]; training data only.

        Gene filtering, identity mapping and ordering must be performed upstream.
        Expression must be nonnegative and already in comparable units.
        """
        if expression_train.ndim != 2 or membership.ndim != 2 or expression_train.shape[1] != membership.shape[1]:
            raise ValueError('Gene dimensions must match.')
        if not torch.isfinite(expression_train).all() or (expression_train < 0).any():
            raise ValueError('Expression must be finite and nonnegative.')
        if not ((membership == 0) | (membership == 1)).all():
            raise ValueError('Membership must be binary.')
        x = torch.log2(expression_train.float() + 1)
        self.mean = x.mean(dim=0)
        self.scale = x.std(dim=0, unbiased=False).clamp_min(1e-6)
        self.membership = membership.to(x).clone()
        return self

    def transform(self, expression):
        if expression.ndim != 2 or expression.shape[1] != self.mean.numel():
            raise ValueError('Use the locked training gene order and dimensions.')
        if not torch.isfinite(expression).all() or (expression < 0).any():
            raise ValueError('Expression must be finite and nonnegative.')
        x = (torch.log2(expression.to(self.mean) + 1) - self.mean) / self.scale
        return x[:, None, :] * self.membership[None, :, :]
