"""Synthetic demonstration. No published performance is reproduced here."""
import json
from pathlib import Path
import torch
from model import PRISMReference
from losses import objective
from preprocess import PathwayTokenizer


def concordance(risk, time, event):
    """Harrell-style concordance for strictly ordered observed times.

    Equal risk predictions count as half; tied observation times are excluded.
    This is a simple demonstration, not the original evaluation pipeline.
    """
    risk, time, event = risk.flatten(), time.flatten(), event.flatten()
    comparable = event.bool()[:, None] & (time[:, None] < time[None, :])
    if not comparable.any():
        return float('nan')
    diff = risk[:, None] - risk[None, :]
    return ((diff > 0).float() + 0.5 * (diff == 0).float())[comparable].mean().item()


def main():
    cfg = json.loads(Path(__file__).with_name('config.json').read_text())
    s, a = cfg['reported_study_settings'], cfg['illustrative_reference_settings']
    torch.manual_seed(s['seed'])
    torch.set_num_threads(2)
    n = 4
    membership = (torch.rand(s['pathways'], s['genes']) < 0.03).float()
    expression = torch.rand(n, s['genes']) * 10
    tokenizer = PathwayTokenizer().fit(expression, membership)
    pathways = tokenizer.transform(expression)
    wsi = torch.randn(n, s['wsi_tokens'], s['wsi_dim'])
    time = torch.tensor([12., 20., 32., 42.])
    event = torch.tensor([1, 0, 1, 0])
    model = PRISMReference(n_wsi=s['wsi_tokens'], wsi_dim=s['wsi_dim'],
                           n_pathways=s['pathways'], gene_dim=s['genes'],
                           n_proto=s['prototypes'], tau=s['prototype_temperature'],
                           hidden=a['hidden'], heads=a['heads'], wsi_depth=s['wsi_depth'],
                           gene_depth=s['pathway_depth'], dropout=s['dropout_or_stochastic_depth'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=s['learning_rate'], weight_decay=s['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, a['demo_epochs'],
                        eta_min=s['learning_rate'] * s['cosine_lower_bound_factor'])
    model.train()
    for epoch in range(a['demo_epochs']):
        optimizer.zero_grad()
        output = model(wsi, pathways)
        loss = objective(model, output, time, event, a['alignment_weight'],
                         s['diversity_weight'], s['balance_weight'])
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()
        scheduler.step()
        print(f'Synthetic epoch {epoch+1}: loss={loss.item():.4f}')
    model.eval()
    with torch.no_grad():
        # Separate synthetic cohort, using unchanged training preprocessing.
        test_wsi = torch.randn_like(wsi)
        test_pathways = tokenizer.transform(torch.rand_like(expression) * 10)
        output = model(test_wsi, test_pathways)
        assert output['assignment'].shape == (n, s['wsi_tokens'], s['prototypes'])
        assert output['alignment'].shape == (n, s['pathways'], s['prototypes'])
        assert torch.allclose(output['assignment'].sum(-1), torch.ones(n, s['wsi_tokens']), atol=1e-5)
        assert torch.allclose(output['alignment'].sum(-1), torch.ones(n, s['pathways']), atol=1e-5)
        assert torch.isfinite(output['risk']).all()
        print('Risk:', tuple(output['risk'].shape))
        print('Patch assignments:', tuple(output['assignment'].shape))
        print('Pathway–prototype weights:', tuple(output['alignment'].shape))
        print('Synthetic C-index:', concordance(output['risk'], time, event))
        print('Synthetic smoke test passed.')


if __name__ == '__main__':
    main()
