import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm


class DINOFeatureWrapper(nn.Module):
    """Thin wrapper to expose forward_features only."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model.forward_features(x)


def extract_features(df, model, batch_size=16, num_workers=4, device='cuda'):
    dataset = BiomassDataset(df)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    model.eval()
    features = []

    with torch.no_grad():
        for batch in tqdm(loader):
            B, T, C, H, W = batch.shape
            batch = batch.view(B * T, C, H, W).to(device)

            out = model(batch)
            patch_tokens = out['x_norm_patchtokens']
            pooled = patch_tokens.mean(dim=1)

            pooled = pooled.view(B, T, -1).cpu().numpy()
            features.append(pooled.reshape(B, -1))

    return np.concatenate(features)