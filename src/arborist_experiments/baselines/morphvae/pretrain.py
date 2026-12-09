"""
Created on Wed December 9 2026

@author: Anna Grim
@email: anna.grim@alleninstitute.org

Unsupervised pretraining of the MorphVAE encoder on the reconstruction of
walks, with the optimization of the paper (Laturnus & Berens, 2021, ICML):
Adam with a learning rate halved every 50 epochs, teacher forcing at 50%
and gradient clipping.

    pretrain(MorphVAE(), tree_samples, out_dir)
    encoder = MorphVAE.load(os.path.join(out_dir, "morphvae_encoder.pth"))
"""

import os
import random

import torch


def pretrain(encoder, tree_samples, out_dir, n_epochs=150, batch_size=128, lr=1e-2, device=None):
    """
    Pretrains a MorphVAE encoder and saves it to
    ``out_dir/morphvae_encoder.pth``, readable with ``MorphVAE.load``.

    Parameters
    ----------
    encoder : MorphVAE
        Encoder to pretrain, in place.
    tree_samples : List[TreeSample]
        Training trees.
    out_dir : str
        Directory the encoder is written to.
    n_epochs : int, optional
        Default is 150.
    batch_size : int, optional
        Trees per batch. Default is 128.
    lr : float, optional
        Initial learning rate. Default is 1e-2.
    device : str or torch.device, optional
        Defaults to the GPU if there is one.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    encoder.to(device).train()
    optimizer = torch.optim.Adam(encoder.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)
    tree_samples = list(tree_samples)
    for epoch in range(n_epochs):
        random.shuffle(tree_samples)
        epoch_loss = 0.0
        for i in range(0, len(tree_samples), batch_size):
            loss = encoder.reconstruction_loss(tree_samples[i:i + batch_size])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()
        scheduler.step()
        print(f"epoch {epoch + 1}/{n_epochs} | loss per tree {epoch_loss / len(tree_samples):.4f}", flush=True)
    os.makedirs(out_dir, exist_ok=True)
    encoder.save(os.path.join(out_dir, "morphvae_encoder.pth"))
