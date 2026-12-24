"""
Created on Wed December 9 2026

@author: Anna Grim
@email: anna.grim@alleninstitute.org

MorphVAE encoder (Laturnus & Berens, 2021, ICML): a sequence autoencoder
over the walks from the root of a tree to each of its tips, with a
von Mises-Fisher latent space of fixed concentration. A tree is represented
by the max-pooled latents of its walks. It has the same interface as the
other graph encoders (a TreeSample batch in, one vector per TreeSample
out), and can be trained with a task head or pretrained on the
reconstruction of the walks with ``pretrain.pretrain``.

The architecture follows the authors' code (github.com/berenslab/morphvae).
"""

import random

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

from arborist.data.datasets import collate_curves
from arborist.utils.geometry import reconstruct_diffs


def walks(tree_sample, walk_length):
    """
    Walks from the root of a TreeSample to each of its tips.

    Parameters
    ----------
    tree_sample : TreeSample
        Rooted subgraph from ``arborist.data.datasets``, built by
        ``build_tree_sample``.
    walk_length : int
        Number of nodes after which a walk is truncated.

    Returns
    -------
    List[numpy.ndarray]
        One array of shape (N_i, 3) per tip with N_i <= walk_length, in
        microns with the root at the origin.
    """
    parents = np.asarray(tree_sample.parents)
    paths = []
    for token in np.setdiff1d(np.arange(1, len(parents)), parents):
        pts = []
        while token > 0:
            start = tree_sample.positions.prox_xyz[token]
            pts.append(start + reconstruct_diffs(tree_sample.curves[token - 1][1:])[1:])
            token = parents[token]
        paths.append(np.concatenate([np.zeros((1, 3)), *pts[::-1]])[:walk_length])
    return paths or [np.zeros((1, 3))]


def sample_vmf(mu, kappa, n_samples=5):
    """
    Mean of ``n_samples`` draws from the von Mises-Fisher distributions with
    mean directions ``mu`` (Wood, 1994), differentiable in ``mu``.

    Parameters
    ----------
    mu : torch.Tensor
        Shape (B, D) unit vectors.
    kappa : float
        Concentration.
    n_samples : int, optional
        Default is 5.

    Returns
    -------
    torch.Tensor
        Shape (B, D).
    """
    d = mu.shape[1] - 1
    b = d / (np.sqrt(4 * kappa ** 2 + d ** 2) + 2 * kappa)
    x = (1 - b) / (1 + b)
    c = kappa * x + d * np.log(1 - x ** 2)
    w = np.empty(n_samples * len(mu), dtype=np.float32)
    todo = np.arange(len(w))
    while len(todo):
        z = np.random.beta(d / 2, d / 2, len(todo))
        proposal = (1 - (1 + b) * z) / (1 - (1 - b) * z)
        log_u = np.log(np.random.uniform(size=len(todo)))
        accept = kappa * proposal + d * np.log(1 - x * proposal) - c >= log_u
        w[todo[accept]] = proposal[accept]
        todo = todo[~accept]
    w = torch.from_numpy(w).to(mu.device).view(n_samples, -1, 1)
    v = torch.randn(n_samples, *mu.shape, device=mu.device)
    v = v - (v * mu).sum(dim=-1, keepdim=True) * mu
    v = v / v.norm(dim=-1, keepdim=True)
    return (w * mu + (1 - w ** 2).sqrt() * v).mean(dim=0)


class MorphVAE(nn.Module):
    """
    MorphVAE graph encoder. The defaults are the authors' best model.

    Parameters
    ----------
    latent_dim : int, optional
        Dimension of the latent space, which is also the embedding
        dimension. Default is 32.
    hidden_dim : int, optional
        Dimension of the coordinate embedding and the LSTM states. Default
        is 32.
    n_layers : int, optional
        LSTM layers of the encoder and the decoder. Default is 2.
    kappa : float, optional
        Concentration of the von Mises-Fisher distribution. Default is 500.
    dropout : float, optional
        Default is 0.1.
    walk_length : int, optional
        Number of nodes after which a walk is truncated. Default is 32.
    n_walks : int, optional
        Largest number of walks used per tree. The paper draws this many
        with replacement; here every walk is used once, since max-pooling
        ignores repeats. Default is 256.
    unit : float, optional
        Microns per coordinate unit of the model; the paper works in units
        of 100 microns. Default is 100.
    """

    def __init__(
        self,
        latent_dim=32,
        hidden_dim=32,
        n_layers=2,
        kappa=500.0,
        dropout=0.1,
        walk_length=32,
        n_walks=256,
        unit=100.0,
    ):
        super().__init__()
        self.config = {
            "latent_dim": latent_dim,
            "hidden_dim": hidden_dim,
            "n_layers": n_layers,
            "kappa": kappa,
            "dropout": dropout,
            "walk_length": walk_length,
            "n_walks": n_walks,
            "unit": unit,
        }
        self.embed_dim = latent_dim
        self.kappa = kappa
        self.walk_length = walk_length
        self.n_walks = n_walks
        self.unit = unit

        self.drop = nn.Dropout(dropout)
        self.enc_embed = nn.Linear(3, hidden_dim)
        self.enc_rnn = nn.LSTM(hidden_dim, hidden_dim, n_layers, dropout=dropout, batch_first=True)
        self.to_latent = nn.Linear(2 * n_layers * hidden_dim, latent_dim)
        self.from_latent = nn.Linear(latent_dim, 2 * n_layers * hidden_dim)
        self.dec_embed = nn.Linear(3, hidden_dim)
        self.dec_rnn = nn.LSTM(hidden_dim, hidden_dim, n_layers, dropout=dropout, batch_first=True)
        self.dec_out = nn.Linear(hidden_dim, 3)
        for p in self.parameters():
            if p.ndim >= 2:
                nn.init.xavier_uniform_(p)
            else:
                nn.init.zeros_(p)

    def collate(self, tree_samples):
        """
        Parameters
        ----------
        tree_samples : List[TreeSample]

        Returns
        -------
        trg : torch.Tensor
            Shape (W, L, 3) zero-padded walks of all trees, root first.
        src : torch.Tensor
            Shape (W, L, 3) the same walks, tip first.
        mask : torch.Tensor
            Shape (W, L) bool, True at padding.
        tree_idxs : torch.Tensor
            Shape (W,) index of the tree each walk belongs to.
        """
        paths, tree_idxs = [], []
        for i, tree_sample in enumerate(tree_samples):
            paths_i = walks(tree_sample, self.walk_length)
            if len(paths_i) > self.n_walks:
                paths_i = random.sample(paths_i, self.n_walks)
            paths.extend(p / self.unit for p in paths_i)
            tree_idxs.extend([i] * len(paths_i))
        device = self.to_latent.weight.device
        trg, mask = collate_curves(paths, device=device)
        src, _ = collate_curves([p[::-1] for p in paths], device=device)
        return trg, src, mask, torch.tensor(tree_idxs, device=device)

    def encode(self, src, mask):
        """
        Parameters
        ----------
        src, mask : torch.Tensor
            Batch from ``collate``.

        Returns
        -------
        torch.Tensor
            Shape (W, latent_dim) latent of each walk: a sample around its
            mean direction when training, the mean direction otherwise, so
            that embeddings are deterministic at inference.
        """
        lengths = (~mask).sum(dim=1).cpu()
        x = pack_padded_sequence(
            self.drop(self.enc_embed(src)), lengths, batch_first=True, enforce_sorted=False
        )
        _, (hidden, cell) = self.enc_rnn(x)
        states = torch.cat([hidden, cell]).permute(1, 0, 2).reshape(len(src), -1)
        mu = self.to_latent(states)
        mu = mu / mu.norm(dim=1, keepdim=True)
        return sample_vmf(mu, self.kappa) if self.training else mu

    def decode(self, z, trg, teacher_forcing):
        """
        Parameters
        ----------
        z : torch.Tensor
            Shape (W, latent_dim).
        trg : torch.Tensor
            Shape (W, L, 3) walks to reconstruct; the root starts the
            decoding.
        teacher_forcing : float
            Probability that a step continues from the true rather than the
            predicted previous node.

        Returns
        -------
        torch.Tensor
            Shape (W, L - 1, 3) predicted nodes after the root.
        """
        W, n_layers = len(z), self.dec_rnn.num_layers
        # Layout of the decoder states in the authors' code
        states = self.from_latent(z).reshape(W, -1, 2)
        hidden, cell = (
            states[:, :, i].reshape(W, -1, n_layers).permute(2, 0, 1).contiguous()
            for i in range(2)
        )
        node, outputs = trg[:, 0], []
        for t in range(1, trg.shape[1]):
            out, (hidden, cell) = self.dec_rnn(
                self.drop(self.dec_embed(node))[:, None], (hidden, cell)
            )
            outputs.append(self.dec_out(out[:, 0]))
            node = trg[:, t] if random.random() < teacher_forcing else outputs[-1]
        return torch.stack(outputs, dim=1)

    def reconstruction_loss(self, tree_samples, teacher_forcing=0.5):
        """
        Pretraining loss: squared error of the reconstructed walks, summed
        over the batch as in the authors' code. The KL term is constant for
        a fixed concentration.

        Parameters
        ----------
        tree_samples : List[TreeSample]
        teacher_forcing : float, optional
            Default is 0.5.

        Returns
        -------
        torch.Tensor
            Scalar loss.
        """
        trg, src, mask, _ = self.collate(tree_samples)
        pred = self.decode(self.encode(src, mask), trg, teacher_forcing)
        return ((pred - trg[:, 1:]) ** 2)[~mask[:, 1:]].sum() / 3

    @torch._dynamo.disable
    def forward(self, tree_samples):
        """
        Parameters
        ----------
        tree_samples : List[TreeSample]
            Rooted subgraphs from ``arborist.data.datasets``, built by
            ``build_tree_sample``.

        Returns
        -------
        torch.Tensor
            Shape (B, latent_dim).
        """
        with torch.amp.autocast("cuda", enabled=False):
            _, src, mask, tree_idxs = self.collate(tree_samples)
            z = self.encode(src, mask)
            pooled = z.new_zeros(len(tree_samples), z.shape[1])
            idxs = tree_idxs[:, None].expand_as(z)
            return pooled.scatter_reduce(0, idxs, z, "amax", include_self=False)

    def save(self, path):
        torch.save({"config": self.config, "state_dict": self.state_dict()}, path)

    @classmethod
    def load(cls, path, map_location=None):
        ckpt = torch.load(path, map_location=map_location, weights_only=True)
        model = cls(**ckpt["config"])
        model.load_state_dict(ckpt["state_dict"])
        return model
