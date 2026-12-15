"""
Created on Thu December 3 2026

@author: Anna Grim
@email: anna.grim@alleninstitute.org

GraphDINO encoder (Weis et al., 2023, TMLR, arXiv:2112.12482): a
transformer over the nodes of a spatially-embedded graph with Laplacian
positional encodings and AC-Attention, which adds the adjacency matrix to
the attention logits. It has the same interface as the other graph
encoders (a TreeSample batch in, one vector per TreeSample out), and can be
trained with a task head or pretrained with ``pretrain.pretrain``.

The architecture and the parameter names follow the authors' code
(github.com/marissaweis/ssl_neuron).
"""

import numpy as np
import torch
import torch.nn as nn

from arborist_experiments.baselines.graphdino.graph import (
    collate_graphs,
    subsample,
    tree_graph,
)


class ACAttention(nn.Module):
    """
    Adjacency-conditioned attention: softmax(lambda * QK^T / sqrt(d) +
    gamma * A) V, with lambda and gamma predicted per node so each node
    balances global attention against its graph neighbors. Every head works
    in the full token dimension.

    Parameters
    ----------
    d_token : int
        Token dimension.
    n_heads : int
        Number of attention heads.
    """

    def __init__(self, d_token, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.qkv_projection = nn.Linear(d_token, 3 * n_heads * d_token, bias=False)
        self.proj = nn.Linear(n_heads * d_token, d_token)
        self.predict_gamma = nn.Linear(d_token, 2)
        # lambda and gamma start close to 1
        nn.init.uniform_(self.predict_gamma.weight, 0.0, 0.01)

    def forward(self, x, adj, pad_mask):
        """
        Parameters
        ----------
        x : torch.Tensor
            Shape (B, T, d_token).
        adj : torch.Tensor
            Shape (B, T, T) adjacency matrices.
        pad_mask : torch.Tensor
            Shape (B, T) bool, True at padded tokens.

        Returns
        -------
        torch.Tensor
            Shape (B, T, d_token).
        """
        B, T, D = x.shape
        q, k, v = self.qkv_projection(x).view(B, T, 3, self.n_heads, D).permute(2, 0, 3, 1, 4)
        lam, gamma = self.predict_gamma(x).exp().unbind(dim=-1)
        logits = q @ k.transpose(-1, -2) * D ** -0.5
        logits = lam[:, None, :, None] * logits + gamma[:, None, :, None] * adj[:, None]
        logits = logits.masked_fill(pad_mask[:, None, None, :], float("-inf"))
        out = (logits.softmax(dim=-1) @ v).transpose(1, 2).reshape(B, T, -1)
        return self.proj(out)


class Block(nn.Module):
    """Transformer block with AC-Attention."""

    def __init__(self, d_token, d_ff, n_heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_token)
        self.attn = ACAttention(d_token, n_heads)
        self.norm2 = nn.LayerNorm(d_token)
        self.mlp = nn.Sequential(nn.Linear(d_token, d_ff), nn.GELU(), nn.Linear(d_ff, d_token))

    def forward(self, x, adj, pad_mask):
        # Unlike a pre-norm block, the authors' code normalizes the residual
        # stream itself rather than only the input of each branch
        x = self.norm1(x)
        x = x + self.attn(x, adj, pad_mask)
        x = self.norm2(x)
        return x + self.mlp(x)


class GraphDINO(nn.Module):
    """
    GraphDINO graph encoder. The defaults are the configuration of the
    authors' released checkpoint.

    Parameters
    ----------
    d_token : int, optional
        Token dimension, which is also the embedding dimension. Default is
        32.
    d_ff : int, optional
        Hidden dimension of the transformer MLPs. Default is 64.
    n_heads : int, optional
        Attention heads. Default is 8.
    n_layers : int, optional
        Transformer blocks. Default is 7.
    pe_dim : int, optional
        Number of Laplacian eigenvectors in the positional encoding.
        Default is 32.
    n_nodes : int, optional
        Number of nodes each graph is subsampled to. Default is 200.
    """

    def __init__(self, d_token=32, d_ff=64, n_heads=8, n_layers=7, pe_dim=32, n_nodes=200):
        super().__init__()
        self.config = {
            "d_token": d_token,
            "d_ff": d_ff,
            "n_heads": n_heads,
            "n_layers": n_layers,
            "pe_dim": pe_dim,
            "n_nodes": n_nodes,
        }
        self.embed_dim = d_token
        self.pe_dim = pe_dim
        self.n_nodes = n_nodes
        self.rng = np.random.default_rng()

        self.to_node_embedding = nn.Sequential(
            nn.Linear(3, 2 * d_token), nn.ReLU(), nn.Linear(2 * d_token, d_token)
        )
        self.to_pos_embedding = nn.Linear(pe_dim, d_token)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_token))
        self.cls_pos_embedding = nn.Parameter(torch.randn(1, 1, d_token))
        self.blocks = nn.ModuleList(Block(d_token, d_ff, n_heads) for _ in range(n_layers))
        self.mlp_head = nn.Sequential(nn.LayerNorm(d_token), nn.Linear(d_token, d_token))

    def encode(self, xyz, pe, adj, pad_mask):
        """
        Parameters
        ----------
        xyz, pe, adj, pad_mask : torch.Tensor
            Batch from ``graph.collate_graphs``, on this module's device.

        Returns
        -------
        torch.Tensor
            Shape (B, d_token).
        """
        with torch.amp.autocast("cuda", enabled=False):
            x = self.to_node_embedding(xyz) + self.to_pos_embedding(pe)
            cls_token = (self.cls_token + self.cls_pos_embedding).expand(len(x), -1, -1)
            x = torch.cat([cls_token, x], dim=1)
            for block in self.blocks:
                x = block(x, adj, pad_mask)
            return self.mlp_head(x[:, 0])

    def encode_graphs(self, graphs):
        """
        Parameters
        ----------
        graphs : List[Tuple[numpy.ndarray, numpy.ndarray]]
            (xyz, parents) pairs, see ``graph.tree_graph``.

        Returns
        -------
        torch.Tensor
            Shape (B, d_token), on this module's device.
        """
        # The eigendecomposition of the positional encoding is faster on the CPU
        inputs = collate_graphs(graphs, self.pe_dim)
        return self.encode(*(t.to(self.cls_token.device) for t in inputs))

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
            Shape (B, d_token).
        """
        graphs = []
        for tree_sample in tree_samples:
            # A fixed seed per graph makes the embeddings deterministic at
            # inference, whatever else is in the batch
            rng = self.rng if self.training else np.random.default_rng(0)
            graphs.append(subsample(*tree_graph(tree_sample), self.n_nodes, rng))
        return self.encode_graphs(graphs)

    def save(self, path):
        torch.save({"config": self.config, "state_dict": self.state_dict()}, path)

    @classmethod
    def load(cls, path, map_location=None):
        ckpt = torch.load(path, map_location=map_location, weights_only=True)
        model = cls(**ckpt["config"])
        model.load_state_dict(ckpt["state_dict"])
        return model
