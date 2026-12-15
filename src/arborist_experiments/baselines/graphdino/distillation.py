"""
Created on Thu December 3 2026

@author: Anna Grim
@email: anna.grim@alleninstitute.org

Self-distillation objective of GraphDINO pretraining (Weis et al., 2023,
TMLR): two augmented views of each graph go through a student and a
teacher that is a moving average of the student, and the student is trained
to match the teacher's centered and sharpened output distribution. The
training loop is in ``pretrain``.

Values the paper does not give (student temperature, teacher and center
momentum, projection head) are those of the authors' code
(github.com/marissaweis/ssl_neuron).
"""

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F


class DINOLoss(nn.Module):
    """
    Cross-entropy between the teacher's centered, sharpened distribution of
    one view and the student's distribution of the other view.

    Parameters
    ----------
    out_dim : int
        Dimension of the projection head outputs.
    teacher_temp : float, optional
        Default is 0.06.
    student_temp : float, optional
        Default is 0.9.
    center_momentum : float, optional
        Momentum of the moving average of teacher outputs. Default is 0.9.
    """

    def __init__(self, out_dim, teacher_temp=0.06, student_temp=0.9, center_momentum=0.9):
        super().__init__()
        self.teacher_temp = teacher_temp
        self.student_temp = student_temp
        self.center_momentum = center_momentum
        self.register_buffer("center", torch.zeros(1, out_dim))

    def forward(self, student_out, teacher_out):
        """
        Parameters
        ----------
        student_out : Tuple[torch.Tensor, torch.Tensor]
            Student outputs of the two views, each of shape (B, out_dim).
        teacher_out : Tuple[torch.Tensor, torch.Tensor]
            Teacher outputs of the same two views.

        Returns
        -------
        torch.Tensor
            Scalar loss.
        """
        log_p = [F.log_softmax(s / self.student_temp, dim=-1) for s in student_out]
        q = [F.softmax((t - self.center) / self.teacher_temp, dim=-1) for t in teacher_out]
        loss = -((q[0] * log_p[1]).sum(dim=-1).mean() + (q[1] * log_p[0]).sum(dim=-1).mean()) / 2
        batch_center = torch.cat(list(teacher_out)).mean(dim=0, keepdim=True)
        self.center.lerp_(batch_center, 1 - self.center_momentum)
        return loss


def projection_head(in_dim, hidden_dim, out_dim):
    """MLP that maps an embedding to the logits the DINO loss compares."""
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.GELU(),
        nn.LayerNorm(hidden_dim),
        nn.Linear(hidden_dim, out_dim),
    )


class GraphDINOPretrainer(nn.Module):
    """
    Student-teacher wrapper that computes the DINO loss of two batches of
    views. Only the student receives gradients; call ``update_teacher``
    after every optimizer step. ``student`` is the pretrained encoder.

    Parameters
    ----------
    encoder : GraphDINO
        Encoder to pretrain; becomes the student.
    out_dim : int, optional
        Dimension of the projection head outputs. Default is 1000.
    head_dim : int, optional
        Hidden dimension of the projection head. Default is 128.
    teacher_momentum : float, optional
        Fraction of the teacher that ``update_teacher`` keeps. Default is
        0.999.
    **loss_kwargs
        Forwarded to ``DINOLoss``.
    """

    def __init__(self, encoder, out_dim=1000, head_dim=128, teacher_momentum=0.999, **loss_kwargs):
        super().__init__()
        self.student = encoder
        self.student_head = projection_head(encoder.embed_dim, head_dim, out_dim)
        self.teacher = copy.deepcopy(self.student).requires_grad_(False)
        self.teacher_head = copy.deepcopy(self.student_head).requires_grad_(False)
        self.teacher_momentum = teacher_momentum
        self.loss = DINOLoss(out_dim, **loss_kwargs)

    def forward(self, xyz, pe, adj, pad_mask):
        """
        Parameters
        ----------
        xyz, pe, adj, pad_mask : torch.Tensor
            Batch from ``graph.collate_graphs`` of two augmented views of
            the same B graphs, see ``GraphAugmentations``: the first views
            of all graphs followed by their second views.

        Returns
        -------
        torch.Tensor
            Scalar DINO loss.
        """
        inputs = [t.to(self.loss.center.device) for t in (xyz, pe, adj, pad_mask)]
        student_out = self.student_head(self.student.encode(*inputs)).chunk(2)
        with torch.no_grad():
            teacher_out = self.teacher_head(self.teacher.encode(*inputs)).chunk(2)
        return self.loss(student_out, teacher_out)

    @torch.no_grad()
    def update_teacher(self):
        """Moves the teacher towards the student."""
        pairs = ((self.student, self.teacher), (self.student_head, self.teacher_head))
        for student, teacher in pairs:
            for p_s, p_t in zip(student.parameters(), teacher.parameters()):
                p_t.lerp_(p_s, 1 - self.teacher_momentum)
