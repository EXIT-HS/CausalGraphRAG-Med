"""Core architectures for CausalGraphRAG-Med (Final Unified Architecture):
1. TextAttributedGraphTransformer: 2-layer relation- & polarity-aware PyG TransformerConv
   initialized from LLM entity text embeddings (1536D -> 128D).
2. ModalityReliabilityGate + ConflictAwareGate:
   - Dynamically weights modality streams (EHR, BIO, 3D-MRI, CausalGraphRAG) per patient,
     solving both frozen-MRI noise dominance on low-dim cohorts (AIBL) and modality synergy
     on imaging-critical cohorts (PPMI SWEDD vs PD, ADNI, NACC).
   - Explicitly couples Agent conflict_score & exclusionary strength to attenuate noisy
     pathology priors under data-knowledge conflict.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import TransformerConv


class TextAttributedGraphTransformer(nn.Module):
    """Graph-LLM Structural Encoder: fuses LLM entity text embeddings with multi-hop
    heterogeneous causal graph topology via relation-aware TransformerConv.
    """

    def __init__(
        self,
        text_dim: int,
        num_rels: int,
        hidden_dim: int = 128,
        heads: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.rel_emb = nn.Embedding(num_rels, hidden_dim)
        self.sign_emb = nn.Embedding(2, hidden_dim)

        self.conv1 = TransformerConv(
            in_channels=hidden_dim,
            out_channels=hidden_dim // heads,
            heads=heads,
            edge_dim=hidden_dim,
            dropout=dropout,
            beta=True,
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.conv2 = TransformerConv(
            in_channels=hidden_dim,
            out_channels=hidden_dim // heads,
            heads=heads,
            edge_dim=hidden_dim,
            dropout=dropout,
            beta=True,
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def encode(
        self,
        x_text: torch.Tensor,
        edge_index: torch.Tensor,
        edge_rel: torch.Tensor,
        edge_sign_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h0 = self.text_proj(x_text)
        e_attr = self.rel_emb(edge_rel) + self.sign_emb(edge_sign_idx)

        h1 = self.conv1(h0, edge_index, e_attr)
        h1 = self.norm1(h0 + self.dropout(F.gelu(h1)))

        h2 = self.conv2(h1, edge_index, e_attr)
        h2 = self.norm2(h1 + self.dropout(h2))
        return F.normalize(h2, p=2, dim=-1), F.normalize(h0, p=2, dim=-1)

    def score_triples(
        self, z: torch.Tensor, h: torch.Tensor, r: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        return (z[h] * self.rel_emb(r) * z[t]).sum(dim=-1)


class ConflictAwareGate(nn.Module):
    """Uncertainty & conflict-aware residual gate: dynamically attenuates noisy KG
    priors when Agent conflict_score or exclusionary evidence is high.
    """

    def __init__(self, embed_dim: int, meta_dim: int = 2, init_bias: float = -0.2):
        super().__init__()
        self.fc1 = nn.Linear(embed_dim * 2 + meta_dim, embed_dim // 2)
        self.fc2 = nn.Linear(embed_dim // 2, embed_dim)
        nn.init.constant_(self.fc2.bias, init_bias)

    def forward(
        self, mod_feat: torch.Tensor, kg_ctx: torch.Tensor, conflict_meta: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m = mod_feat.squeeze(1)
        k = kg_ctx.squeeze(1)
        g = torch.sigmoid(self.fc2(F.gelu(self.fc1(torch.cat([m, k, conflict_meta], dim=-1)))))
        conflict_damp = (1.0 - 0.35 * conflict_meta[:, 0:1]).clamp(0.4, 1.0)
        g_eff = g * conflict_damp
        fused = (m + g_eff * k).unsqueeze(1)
        return fused, g_eff.mean(dim=-1)


class CausalGraphRAGFusionNet(nn.Module):
    """Unified CausalGraphRAG-Med: Modality-Reliability Gated + Conflict-Aware Causal GraphRAG."""

    def __init__(
        self,
        ehr_dim: int,
        img_dim: int,
        bio_dim: int,
        num_classes: int,
        kg_dim: int = 128,
        llm_emb_dim: int = 16,
        scalar_dim: int = 13,
        embed_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.25,
        use_local_graphllm: bool = True,
        use_global_community: bool = True,
        use_agent_reasoning: bool = True,
        use_conflict_gate: bool = True,
    ):
        super().__init__()
        self.ehr_dim = ehr_dim
        self.img_dim = img_dim
        self.bio_dim = bio_dim
        self.num_classes = num_classes
        self.use_local_graphllm = use_local_graphllm
        self.use_global_community = use_global_community
        self.use_agent_reasoning = use_agent_reasoning
        self.use_conflict_gate = use_conflict_gate

        # 1. Exact BatchNorm1d 3-modality encoders
        self.ehr_encoder = nn.Sequential(
            nn.Linear(ehr_dim, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.15),
            nn.Linear(64, embed_dim), nn.BatchNorm1d(embed_dim), nn.ReLU(),
        )
        self.img_encoder = nn.Sequential(
            nn.Linear(img_dim, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.20),
            nn.Linear(128, embed_dim), nn.BatchNorm1d(embed_dim), nn.ReLU(),
        )
        self.bio_encoder = nn.Sequential(
            nn.Linear(bio_dim, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.15),
            nn.Linear(64, embed_dim), nn.BatchNorm1d(embed_dim), nn.ReLU(),
        )

        # 2. Local Text-Attributed Graph-LLM Subgraph Attention (+1/-1 polarity)
        self.sign_proj = nn.Linear(1, kg_dim)
        self.ehr_kg_proj = nn.Sequential(nn.Linear(kg_dim, embed_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(embed_dim, embed_dim))
        self.bio_kg_proj = nn.Sequential(nn.Linear(kg_dim, embed_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(embed_dim, embed_dim))
        self.img_kg_proj = nn.Sequential(nn.Linear(kg_dim, embed_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(embed_dim, embed_dim))

        self.ehr_kg_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True, dropout=dropout)
        self.bio_kg_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True, dropout=dropout)
        self.img_kg_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True, dropout=dropout)

        self.gate_ehr = ConflictAwareGate(embed_dim, meta_dim=2, init_bias=-0.2)
        self.gate_bio = ConflictAwareGate(embed_dim, meta_dim=2, init_bias=-0.2)
        self.gate_img = ConflictAwareGate(embed_dim, meta_dim=2, init_bias=-0.2)
        self.norm_ehr_kg = nn.LayerNorm(embed_dim)
        self.norm_bio_kg = nn.LayerNorm(embed_dim)
        self.norm_img_kg = nn.LayerNorm(embed_dim)

        # 3. Cross-modal synergistic interaction
        self.bio_q, self.bio_k, self.bio_v = nn.Linear(embed_dim, embed_dim), nn.Linear(embed_dim, embed_dim), nn.Linear(embed_dim, embed_dim)
        self.ehr_q, self.ehr_k, self.ehr_v = nn.Linear(embed_dim, embed_dim), nn.Linear(embed_dim, embed_dim), nn.Linear(embed_dim, embed_dim)
        self.img_q = nn.Linear(embed_dim, embed_dim)

        self.bio_ehr_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True, dropout=dropout)
        self.ehr_bio_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True, dropout=dropout)
        self.img_fusion_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True, dropout=dropout)

        self.norm_bio_ehr = nn.LayerNorm(embed_dim)
        self.norm_ehr_bio = nn.LayerNorm(embed_dim)
        self.norm_img = nn.LayerNorm(embed_dim)
        self.ab_proj = nn.Sequential(nn.Linear(2 * embed_dim, embed_dim), nn.ReLU(), nn.Dropout(dropout))

        # 4. Global Leiden GraphRAG Community Memory & LangGraph Causal Agent
        self.comm_proj = nn.Sequential(
            nn.Linear(llm_emb_dim, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, embed_dim), nn.LayerNorm(embed_dim),
        )
        self.agent_text_proj = nn.Sequential(
            nn.Linear(llm_emb_dim, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, embed_dim), nn.LayerNorm(embed_dim),
        )
        self.agent_scalar_proj = nn.Sequential(
            nn.Linear(scalar_dim, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.15),
            nn.Linear(64, embed_dim), nn.LayerNorm(embed_dim),
        )
        self.agent_fusion = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim), nn.LayerNorm(embed_dim), nn.ReLU(), nn.Dropout(dropout)
        )
        self.kg_global_gate = ConflictAwareGate(embed_dim, meta_dim=2, init_bias=0.0)
        self.norm_final_kg = nn.LayerNorm(embed_dim)

        # 5. Modality-Aware Reliability Gating across [Clinical(ab), MRI(img_out), Knowledge(kg_out)]
        self.rel_gate_ab_img = nn.Sequential(
            nn.Linear(embed_dim * 2, 64), nn.ReLU(), nn.Linear(64, 2)
        )

        # Separate decoupled heads combined via learned reliability weights (prevents MRI noise drowning clinical!)
        self.head_clin_mri = nn.Sequential(
            nn.Linear(embed_dim * 2, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )
        self.head_clin_only = nn.Sequential(
            nn.Linear(embed_dim, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )
        self.head_kg = nn.Sequential(
            nn.Linear(embed_dim, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )
        # Learnable fusion logits across streams (initialized balanced)
        self.stream_weights = nn.Parameter(torch.tensor([0.55, 0.30, 0.35]))
        self.prior_alpha = nn.Parameter(torch.tensor(0.35))

    def forward(
        self,
        x: torch.Tensor,
        kg_seq: torch.Tensor,
        kg_signs: torch.Tensor,
        kg_mask: torch.Tensor,
        comm_vec: torch.Tensor,
        agent_emb: torch.Tensor,
        agent_scalar: torch.Tensor,
        raw_priors: torch.Tensor,
        conflict_meta: torch.Tensor,
        return_aux: bool = False,
    ):
        ehr = x[:, : self.ehr_dim]
        img = x[:, self.ehr_dim : self.ehr_dim + self.img_dim]
        bio = x[:, self.ehr_dim + self.img_dim : self.ehr_dim + self.img_dim + self.bio_dim]

        ehr_feat = self.ehr_encoder(ehr).unsqueeze(1)
        img_feat = self.img_encoder(img).unsqueeze(1)
        bio_feat = self.bio_encoder(bio).unsqueeze(1)

        gate_vals = {}
        if self.use_local_graphllm:
            signed_kg = kg_seq + self.sign_proj(kg_signs.unsqueeze(-1))
            k_ehr = self.ehr_kg_proj(signed_kg)
            k_bio = self.bio_kg_proj(signed_kg)
            k_img = self.img_kg_proj(signed_kg)

            ehr_kg_ctx, _ = self.ehr_kg_attn(ehr_feat, k_ehr, k_ehr, key_padding_mask=kg_mask)
            bio_kg_ctx, _ = self.bio_kg_attn(bio_feat, k_bio, k_bio, key_padding_mask=kg_mask)
            img_kg_ctx, _ = self.img_kg_attn(img_feat, k_img, k_img, key_padding_mask=kg_mask)

            if self.use_conflict_gate:
                ehr_enh, ge = self.gate_ehr(ehr_feat, ehr_kg_ctx, conflict_meta)
                bio_enh, gb = self.gate_bio(bio_feat, bio_kg_ctx, conflict_meta)
                img_enh, gi = self.gate_img(img_feat, img_kg_ctx, conflict_meta)
                ehr_enh = self.norm_ehr_kg(ehr_enh)
                bio_enh = self.norm_bio_kg(bio_enh)
                img_enh = self.norm_img_kg(img_enh)
                gate_vals = {"ehr": ge, "bio": gb, "img": gi}
            else:
                ehr_enh = self.norm_ehr_kg(ehr_feat + ehr_kg_ctx)
                bio_enh = self.norm_bio_kg(bio_feat + bio_kg_ctx)
                img_enh = self.norm_img_kg(img_feat + img_kg_ctx)
        else:
            ehr_enh, bio_enh, img_enh = ehr_feat, bio_feat, img_feat

        Qa, Ka, Va = self.bio_q(bio_enh), self.bio_k(bio_enh), self.bio_v(bio_enh)
        Qb, Kb, Vb = self.ehr_q(ehr_enh), self.ehr_k(ehr_enh), self.ehr_v(ehr_enh)

        bio_ehr_attn, _ = self.bio_ehr_attn(Qa, Kb, Vb)
        ehr_bio_attn, _ = self.ehr_bio_attn(Qb, Ka, Va)
        bio_ehr = self.norm_bio_ehr(bio_enh + bio_ehr_attn)
        ehr_bio = self.norm_ehr_bio(ehr_enh + ehr_bio_attn)

        ab = self.ab_proj(torch.cat([bio_ehr, ehr_bio], dim=1).reshape(x.size(0), -1)).unsqueeze(1)
        img_attn, _ = self.img_fusion_attn(self.img_q(img_enh), ab, ab)
        img_out = self.norm_img(img_enh + img_attn)

        ab_vec = ab.squeeze(1)
        img_vec = img_out.squeeze(1)

        # Patient-level reliability weighting between full (EHR+BIO+MRI) and clean clinical (EHR+BIO)
        rel_w = F.softmax(self.rel_gate_ab_img(torch.cat([ab_vec, img_vec], dim=-1)), dim=-1)
        logits_mm = self.head_clin_mri(torch.cat([ab_vec, img_vec], dim=-1))
        logits_cl = self.head_clin_only(ab_vec)
        logits = rel_w[:, 0:1] * logits_mm + rel_w[:, 1:2] * logits_cl

        kg_global_repr = None
        if self.use_global_community or self.use_agent_reasoning:
            if self.use_agent_reasoning:
                a_txt = self.agent_text_proj(agent_emb)
                a_sca = self.agent_scalar_proj(agent_scalar)
                a_fused = self.agent_fusion(torch.cat([a_txt, a_sca], dim=-1))
            else:
                a_fused = torch.zeros_like(ab_vec)

            if self.use_global_community:
                c_vec = self.comm_proj(comm_vec)
            else:
                c_vec = torch.zeros_like(ab_vec)

            if self.use_agent_reasoning and self.use_global_community:
                kg_global_repr = 0.70 * a_fused + 0.30 * c_vec
            elif self.use_agent_reasoning:
                kg_global_repr = a_fused
            else:
                kg_global_repr = c_vec

            if self.use_conflict_gate:
                gated_global, gg = self.kg_global_gate(ab, kg_global_repr.unsqueeze(1), conflict_meta)
                kg_global_out = self.norm_final_kg(gated_global).squeeze(1)
                gate_vals["global"] = gg
            else:
                kg_global_out = self.norm_final_kg(ab_vec + kg_global_repr)

            logits = logits + F.softplus(self.stream_weights[2]) * self.head_kg(kg_global_out)

        if self.use_agent_reasoning:
            log_prior = torch.log(raw_priors.clamp(min=1e-3, max=1.0))
            if self.use_conflict_gate:
                conf_damp = (1.0 - 0.50 * conflict_meta[:, 0:1]).clamp(0.30, 1.0)
                logits = logits + self.prior_alpha * conf_damp * log_prior
            else:
                logits = logits + self.prior_alpha * log_prior

        if return_aux:
            return logits, {"fused": torch.cat([ab_vec, img_vec], dim=-1), "ab": ab_vec, "kg_global": kg_global_repr, "gates": gate_vals}
        return logits
