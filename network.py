"""The trained network's structure, copied from train_fashion_set_transformer_v6.py.
Running it needs no training code and no data files. Do not edit: outapes_model.pt must match it."""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore", message=".*enable_nested_tensor.*")
MATCH_FIELDS = ("class_name", "fit", "pattern", "color_name")


@dataclass(frozen=True)
class AttrSpec:
    color_col: int
    fit_col: int
    size_col: int
    color_vocab: int
    fit_vocab: int
    size_vocab: int
    n_roles: int


def build_attr_spec(meta: Mapping[str, Any]) -> AttrSpec:
    names = list(meta["outfit_categorical_names"])
    for required in ("color_name", "fit", "size"):
        if required not in names:
            raise RuntimeError(f"Frozen preprocessing missing outfit field {required!r}")
    return AttrSpec(
        color_col=names.index("color_name"),
        fit_col=names.index("fit"),
        size_col=names.index("size"),
        color_vocab=len(meta["outfit_vocabs"]["color_name"]),
        fit_vocab=len(meta["outfit_vocabs"]["fit"]),
        size_vocab=len(meta["outfit_vocabs"]["size"]),
        n_roles=len(meta["roles"]),
    )


class NumericFeatureTokenizer(nn.Module):
    def __init__(self, n_features: int, d_model: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_features, d_model))
        self.bias = nn.Parameter(torch.empty(n_features, d_model))
        nn.init.normal_(self.weight, std=0.02)
        nn.init.normal_(self.bias, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)


class OffsetCategoricalEmbedding(nn.Module):
    def __init__(self, vocab_sizes: Sequence[int], d_model: int):
        super().__init__()
        self.vocab_sizes = [int(x) for x in vocab_sizes]
        offsets = [0]
        for s in self.vocab_sizes[:-1]:
            offsets.append(offsets[-1] + s)
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.long), persistent=True)
        self.embedding = nn.Embedding(sum(self.vocab_sizes), d_model)
        nn.init.normal_(self.embedding.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != len(self.vocab_sizes):
            raise RuntimeError(f"categorical width {x.shape[-1]} != expected {len(self.vocab_sizes)}")
        return self.embedding(x.long() + self.offsets)


class ProfileTransformerEncoder(nn.Module):
    def __init__(
        self,
        n_numeric: int,
        profile_vocab_sizes: Sequence[int],
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_ff: int,
        dropout: float,
    ):
        super().__init__()
        self.num_tok = NumericFeatureTokenizer(n_numeric, d_model)
        self.cat_tok = OffsetCategoricalEmbedding(profile_vocab_sizes, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.type_embed = nn.Parameter(torch.zeros(1, 2, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, norm=nn.LayerNorm(d_model))
        self.out_norm = nn.LayerNorm(d_model)
        nn.init.normal_(self.cls, std=0.02)
        nn.init.normal_(self.type_embed, std=0.02)

    def forward(self, numeric: torch.Tensor, categorical: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        nt = self.num_tok(numeric) + self.type_embed[:, 0:1]
        ct = self.cat_tok(categorical) + self.type_embed[:, 1:2]
        cls = self.cls.expand(numeric.shape[0], -1, -1)
        memory = self.encoder(torch.cat([cls, nt, ct], dim=1))
        memory = self.out_norm(memory)
        return memory, memory[:, 0]


class OutfitAttributeTransformer(nn.Module):
    def __init__(
        self,
        outfit_vocab_sizes: Sequence[int],
        n_roles: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_ff: int,
        dropout: float,
        hidden_col: Optional[int] = None,
    ):
        super().__init__()
        self.hidden_col = hidden_col
        self.n_roles = int(n_roles)
        self.cat_embed = OffsetCategoricalEmbedding(outfit_vocab_sizes, d_model)
        self.role_embed = nn.Embedding(n_roles, d_model)
        self.present_embed = nn.Embedding(2, d_model)
        self.lab_mlp = nn.Sequential(
            nn.Linear(3, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.missing_image = nn.Parameter(torch.zeros(1, d_model))
        self.vision_proj = nn.Linear(d_model, d_model, bias=False)
        self.fusion_gate = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.Sigmoid())
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, norm=nn.LayerNorm(d_model))
        self.out_norm = nn.LayerNorm(d_model)
        nn.init.normal_(self.cls, std=0.02)
        nn.init.normal_(self.missing_image, std=0.02)

    def forward(
        self,
        cat: torch.Tensor,
        lab: torch.Tensor,
        present: torch.Tensor,
        vision_embedding: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        n, r, _ = cat.shape
        if r != self.n_roles:
            raise RuntimeError(f"outfit roles {r} != expected {self.n_roles}")
        # FIX 1. Garment size is a copy of the customer's own size, so it lets the model win
        # retrieval by matching sizes and ignore colour and style. The encoder never sees it.
        if self.hidden_col is not None:
            cat = cat.clone()
            cat[..., self.hidden_col] = 0
        cat_parts = self.cat_embed(cat).sum(dim=-2)
        role_ids = torch.arange(r, device=cat.device).view(1, r).expand(n, r)
        tok = cat_parts + self.role_embed(role_ids) + self.present_embed(present.long()) + self.lab_mlp(lab)
        p = present.unsqueeze(-1).to(tok.dtype)
        missing_tok = self.role_embed(role_ids) + self.present_embed(torch.zeros_like(present, dtype=torch.long))
        tok = p * tok + (1.0 - p) * missing_tok
        x = torch.cat([self.cls.expand(n, -1, -1), tok], dim=1)
        x = self.encoder(x)
        attr = self.out_norm(x[:, 0])

        if vision_embedding is None:
            vis = self.missing_image.expand(n, -1)
        else:
            if vision_embedding.shape != attr.shape:
                raise RuntimeError(f"vision_embedding shape {vision_embedding.shape} != {attr.shape}")
            vis = self.vision_proj(vision_embedding)
        gate = self.fusion_gate(torch.cat([attr, vis], dim=-1))
        fused = gate * attr + (1.0 - gate) * vis
        return F.normalize(self.out_norm(fused), dim=-1)


class FiveQuerySetDecoder(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_ff: int,
        dropout: float,
        n_queries: int = 5,
    ):
        super().__init__()
        if n_queries != 5:
            raise ValueError("Frozen dataset contract requires exactly five set queries")
        self.queries = nn.Parameter(torch.zeros(1, n_queries, d_model))
        layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=num_layers, norm=nn.LayerNorm(d_model))
        self.proj = nn.Linear(d_model, d_model)
        nn.init.normal_(self.queries, std=0.02)

    def forward(self, memory: torch.Tensor) -> torch.Tensor:
        q = self.queries.expand(memory.shape[0], -1, -1)
        q = self.decoder(tgt=q, memory=memory)
        return F.normalize(self.proj(q), dim=-1)


class QueryTargetAttributeHead(nn.Module):
    """Direct supervision from each profile-conditioned query to real target attributes."""

    def __init__(self, d_model: int, spec: AttrSpec):
        super().__init__()
        r = spec.n_roles
        self.spec = spec
        self.present = nn.Linear(d_model, r)
        self.lab = nn.Linear(d_model, r * 3)
        self.color = nn.Linear(d_model, r * spec.color_vocab)
        self.fit = nn.Linear(d_model, r * spec.fit_vocab)
        self.size = nn.Linear(d_model, r * spec.size_vocab)

    def forward(self, q: torch.Tensor) -> Dict[str, torch.Tensor]:
        # q [B,5,D]
        b, k, _ = q.shape
        r = self.spec.n_roles
        return {
            "present_logits": self.present(q).view(b, k, r),
            "lab": self.lab(q).view(b, k, r, 3),
            "color_logits": self.color(q).view(b, k, r, self.spec.color_vocab),
            "fit_logits": self.fit(q).view(b, k, r, self.spec.fit_vocab),
            "size_logits": self.size(q).view(b, k, r, self.spec.size_vocab),
        }


class OutfitPaletteReconstructionHead(nn.Module):
    """Forces final outfit retrieval embeddings to preserve their real palette."""

    def __init__(self, d_model: int, spec: AttrSpec):
        super().__init__()
        r = spec.n_roles
        self.spec = spec
        self.present = nn.Linear(d_model, r)
        self.lab = nn.Linear(d_model, r * 3)
        self.color = nn.Linear(d_model, r * spec.color_vocab)

    def forward(self, e: torch.Tensor) -> Dict[str, torch.Tensor]:
        # e [...,D]
        shape = e.shape[:-1]
        r = self.spec.n_roles
        return {
            "present_logits": self.present(e).view(*shape, r),
            "lab": self.lab(e).view(*shape, r, 3),
            "color_logits": self.color(e).view(*shape, r, self.spec.color_vocab),
        }


class ProfileAttributeMatch(nn.Module):
    """
    FIX 5. A direct path from the customer to visible garment attributes in the FINAL score.
    For each query slot the profile gives a weight to every (role, colour), (role, garment type),
    (role, fit) and (role, pattern). An outfit's match score is the sum of the weights of what it
    contains. The weights are learned from the data; there are no hand-written rules.
    """

    def __init__(self, d_model: int, cols: Sequence[int], sizes: Sequence[int], n_roles: int):
        super().__init__()
        self.cols, self.sizes, self.n_roles = [int(c) for c in cols], [int(x) for x in sizes], int(n_roles)
        self.per_role = sum(self.sizes)
        self.width = self.per_role * self.n_roles
        self.net = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU(), nn.Linear(d_model, self.width))
        nn.init.zeros_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)

    def forward(self, q: torch.Tensor, profile_vec: torch.Tensor) -> torch.Tensor:
        p = profile_vec[:, None, :].expand(-1, q.shape[1], -1)
        return self.net(torch.cat([q, p], dim=-1))

    def bag(self, cat: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        """[N, roles, fields] -> [N, width] multi-hot of what each outfit contains."""
        n = cat.shape[0]
        out = torch.zeros(n, self.width, device=cat.device)
        base = torch.arange(self.n_roles, device=cat.device) * self.per_role
        off = 0
        for c, k in zip(self.cols, self.sizes):
            out.scatter_(1, base + off + cat[..., c].long(), present.float())
            off += k
        return out


@dataclass
class ModelConfig:
    d_model: int = 512
    nhead: int = 8
    profile_layers: int = 6
    outfit_layers: int = 4
    decoder_layers: int = 4
    dim_ff: int = 2048
    dropout: float = 0.10
    hide_size: bool = True
    same_composition_negatives: bool = True
    scale_heads: bool = True
    attribute_match: bool = True


class FashionSetTransformer(nn.Module):
    def __init__(self, meta: Mapping[str, Any], cfg: ModelConfig, spec: AttrSpec):
        super().__init__()
        pcat_names = list(meta["profile_categorical_names"])
        ocat_names = list(meta["outfit_categorical_names"])
        p_sizes = [len(meta["profile_vocabs"][n]) for n in pcat_names]
        o_sizes = [len(meta["outfit_vocabs"][n]) for n in ocat_names]
        self.profile = ProfileTransformerEncoder(
            n_numeric=len(meta["profile_numeric_names"]),
            profile_vocab_sizes=p_sizes,
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            num_layers=cfg.profile_layers,
            dim_ff=cfg.dim_ff,
            dropout=cfg.dropout,
        )
        self.outfit = OutfitAttributeTransformer(
            outfit_vocab_sizes=o_sizes,
            n_roles=len(meta["roles"]),
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            num_layers=cfg.outfit_layers,
            dim_ff=cfg.dim_ff,
            dropout=cfg.dropout,
            hidden_col=spec.size_col if cfg.hide_size else None,
        )
        self.decoder = FiveQuerySetDecoder(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            num_layers=cfg.decoder_layers,
            dim_ff=cfg.dim_ff,
            dropout=cfg.dropout,
            n_queries=5,
        )
        self.query_target_head = QueryTargetAttributeHead(cfg.d_model, spec)
        self.outfit_palette_head = OutfitPaletteReconstructionHead(cfg.d_model, spec)
        self.cfg = cfg
        self.match = ProfileAttributeMatch(
            cfg.d_model, [ocat_names.index(f) for f in MATCH_FIELDS],
            [len(meta["outfit_vocabs"][f]) for f in MATCH_FIELDS], len(meta["roles"]),
        ) if cfg.attribute_match else None
        self.head_scale = math.sqrt(cfg.d_model) if cfg.scale_heads else 1.0
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))

    def encode_profile(self, customer_num: torch.Tensor, customer_cat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.profile(customer_num, customer_cat)

    def predict_queries(self, customer_num: torch.Tensor, customer_cat: torch.Tensor) -> torch.Tensor:
        memory, _ = self.profile(customer_num, customer_cat)
        return self.decoder(memory)

    def predict(self, customer_num: torch.Tensor, customer_cat: torch.Tensor):
        """Returns query vectors, attribute predictions and attribute-match weights."""
        memory, cls = self.profile(customer_num, customer_cat)
        q = self.decoder(memory)
        w = self.match(q * self.head_scale, cls) if self.match is not None else None
        return q, self.query_target_head(q * self.head_scale), w

    def score(self, q: torch.Tensor, w: Optional[torch.Tensor], emb: torch.Tensor,
              bag: Optional[torch.Tensor]) -> torch.Tensor:
        """Final score of every candidate for every query: [B, 5, C]. Used in training AND inference."""
        with torch.autocast(device_type=q.device.type, enabled=False):  # keep small differences in FP32
            s = torch.einsum("bqd,cd->bqc", q.float(), emb.float()) * self.logit_scale.exp().clamp(max=100.0)
            if w is not None and bag is not None:
                s = s + torch.einsum("bqw,cw->bqc", w.float(), bag.float())
        return s

    def predict_queries_and_attributes(
        self, customer_num: torch.Tensor, customer_cat: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        q = self.predict_queries(customer_num, customer_cat)
        # FIX 3. q has length 1, so each of its values is tiny; rescale before the linear heads.
        return q, self.query_target_head(q * self.head_scale)

    def encode_outfits(self, cat: torch.Tensor, lab: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        return self.outfit(cat, lab, present)
