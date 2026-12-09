"""Code-level RETAIN for single-admission samples (PyHealth 1.1.6).

Why not the stock pyhealth.models.RETAIN? The official cohort gives one visit per sample
("conditions": [conditions]). Stock RETAIN sums the code embeddings of each visit and puts its
alpha softmax over visits, so with one visit alpha == 1 for every sample and an "alpha ablation"
cannot change anything.

CodeRETAIN keeps the official samples unchanged and uses the codes of the admission, in their
recorded order, as the sequence that the two reverse-order GRUs read:
    v_i   = embedding of code i                        (per feature type: conditions/procedures/drugs)
    g, h  = GRU_alpha(reverse(v)), GRU_beta(reverse(v))
    alpha = masked_softmax(w_a^T g_i + b_a)            code-level attention (sums to 1 over real codes)
    beta  = tanh(W_b h_i + b_b)                        dimension-level gate of each code
    c_k   = sum_i alpha_i * (beta_i * v_i)             context of feature type k
    logit = W [c_conditions; c_procedures; c_drugs] + b
Ablations: use_alpha=False -> alpha_i = 1/n (masked mean); use_beta=False -> beta_i = 1.
"""
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.utils.rnn as rnn_utils
from pyhealth.datasets import SampleEHRDataset
from pyhealth.models import BaseModel


class CodeRETAINLayer(nn.Module):
    """RETAIN attention over a padded sequence of code embeddings, with masking and ablation switches."""

    def __init__(self, feature_size: int, dropout: float = 0.5, use_alpha: bool = True, use_beta: bool = True):
        super().__init__()
        self.use_alpha = use_alpha
        self.use_beta = use_beta
        self.dropout_layer = nn.Dropout(p=dropout)
        if use_alpha:
            self.alpha_gru = nn.GRU(feature_size, feature_size, batch_first=True)
            self.alpha_li = nn.Linear(feature_size, 1)
        if use_beta:
            self.beta_gru = nn.GRU(feature_size, feature_size, batch_first=True)
            self.beta_li = nn.Linear(feature_size, feature_size)

    @staticmethod
    def reverse_x(x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Reverse each sequence's valid prefix; padding positions are left where they are (vectorized)."""
        L = x.size(1)
        pos = torch.arange(L, device=x.device).unsqueeze(0)            # (1, L)
        n = lengths.to(x.device).unsqueeze(1)                           # (B, 1)
        idx = torch.where(pos < n, n - 1 - pos, pos)                    # (B, L)
        return torch.gather(x, 1, idx.unsqueeze(-1).expand(-1, -1, x.size(2)))

    @staticmethod
    def _run_gru(gru: nn.GRU, rx: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        packed = rnn_utils.pack_padded_sequence(rx, lengths, batch_first=True, enforce_sorted=False)
        out, _ = gru(packed)
        out, _ = rnn_utils.pad_packed_sequence(out, batch_first=True, total_length=rx.size(1))
        # GRU outputs are in reversed order: flip back so that position i matches code i
        return CodeRETAINLayer.reverse_x(out, lengths)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """x: (B, L, D) code embeddings, mask: (B, L) bool, True for real codes.
        Returns context c (B, D), alpha (B, L), beta (B, L, D)."""
        x = self.dropout_layer(x)
        lengths = mask.sum(dim=1).clamp(min=1).cpu()  # every cohort sample has >= 1 code of each type
        rx = self.reverse_x(x, lengths) if (self.use_alpha or self.use_beta) else None

        if self.use_alpha:
            g = self._run_gru(self.alpha_gru, rx, lengths)
            scores = self.alpha_li(g).squeeze(-1).masked_fill(~mask, float("-inf"))
            alpha = torch.softmax(scores, dim=1)
        else:
            alpha = mask.float() / mask.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        alpha = torch.nan_to_num(alpha, nan=0.0)

        if self.use_beta:
            h = self._run_gru(self.beta_gru, rx, lengths)
            beta = torch.tanh(self.beta_li(h))
        else:
            beta = torch.ones_like(x)
        beta = beta * mask.unsqueeze(-1)

        c = torch.sum(alpha.unsqueeze(-1) * beta * x, dim=1)
        return c, alpha, beta


class CodeRETAIN(BaseModel):
    """RETAIN with code-level alpha/beta for single-admission samples. Same interface as pyhealth models."""

    def __init__(
        self,
        dataset: SampleEHRDataset,
        feature_keys: List[str],
        label_key: str,
        mode: str,
        embedding_dim: int = 128,
        dropout: float = 0.5,
        use_alpha: bool = True,
        use_beta: bool = True,
        **kwargs,
    ):
        super().__init__(dataset=dataset, feature_keys=feature_keys, label_key=label_key, mode=mode)
        self.embedding_dim = embedding_dim
        self.max_codes = 512  # PyHealth tokenizer default max_length
        self.feat_tokenizers = {}
        self.label_tokenizer = self.get_label_tokenizer()
        self.embeddings = nn.ModuleDict()
        self.linear_layers = nn.ModuleDict()
        for key in self.feature_keys:
            info = self.dataset.input_info[key]
            if info["type"] != str or info["dim"] not in (2, 3):
                raise ValueError(f"CodeRETAIN expects code lists for '{key}', got {info}")
            self.add_feature_transform_layer(key, info)  # fills feat_tokenizers[key] and embeddings[key]

        self.retain = nn.ModuleDict({
            key: CodeRETAINLayer(embedding_dim, dropout=dropout, use_alpha=use_alpha, use_beta=use_beta)
            for key in feature_keys
        })
        self.fc = nn.Linear(len(self.feature_keys) * embedding_dim, self.get_output_size(self.label_tokenizer))

    def encode_codes(self, key: str, batch) -> Tuple[torch.Tensor, torch.Tensor, List[List[str]]]:
        """Flatten each sample's visits into one code sequence. Returns embeddings (B, L, D),
        mask (B, L) and the code strings (for interpretation)."""
        info = self.dataset.input_info[key]
        codes = [[c for visit in s for c in visit] for s in batch] if info["dim"] == 3 else [list(s) for s in batch]
        codes = [c[-self.max_codes:] for c in codes]  # same truncation rule as the tokenizer (keep the last codes)
        tok = self.feat_tokenizers[key]
        ids = torch.tensor(tok.batch_encode_2d(codes, max_length=self.max_codes), dtype=torch.long, device=self.device)
        mask = ids != tok.get_padding_index()
        return self.embeddings[key](ids), mask, codes

    def forward(self, **kwargs) -> Dict[str, torch.Tensor]:
        contexts, attn = [], {}
        for key in self.feature_keys:
            x, mask, codes = self.encode_codes(key, kwargs[key])
            c, alpha, beta = self.retain[key](x, mask)
            contexts.append(c)
            if kwargs.get("return_attention", False):
                attn[key] = {"x": x, "mask": mask, "alpha": alpha, "beta": beta, "codes": codes}
        patient_emb = torch.cat(contexts, dim=1)
        logits = self.fc(patient_emb)
        y_true = self.prepare_labels(kwargs[self.label_key], self.label_tokenizer)
        results = {
            "loss": self.get_loss_function()(logits, y_true),
            "y_prob": self.prepare_y_prob(logits),
            "y_true": y_true,
            "logit": logits,
        }
        if kwargs.get("embed", False):
            results["embed"] = patient_emb
        if attn:
            results["attention"] = attn
        return results

    @torch.no_grad()
    def contributions(self, **kwargs) -> Dict[str, List[List[Tuple[str, float]]]]:
        """RETAIN contribution of each code to the logit: omega_i = alpha_i * w_k^T (beta_i * v_i),
        where w_k is the slice of the fc weights for feature type k (binary task, so one logit).
        Uses the non-dropout embeddings, so call it in eval mode."""
        out = self.forward(return_attention=True, **kwargs)
        w = self.fc.weight[0]
        D = self.embedding_dim
        result = {}
        for k, key in enumerate(self.feature_keys):
            a = out["attention"][key]
            w_k = w[k * D:(k + 1) * D]
            omega = a["alpha"] * torch.einsum("bld,d->bl", a["beta"] * a["x"], w_k)
            result[key] = [
                [(code, float(omega[b, i])) for i, code in enumerate(a["codes"][b])]
                for b in range(omega.size(0))
            ]
        result["y_prob"] = out["y_prob"].squeeze(-1).tolist()
        result["y_true"] = out["y_true"].squeeze(-1).tolist()
        return result
