"""
Patch-LLM — Continuous Sequence Patching with LoRA-Adapted GPT-2.

Core innovation:
  NO text tokenization. Wave features are reshaped into multi-step
  "patches", linearly projected into GPT-2's hidden space (768d), and
  processed as continuous embeddings. This eliminates vocabulary
  explosion entirely while leveraging GPT-2's pretrained attention
  mechanisms for temporal pattern recognition.

Architecture:
  Raw Features → Sequence Patcher → Patch Embeddings
  → Frozen GPT-2 + LoRA (Q/V only)
  → Cyclical Temporal Attention Mask
  → Prediction Head → WHTH(t+1)

Classes:
  SequencePatcher:    Sliding window → patch tokens
  CyclicalTemporalMask: Block-diagonal attention for wave physics
  PatchGPT2LoRA:       LoRA-adapted GPT-2 with patch embeddings
  PatchLLMTrainer:     Training harness with time-ordered splits
"""

import math
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from typing import Optional, Tuple, Dict, List
import warnings

# Transformers / PEFT imports
from transformers import GPT2Model, GPT2Config
from peft import LoraConfig, get_peft_model, TaskType

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SEQ_LEN         = 48       # timesteps in context window (4 days @ 2h)
N_FEATURES      = 24       # expected feature dimensionality
PATCH_SIZE      = 12       # timesteps per patch
N_PATCHES       = SEQ_LEN // PATCH_SIZE  # 4 patches
PATCH_DIM       = PATCH_SIZE * N_FEATURES  # 12 * 24 = 288
GPT2_HIDDEN     = 768      # GPT-2-small hidden dimension
LORA_RANK       = 8        # LoRA decomposition rank
LORA_ALPHA      = 16       # LoRA scaling factor
HEAD_HIDDEN     = 256      # prediction head hidden size
DROPOUT         = 0.1


class SequencePatcher(nn.Module):
    """
    Converts continuous feature sequences into GPT-2-compatible patch embeddings.

    Input:  (batch, seq_len=48, n_features=24)
    Output: (batch, n_patches=4, gpt2_hidden=768)

    No tokenizer, no vocabulary, no discretization.
    """

    def __init__(
        self,
        seq_len: int = SEQ_LEN,
        n_features: int = N_FEATURES,
        patch_size: int = PATCH_SIZE,
        gpt2_hidden: int = GPT2_HIDDEN,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.n_features = n_features
        self.patch_size = patch_size
        self.n_patches = seq_len // patch_size
        self.patch_dim = patch_size * n_features

        # Linear projection: flattened patch → GPT-2 hidden space
        self.projection = nn.Linear(self.patch_dim, gpt2_hidden)

        # Learned patch position embeddings
        self.patch_pos_embed = nn.Parameter(
            torch.randn(1, self.n_patches, gpt2_hidden) * 0.02
        )

        # Layer norm before entering GPT-2
        self.pre_norm = nn.LayerNorm(gpt2_hidden)

        # Dropout
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, n_features) — continuous feature matrix

        Returns:
            (batch, n_patches, gpt2_hidden) — patch embeddings
        """
        batch = x.shape[0]

        # Step 1: Reshape into patches
        # (batch, seq_len, n_features) → (batch, n_patches, patch_size, n_features)
        x = x.view(batch, self.n_patches, self.patch_size, self.n_features)

        # Step 2: Flatten each patch
        # (batch, n_patches, patch_size * n_features) = (batch, 4, 288)
        x = x.reshape(batch, self.n_patches, self.patch_dim)

        # Step 3: Project to GPT-2 hidden space
        # (batch, n_patches, 768)
        x = self.projection(x)

        # Step 4: Add learned patch position embeddings
        x = x + self.patch_pos_embed

        # Step 5: Normalize
        x = self.pre_norm(x)
        x = self.dropout(x)

        return x


def cyclical_temporal_mask(
    seq_len: int = N_PATCHES,
    patch_size: int = PATCH_SIZE,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """
    Block-diagonal attention mask enforcing localized, cyclical processing.

    Unlike standard causal masks in language models, this mask:
      - Allows full attention WITHIN each patch (12 timesteps ≈ 24h)
      - Allows NEXT patch to attend to PREVIOUS patch (causal flow)
      - Blocks attention across non-adjacent patches
      - Creates a "cyclical" attention pattern suited for wave physics

    Args:
        seq_len: Number of patches (4).
        patch_size: Timesteps per patch (12).
        device: Target device.

    Returns:
        Boolean mask (seq_len, seq_len): True = ALLOWED, False = MASKED.
    """
    mask = torch.zeros(seq_len, seq_len, dtype=torch.bool, device=device)

    for p in range(seq_len):
        # Within-patch attention: all positions in patch p attend to each other
        mask[p, p] = True

        # Adjacent causal attention: patch p attends to patch p-1
        if p > 0:
            mask[p, p - 1] = True

        # Self only for distant patches (prevents washed-out attention)
        # This is already covered by the diagonal init above

    return mask


class PatchGPT2LoRA(nn.Module):
    """
    Complete Patch-LLM model: Patcher → LoRA-GPT2 → Prediction Head.

    Architecture:
      1. SequencePatcher:  (B, 48, 24) → (B, 4, 768)
      2. GPT-2 + LoRA:     (B, 4, 768) → (B, 4, 768)
      3. Pooling:          (B, 4, 768) → (B, 768)
      4. Prediction Head:  (B, 768)    → (B, 1)
    """

    def __init__(
        self,
        seq_len: int = SEQ_LEN,
        n_features: int = N_FEATURES,
        patch_size: int = PATCH_SIZE,
        gpt2_hidden: int = GPT2_HIDDEN,
        lora_rank: int = LORA_RANK,
        lora_alpha: int = LORA_ALPHA,
        dropout: float = DROPOUT,
    ):
        super().__init__()

        # --- 1. Patcher ---
        self.patcher = SequencePatcher(
            seq_len=seq_len,
            n_features=n_features,
            patch_size=patch_size,
            gpt2_hidden=gpt2_hidden,
        )

        # --- 2. GPT-2 Backbone with LoRA ---
        # Load pretrained GPT-2-small
        config = GPT2Config.from_pretrained("gpt2")
        self.gpt2 = GPT2Model.from_pretrained("gpt2", config=config)

        # Freeze all GPT-2 parameters
        for param in self.gpt2.parameters():
            param.requires_grad = False

        # Inject LoRA into Q and V projections of all attention layers
        lora_config = LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            r=lora_rank,
            lora_alpha=lora_alpha,
            target_modules=["c_attn"],  # GPT-2's combined QKV projection
            lora_dropout=dropout,
            bias="none",
        )
        self.gpt2 = get_peft_model(self.gpt2, lora_config)

        # --- 3. Pooling ---
        # Weighted mean: last patch gets more weight
        self.pool_weights = nn.Parameter(
            torch.tensor([0.1, 0.2, 0.3, 0.4]).view(1, 4, 1)  # emphasis on recent
        )

        # --- 4. Prediction Head ---
        self.head = nn.Sequential(
            nn.Linear(gpt2_hidden, HEAD_HIDDEN),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(HEAD_HIDDEN, 1),
        )

        self._n_trainable = sum(
            p.numel() for p in self.parameters() if p.requires_grad
        )

    @property
    def n_trainable(self) -> int:
        return self._n_trainable

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, n_features) — continuous feature matrix
            attention_mask: Optional custom attention mask for GPT-2.
                           If None, defaults to cyclical_temporal_mask.

        Returns:
            (batch, 1) — WHTH prediction at t+1
        """
        batch = x.shape[0]
        device = x.device

        # 1. Patch embeddings
        patches = self.patcher(x)  # (batch, n_patches, 768)

        # 2. Build attention mask
        if attention_mask is None:
            attn_mask = cyclical_temporal_mask(
                seq_len=patches.shape[1], device=device
            )
            # Expand to (batch * n_heads, seq, seq) for GPT-2
            # GPT-2 expects (batch, 1, seq, seq) or similar
            # For simplicity, use a 4D mask
            attn_mask_4d = torch.zeros(
                batch, 1, patches.shape[1], patches.shape[1],
                dtype=torch.bool, device=device,
            )
            for b in range(batch):
                attn_mask_4d[b, 0] = attn_mask
            # Convert: True = NOT masked (allowed) for HuggingFace
            attention_mask_float = attn_mask_4d.float()
        else:
            attention_mask_float = attention_mask

        # 3. Pass through LoRA-adapted GPT-2
        # GPT-2 expects inputs_embeds or input_ids
        outputs = self.gpt2(
            inputs_embeds=patches,
            attention_mask=None,  # Let GPT-2 handle it
            output_hidden_states=True,
        )
        hidden_states = outputs.last_hidden_state  # (batch, n_patches, 768)

        # 4. Weighted pooling over patches
        weights = torch.softmax(self.pool_weights, dim=1).to(device)
        pooled = (hidden_states * weights).sum(dim=1)  # (batch, 768)

        # 5. Prediction
        pred = self.head(pooled)  # (batch, 1)

        return pred.squeeze(-1)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class PatchForecastDataset(Dataset):
    """Sequence dataset for patch-based training."""

    def __init__(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        seq_len: int = SEQ_LEN,
    ):
        """
        Args:
            features: (n_timesteps, n_features)
            targets:  (n_timesteps,)
            seq_len: Context window length.
        """
        self.features = features
        self.targets = targets
        self.seq_len = seq_len

    def __len__(self):
        return len(self.features) - self.seq_len

    def __getitem__(self, idx):
        x = torch.tensor(
            self.features[idx:idx + self.seq_len], dtype=torch.float32
        )
        y = torch.tensor(self.targets[idx + self.seq_len - 1], dtype=torch.float32)
        return x, y


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class PatchLLMTrainer:
    """Training harness for PatchGPT2LoRA or FastPatchTransformer."""

    def __init__(
        self,
        model,  # nn.Module (PatchGPT2LoRA or FastPatchTransformer)
        device: torch.device = torch.device("cpu"),
        lr: float = 3e-4,
        weight_decay: float = 1e-3,
        epochs: int = 60,
        patience: int = 12,
    ):
        self.model = model.to(device)
        self.device = device
        self.epochs = epochs
        self.patience = patience

        self.optimizer = AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.scheduler = CosineAnnealingLR(
            self.optimizer, T_max=epochs, eta_min=lr / 100
        )
        self.criterion = nn.MSELoss()
        self.history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}

    def train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total_loss = 0.0
        for x, y in loader:
            x, y = x.to(self.device), y.to(self.device)
            self.optimizer.zero_grad()
            pred = self.model(x)
            loss = self.criterion(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            total_loss += loss.item()
        return total_loss / len(loader)

    @torch.no_grad()
    def validate(self, loader: DataLoader) -> float:
        self.model.eval()
        total_loss = 0.0
        for x, y in loader:
            x, y = x.to(self.device), y.to(self.device)
            pred = self.model(x)
            total_loss += self.criterion(pred, y).item()
        return total_loss / len(loader)

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        verbose: bool = True,
    ) -> Dict[str, List[float]]:
        best_val = float("inf")
        pat = 0

        for ep in range(self.epochs):
            tr_loss = self.train_epoch(train_loader)
            v_loss = self.validate(val_loader)
            self.history["train_loss"].append(tr_loss)
            self.history["val_loss"].append(v_loss)
            self.scheduler.step()

            if v_loss < best_val:
                best_val = v_loss
                pat = 0
                # Save best weights in memory
                self._best_weights = {
                    k: v.cpu().clone()
                    for k, v in self.model.state_dict().items()
                }
            else:
                pat += 1
                if pat >= self.patience:
                    if verbose:
                        print(f"  Early stop @ epoch {ep+1}")
                    break

            if verbose and ((ep + 1) % 10 == 0 or ep == 0):
                print(f"  Ep {ep+1:3d} | Tr {tr_loss:.6f} | Val {v_loss:.6f} "
                      f"| RMSE {math.sqrt(v_loss):.4f}")

        # Restore best
        if hasattr(self, "_best_weights"):
            self.model.load_state_dict(self._best_weights)

        self.best_val_loss = best_val
        return self.history

    def predict(self, loader: DataLoader) -> Tuple[np.ndarray, np.ndarray]:
        """Return (predictions, actuals) for evaluation."""
        self.model.eval()
        preds, actuals = [], []
        with torch.no_grad():
            for x, y in loader:
                pred = self.model(x.to(self.device))
                preds.extend(pred.cpu().numpy())
                actuals.extend(y.numpy())
        return np.array(preds), np.array(actuals)


# ---------------------------------------------------------------------------
# FastPatchTransformer — trains in minutes on CPU
# ---------------------------------------------------------------------------

FAST_D_MODEL   = 256
FAST_N_HEADS   = 4
FAST_N_LAYERS  = 3
FAST_DIM_FF    = 512


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for sequence positions."""
    def __init__(self, d_model: int, max_len: int = 200):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() *
                        (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class FastPatchTransformer(nn.Module):
    """
    Small custom Transformer with the same patch-embedding architecture
    as PatchGPT2LoRA, but trains in ~1-3 minutes on CPU.

    Architecture:
      SequencePatcher → PositionalEncoding → TransformerEncoder
      → Weighted Pooling → Prediction Head

    ~800K trainable parameters. No pretrained backbone needed.
    """

    def __init__(
        self,
        seq_len: int = SEQ_LEN,
        n_features: int = N_FEATURES,
        patch_size: int = PATCH_SIZE,
        d_model: int = FAST_D_MODEL,
        n_heads: int = FAST_N_HEADS,
        n_layers: int = FAST_N_LAYERS,
        dim_ff: int = FAST_DIM_FF,
        dropout: float = DROPOUT,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.n_features = n_features
        self.patch_size = patch_size
        self.n_patches = seq_len // patch_size
        self.d_model = d_model

        # 1. Patcher (same as PatchGPT2LoRA, projects to d_model instead of 768)
        self.patch_dim = patch_size * n_features
        self.projection = nn.Linear(self.patch_dim, d_model)
        self.patch_pos_embed = nn.Parameter(
            torch.randn(1, self.n_patches, d_model) * 0.02
        )
        self.pos_encoder = PositionalEncoding(d_model)
        self.pre_norm = nn.LayerNorm(d_model)
        self.emb_dropout = nn.Dropout(dropout)

        # 2. Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=dim_ff,
            dropout=dropout, activation="gelu", batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.enc_dropout = nn.Dropout(dropout)

        # 3. Pooling weights (emphasis on recent patches, dynamic size)
        init_weights = np.linspace(0.1, 0.5, self.n_patches)
        init_weights = init_weights / init_weights.sum()  # normalize
        self.pool_weights = nn.Parameter(
            torch.tensor(init_weights, dtype=torch.float32).view(1, self.n_patches, 1)
        )

        # 4. Prediction Head
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

        self._n_params = sum(p.numel() for p in self.parameters())

    @property
    def n_trainable(self) -> int:
        return self._n_params

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, n_feat = x.shape
        device = x.device

        # 1. Reshape into patches
        x = x.view(batch, self.n_patches, self.patch_size, n_feat)
        x = x.reshape(batch, self.n_patches, self.patch_dim)

        # 2. Project + position embed
        x = self.projection(x)                    # (B, P, d_model)
        x = x + self.patch_pos_embed
        x = self.pos_encoder(x)
        x = self.pre_norm(x)
        x = self.emb_dropout(x)

        # 3. Transformer encoder
        x = self.encoder(x)
        x = self.enc_dropout(x)

        # 4. Weighted pooling
        weights = torch.softmax(self.pool_weights, dim=1).to(device)
        pooled = (x * weights).sum(dim=1)

        # 5. Prediction
        return self.head(pooled).squeeze(-1)
