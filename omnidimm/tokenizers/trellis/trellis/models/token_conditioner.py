from typing import Optional
import os

import numpy as np
import torch
import torch.nn as nn


class TokenConditioner(nn.Module):
    """
    Converts discrete VQ tokens into cross-attention conditioning features.

    Args:
        codebook_path: Optional .pt/.pth/.npy/.npz checkpoint containing the VQVAE codebook.
        codebook_key: Optional key for extracting the codebook from checkpoint dictionaries.
        num_tokens: Vocabulary size when codebook_path is not provided.
        token_dim: Embedding width when codebook_path is not provided.
        cond_channels: Output conditioning width expected by the denoiser.
        max_length: Maximum token sequence length.
        center_num_frequencies: Number of fixed sin/cos frequency bands per coordinate axis.
        center_grid_size: Grid width used to set the highest sin/cos frequency.
        use_centers: Whether to use per-token 3D center coordinates as positional features.
        add_pos_emb: Whether to add learned position embeddings to token embeddings.
        normalize: Whether to apply layer norm to the final conditioning tensor.
    """

    def __init__(
        self,
        *,
        codebook_path: Optional[str] = None,
        codebook_key: Optional[str] = None,
        num_tokens: Optional[int] = None,
        token_dim: Optional[int] = None,
        cond_channels: int = 1024,
        max_length: int = 4096,
        use_centers: bool = False,
        center_num_frequencies: int = 8,
        center_grid_size: int = 16,
        add_pos_emb: bool = True,
        normalize: bool = True,
    ):
        super().__init__()
        codebook = self._load_codebook(codebook_path, codebook_key) if codebook_path else None
        if codebook is not None:
            num_tokens, token_dim = codebook.shape
        if num_tokens is None or token_dim is None:
            raise ValueError('Provide either codebook_path or both num_tokens and token_dim')

        self.num_tokens = int(num_tokens)
        self.token_dim = int(token_dim)
        self.cond_channels = int(cond_channels)
        self.max_length = int(max_length)
        self.use_centers = use_centers
        self.center_num_frequencies = int(center_num_frequencies)
        self.center_grid_size = int(center_grid_size)
        if self.center_num_frequencies < 1:
            raise ValueError('center_num_frequencies must be positive')
        if self.center_grid_size < 2:
            raise ValueError('center_grid_size must be at least 2')
        self.add_pos_emb = add_pos_emb
        self.normalize = normalize

        self.embedding = nn.Embedding(self.num_tokens, self.token_dim)
        if codebook is not None:
            self.embedding.weight.data.copy_(codebook.float())

        self.proj = nn.Identity() if self.token_dim == self.cond_channels else nn.Linear(self.token_dim, self.cond_channels)
        self.center_proj = nn.Linear(3 * 2 * self.center_num_frequencies, self.cond_channels) if use_centers else None
        center_frequencies = torch.logspace(
            0, np.log2(self.center_grid_size / 2), self.center_num_frequencies, base=2
        ) * np.pi
        self.register_buffer('center_frequencies', center_frequencies, persistent=False)
        self.pos_emb = nn.Parameter(torch.zeros(1, self.max_length, self.cond_channels)) if add_pos_emb else None
        self.norm = nn.LayerNorm(self.cond_channels) if normalize else nn.Identity()
        self.initialize_weights(codebook is not None)

    def initialize_weights(self, has_codebook: bool):
        if not has_codebook:
            nn.init.normal_(self.embedding.weight, std=0.02)
        if isinstance(self.proj, nn.Linear):
            nn.init.xavier_uniform_(self.proj.weight)
            nn.init.constant_(self.proj.bias, 0)
        if self.center_proj is not None:
            nn.init.xavier_uniform_(self.center_proj.weight)
            nn.init.constant_(self.center_proj.bias, 0)
        if self.pos_emb is not None:
            nn.init.normal_(self.pos_emb, std=0.02)

    def convert_to_fp16(self):
        pass

    def convert_to_fp32(self):
        pass

    @staticmethod
    def _pick_tensor(obj, codebook_key: Optional[str]):
        if isinstance(obj, torch.Tensor):
            return obj
        if isinstance(obj, np.ndarray):
            return torch.from_numpy(obj)
        if codebook_key is not None:
            return TokenConditioner._pick_tensor(obj[codebook_key], None)
        if isinstance(obj, dict):
            preferred = [
                'codebook',
                'embedding',
                'embeddings',
                'quantize.embedding.weight',
                'quantizer.embedding.weight',
                'vqvae.codebook',
            ]
            for key in preferred:
                if key in obj:
                    return TokenConditioner._pick_tensor(obj[key], None)
            state = obj.get('state_dict', obj)
            for key, value in state.items():
                if isinstance(value, torch.Tensor) and value.ndim == 2 and any(s in key.lower() for s in ['codebook', 'embed']):
                    return value
        raise ValueError('Could not find a 2D codebook tensor; pass codebook_key explicitly')

    @staticmethod
    def _load_codebook(path: str, codebook_key: Optional[str]):
        if path.endswith('.npy'):
            obj = np.load(path)
        elif path.endswith('.npz'):
            obj = np.load(path)
            if codebook_key is None and len(obj.files) == 1:
                codebook_key = obj.files[0]
        elif path.endswith(('.pt', '.pth')):
            obj = torch.load(path, map_location='cpu', weights_only=False)
        else:
            raise ValueError(f'Unsupported codebook file extension: {os.path.splitext(path)[1]}')
        codebook = TokenConditioner._pick_tensor(obj, codebook_key).detach().float()
        if codebook.ndim != 2:
            raise ValueError(f'Codebook must be 2D, got shape {tuple(codebook.shape)}')
        return codebook

    def forward(self, tokens: torch.Tensor, centers: Optional[torch.Tensor] = None) -> torch.Tensor:
        if tokens.ndim == 1:
            tokens = tokens.unsqueeze(0)
        tokens = tokens.long()
        pad_mask = tokens < 0
        tokens = tokens.clamp_min(0)
        if tokens.shape[1] > self.max_length:
            raise ValueError(f'Token sequence length {tokens.shape[1]} exceeds max_length={self.max_length}')

        cond = self.proj(self.embedding(tokens))
        if self.center_proj is not None:
            if centers is None:
                raise ValueError('Token centers must be provided when use_centers=True')
            if centers.ndim == 2:
                centers = centers.unsqueeze(0)
            centers = centers.to(device=cond.device, dtype=torch.float32)
            if centers.shape[:2] != tokens.shape[:2] or centers.shape[-1] != 3:
                raise ValueError(f'Expected centers shape {(tokens.shape[0], tokens.shape[1], 3)}, got {tuple(centers.shape)}')
            # Normalize the regular grid regardless of whether files use indices or world units.
            valid = ~pad_mask.unsqueeze(-1)
            mins = centers.masked_fill(~valid, torch.inf).amin(dim=1, keepdim=True)
            maxs = centers.masked_fill(~valid, -torch.inf).amax(dim=1, keepdim=True)
            centers = 2 * (centers - mins) / (maxs - mins).clamp_min(1e-6) - 1
            angles = centers.unsqueeze(-1) * self.center_frequencies
            center_emb = torch.cat((angles.sin(), angles.cos()), dim=-1).flatten(-2)
            cond = cond + self.center_proj(center_emb.to(cond.dtype))
        if self.pos_emb is not None:
            cond = cond + self.pos_emb[:, :tokens.shape[1]].to(cond.dtype)
        cond = self.norm(cond)
        return cond.masked_fill(pad_mask.unsqueeze(-1), 0)
