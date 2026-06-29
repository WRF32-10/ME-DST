import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def sinusoidal_positional_encoding(frame_numbers, embedding_dim):
    """
    Sinusoidal positional encoding for temporal positions.
    frame_numbers: (B, T) — absolute frame indices
    Returns: (B, T, embedding_dim)
    """
    B, T = frame_numbers.shape
    pos = frame_numbers.unsqueeze(-1).float()  # (B, T, 1)
    div_term = torch.exp(
        -torch.arange(0, embedding_dim, 2, dtype=torch.float32, device=frame_numbers.device)
        * (math.log(1000.0) / embedding_dim)
    )
    pos_enc = torch.zeros(B, T, embedding_dim, device=frame_numbers.device, dtype=torch.float32)
    pos_enc[..., 0::2] = torch.sin(pos * div_term)
    pos_enc[..., 1::2] = torch.cos(pos * div_term)
    return pos_enc


class DST_Logits2Events(nn.Module):
    """
    Multi-Entity DST for Player-Centric Ball Action Spotting.

    Replaces the standard Transformer encoder with a factorized
    temporal + spatial attention architecture that explicitly models
    each of the 26 players as an independent entity:

      1. Per-player temporal self-attention — "what is THIS player doing over time?"
      2. Cross-player spatial self-attention — "how do players interact at this moment?"
      3. Learnable global query pooling — aggregate 26 player representations → memory

    The DST decoder and autoregressive generation remain unchanged from the baseline.
    """

    def __init__(
        self,
        framespan,
        player_dim,            # per-player feature dim (teamvec channels + logit classes)
        output_dim,
        hidden_dim,
        n_heads,
        n_factorized_blocks,   # number of (temporal + spatial) blocks
        n_dec_layers,
        dropout,
        n_global_refine=1,     # optional global temporal refinement layers after pooling
        use_spatial_attn=True, # ablation: set False to skip cross-player attention
        use_role_embed=True,   # ablation: set False to use zero instead of learnable role
    ):
        super(DST_Logits2Events, self).__init__()

        assert hidden_dim % n_heads == 0, f"hidden_dim ({hidden_dim}) must be divisible by n_heads ({n_heads})"

        self.hidden_dim = hidden_dim
        self.framespan = framespan
        self.player_dim = player_dim
        self.n_players = 26
        self.use_spatial_attn = use_spatial_attn
        self.use_role_embed = use_role_embed

        # ── 1. Per-player embedding ──────────────────────────────────
        self.player_embed = nn.Sequential(
            nn.Linear(player_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Learnable role embeddings: each of the 26 players has a unique
        # tactical role (GK, LB, LCB, … , RB).  This embedding tells the
        # spatial attention "which position" a player occupies.
        if use_role_embed:
            self.role_embed = nn.Parameter(torch.randn(self.n_players, hidden_dim) * 0.02)
        else:
            self.register_buffer('role_embed', torch.zeros(self.n_players, hidden_dim))

        # ── 2. Factorised temporal + spatial blocks ──────────────────
        self.n_factorized_blocks = n_factorized_blocks

        # Per-player temporal attention layers
        self.temporal_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=n_heads,
                dim_feedforward=hidden_dim * 2,
                dropout=dropout,
                batch_first=True,
                norm_first=True,   # Pre-LN for stability
            )
            for _ in range(n_factorized_blocks)
        ])

        # Cross-player spatial attention layers
        self.spatial_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=n_heads,
                dim_feedforward=hidden_dim * 2,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
            )
            for _ in range(n_factorized_blocks)
        ])

        # ── 3. Global query pooling ──────────────────────────────────
        # One learnable query token attends to all 26 players per timestep
        self.global_query = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.global_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.global_norm = nn.LayerNorm(hidden_dim)

        # ── 4. Optional global temporal refinement ───────────────────
        self.n_global_refine = n_global_refine
        if n_global_refine > 0:
            self.global_refine = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    d_model=hidden_dim,
                    nhead=n_heads,
                    dim_feedforward=hidden_dim * 2,
                    dropout=dropout,
                    batch_first=True,
                    norm_first=True,
                ),
                num_layers=n_global_refine,
            )
        else:
            self.global_refine = None

        # ── 5. DST Decoder ───────────────────────────────────────────
        self.decoder_embedding = nn.Linear(output_dim + framespan + 2, hidden_dim)

        self.transformer_decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(
                d_model=hidden_dim,
                nhead=n_heads,
                dim_feedforward=hidden_dim * 2,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
            ),
            num_layers=n_dec_layers,
        )

        # ── 6. Output projections ────────────────────────────────────
        self.action_and_roleid_output_projection = nn.Linear(hidden_dim, output_dim)
        self.timestamp_output_projection = nn.Linear(hidden_dim, framespan + 2)

    # ── Embedding helper (checkpointed to save autograd memory) ─────
    def _embed_and_position(self, src, src_frames):
        """Per-player embed + role embed + temporal PE.  All in one call
        so that checkpoint only stores the final result, not intermediates."""
        x = self.player_embed(src)                              # (B, T, 26, hidden)
        x = x + self.role_embed[None, None, :, :]
        temporal_pe = sinusoidal_positional_encoding(
            src_frames, self.hidden_dim
        ).unsqueeze(2)                                           # (B, T, 1, hidden)
        x = x + temporal_pe
        return x

    # ── Multi-Entity Encoder ─────────────────────────────────────────
    def _encode(self, src, src_frames, src_key_padding_mask):
        """
        Args:
            src: (B, T, 26, player_dim) — per-player structured features
            src_frames: (B, T) — absolute frame indices
            src_key_padding_mask: (B, T) — True where padded
        Returns:
            memory: (B, T, hidden_dim)
        """
        B, T, N, _ = src.shape  # N = 26
        assert N == self.n_players, f"Expected {self.n_players} players, got {N}"

        SPATIAL_CHUNK = 1024  # chunk size for spatial attn & global pooling

        # 1. Embed + position-encode (checkpointed — avoids storing 3 copies of
        #    the (B,T,26,hidden) tensor during forward for autograd)
        x = checkpoint(
            self._embed_and_position,
            src,
            src_frames,
            use_reentrant=False,
        )                                                         # (B, T, 26, hidden)

        # 2. Factorised attention blocks
        for i in range(self.n_factorized_blocks):
            # ── a) Temporal: per-player self-attention (sequential + checkpointed) ──
            player_outputs = []
            for n in range(N):
                xn = x[:, :, n, :]                                         # (B, T, hidden)
                xn = checkpoint(
                    self.temporal_layers[i],
                    xn,                                                     # positional: src
                    src_key_padding_mask=src_key_padding_mask,              # keyword
                    use_reentrant=False,
                )
                player_outputs.append(xn)
            x = torch.stack(player_outputs, dim=2)                          # (B, T, N, hidden)
            del player_outputs  # free 26 individual tensors (3.8 GB)

            # ── b) Spatial: cross-player self-attention (chunked, optional) ──
            if self.use_spatial_attn:
                x_s = x.reshape(B * T, N, self.hidden_dim)
                x_s_chunks = []
                for start in range(0, B * T, SPATIAL_CHUNK):
                    end = min(start + SPATIAL_CHUNK, B * T)
                    x_s_chunks.append(self.spatial_layers[i](x_s[start:end]))
                x = torch.cat(x_s_chunks, dim=0).reshape(B, T, N, self.hidden_dim)
            # else: skip spatial — temporal-only baseline

        # 3. Global query pooling over players (chunked)
        # (B, T, N, hidden) → (B*T, N, hidden)
        x = x.reshape(B * T, N, self.hidden_dim)
        memory_chunks = []
        for start in range(0, B * T, SPATIAL_CHUNK):
            end = min(start + SPATIAL_CHUNK, B * T)
            x_chunk = x[start:end]
            q_chunk = self.global_query.expand(end - start, -1, -1)
            m_chunk, _ = self.global_attn(q_chunk, x_chunk, x_chunk)
            m_chunk = self.global_norm(m_chunk + q_chunk)
            memory_chunks.append(m_chunk)
        memory = torch.cat(memory_chunks, dim=0).reshape(B, T, self.hidden_dim)  # (B, T, hidden)

        # 5. Optional global temporal refinement
        if self.global_refine is not None:
            memory = self.global_refine(memory, src_key_padding_mask=src_key_padding_mask)

        return memory

    # ── Training forward ─────────────────────────────────────────────
    def forward(self, src, tgt, src_frames, tgt_frames, src_key_padding_mask, tgt_key_padding_mask):
        """
        Args:
            src:       (B, T, 26, player_dim)  ← per-player structured input
            tgt:       (B, T_tgt, output_dim + framespan + 2)
            src_frames: (B, T)
            tgt_frames: (B, T_tgt)
            src_key_padding_mask: (B, T)
            tgt_key_padding_mask: (B, T_tgt)
        Returns:
            (B, output_dim + framespan + 2, T_tgt)  — same interface as baseline
        """
        B, T_tgt, _ = tgt.shape
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(T_tgt, tgt.device)

        # Multi-entity encoder
        memory = self._encode(src, src_frames, src_key_padding_mask)

        # Decoder (same as baseline)
        tgt_emb = self.decoder_embedding(tgt) + sinusoidal_positional_encoding(
            tgt_frames, self.hidden_dim
        )

        output = self.transformer_decoder(
            tgt_emb, memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
        )
        output = torch.cat(
            [
                self.action_and_roleid_output_projection(output),
                self.timestamp_output_projection(output),
            ],
            dim=-1,
        )
        return output.permute(0, 2, 1)  # (B, dim, T_tgt)

    # ── Autoregressive inference ─────────────────────────────────────
    def forward_autoregressive(self, src, src_frames, src_key_padding_mask, max_tgt_len):
        """
        Autoregressive inference with multi-entity encoder.

        Args:
            src:       (B, T, 26, player_dim)
            src_frames: (B, T)
            src_key_padding_mask: (B, T)
            max_tgt_len: int
        Returns:
            out_action: (B, max_tgt_len, 10)
            out_role:   (B, max_tgt_len, 27)
            out_frame:  (B, max_tgt_len, framespan+2)
        """
        B = src.shape[0]
        device = src.device

        # Multi-entity encoder
        memory = self._encode(src, src_frames, src_key_padding_mask)

        generated_out_action = []
        generated_out_role = []
        generated_out_frame = []

        # SOS token
        SOS_tgt_action_role = torch.zeros(
            (B, 1, self.action_and_roleid_output_projection.out_features),
            device=device,
        )
        SOS_tgt_action_role[:, :, 8] = 1
        SOS_tgt_action_role[:, :, -1] = 1

        SOS_tgt_frame = torch.zeros((B, 1, self.framespan + 2), device=device)
        SOS_tgt_frame[:, :, 0] = 1

        SOS_tgt = torch.cat([SOS_tgt_action_role, SOS_tgt_frame], dim=-1)
        tgt_frames = torch.zeros((B, 1), device=device)

        for t in range(max_tgt_len):
            tgt_emb = self.decoder_embedding(SOS_tgt) + sinusoidal_positional_encoding(
                tgt_frames, self.hidden_dim
            )
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(t + 1, device)

            output = self.transformer_decoder(tgt_emb, memory, tgt_mask=tgt_mask)

            out_action_and_role = self.action_and_roleid_output_projection(output[:, -1:, :])
            out_action = out_action_and_role[:, :, :10].softmax(-1)
            out_role = out_action_and_role[:, :, 10:].softmax(-1)
            out_timestamp = self.timestamp_output_projection(output[:, -1:, :]).softmax(-1)

            generated_out_action.append(out_action)
            generated_out_role.append(out_role)
            generated_out_frame.append(out_timestamp)

            # Prepare next input
            add_action = torch.argmax(out_action, dim=-1)
            add_role = torch.argmax(out_role, dim=-1)
            add_frame = torch.argmax(out_timestamp, dim=-1)
            add_tgt = torch.cat(
                [
                    F.one_hot(add_action, num_classes=out_action.shape[-1]),
                    F.one_hot(add_role, num_classes=out_role.shape[-1]),
                    F.one_hot(add_frame, num_classes=out_timestamp.shape[-1]),
                ],
                dim=-1,
            )
            SOS_tgt = torch.cat([SOS_tgt, add_tgt], dim=1)
            tgt_frames = torch.cat([tgt_frames, out_timestamp.argmax(-1)], dim=1)

        return (
            torch.cat(generated_out_action, dim=1),
            torch.cat(generated_out_role, dim=1),
            torch.cat(generated_out_frame, dim=1),
        )
