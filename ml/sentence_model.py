import torch
import torch.nn as nn

from transformers import (
    T5Config,
    T5ForConditionalGeneration
)


# ============================================================
# CONFIG
# ============================================================

HIDDEN_SIZE = 768

POSE_FEATURES = 195
POSE_LAYERS = 2
POSE_FF = 2048

VIDEO_LAYERS = 12
VIDEO_FRAMES = 8
PATCH_SIZE = 16

T5_VOCAB_SIZE = 32128
T5_FF = 3072
T5_HEADS = 12
T5_LAYERS = 12


# ============================================================
# VIDEO SELF ATTENTION
# ============================================================

class VideoSelfAttention(nn.Module):

    def __init__(self):
        super().__init__()

        self.qkv = nn.Linear(
            HIDDEN_SIZE,
            HIDDEN_SIZE * 3
        )

    def forward(self, x):

        batch, tokens, dim = x.shape

        qkv = self.qkv(x)

        qkv = qkv.reshape(
            batch,
            tokens,
            3,
            dim
        )

        qkv = qkv.permute(
            2,
            0,
            1,
            3
        )

        q = qkv[0]
        k = qkv[1]
        v = qkv[2]

        scale = dim ** -0.5

        attention = torch.matmul(
            q,
            k.transpose(-2, -1)
        )

        attention = attention * scale

        attention = torch.softmax(
            attention,
            dim=-1
        )

        output = torch.matmul(
            attention,
            v
        )

        return output


# ============================================================
# TEMPORAL SELF ATTENTION
# ============================================================

class TemporalSelfAttention(nn.Module):

    def __init__(self):
        super().__init__()

        self.qkv = nn.Linear(
            HIDDEN_SIZE,
            HIDDEN_SIZE * 3
        )

    def forward(self, x):

        batch, tokens, dim = x.shape

        qkv = self.qkv(x)

        qkv = qkv.reshape(
            batch,
            tokens,
            3,
            dim
        )

        qkv = qkv.permute(
            2,
            0,
            1,
            3
        )

        q = qkv[0]
        k = qkv[1]
        v = qkv[2]

        scale = dim ** -0.5

        attention = torch.matmul(
            q,
            k.transpose(-2, -1)
        )

        attention = attention * scale

        attention = attention * 1.0

        attention = torch.softmax(
            attention,
            dim=-1
        )

        output = torch.matmul(
            attention,
            v
        )

        return output


# ============================================================
# VIDEO TRANSFORMER LAYER
# ============================================================

class VideoTransformerLayer(nn.Module):

    def __init__(self):
        super().__init__()

        # ----------------------------------------------------
        # Spatial Attention
        # ----------------------------------------------------

        self.attention = nn.Module()

        self.attention.attention = (
            VideoSelfAttention()
        )

        self.attention.output = nn.Module()

        self.attention.output.dense = nn.Linear(
            HIDDEN_SIZE,
            HIDDEN_SIZE
        )

        # ----------------------------------------------------
        # MLP
        # ----------------------------------------------------

        self.intermediate = nn.Module()

        self.intermediate.dense = nn.Linear(
            HIDDEN_SIZE,
            3072
        )

        self.output = nn.Module()

        self.output.dense = nn.Linear(
            3072,
            HIDDEN_SIZE
        )

        # ----------------------------------------------------
        # LayerNorm
        # ----------------------------------------------------

        self.layernorm_before = nn.LayerNorm(
            HIDDEN_SIZE
        )

        self.layernorm_after = nn.LayerNorm(
            HIDDEN_SIZE
        )

        # ----------------------------------------------------
        # Temporal Branch
        # ----------------------------------------------------

        self.temporal_layernorm = nn.LayerNorm(
            HIDDEN_SIZE
        )

        self.temporal_attention = nn.Module()

        self.temporal_attention.attention = (
            TemporalSelfAttention()
        )

        self.temporal_attention.output = nn.Module()

        self.temporal_attention.output.dense = nn.Linear(
            HIDDEN_SIZE,
            HIDDEN_SIZE
        )

        self.temporal_dense = nn.Linear(
            HIDDEN_SIZE,
            HIDDEN_SIZE
        )

    def forward(self, x):

        # ====================================================
        # SPATIAL ATTENTION
        # ====================================================

        residual = x

        x_norm = self.layernorm_before(
            x
        )

        attention_output = (
            self.attention.attention(
                x_norm
            )
        )

        attention_output = (
            self.attention.output.dense(
                attention_output
            )
        )

        x = residual + attention_output

        # ====================================================
        # MLP
        # ====================================================

        residual = x

        x_norm = self.layernorm_after(
            x
        )

        x_norm = self.intermediate.dense(
            x_norm
        )

        x_norm = torch.relu(
            x_norm
        )

        x_norm = self.output.dense(
            x_norm
        )

        x = residual + x_norm

        # ====================================================
        # TEMPORAL ATTENTION
        # ====================================================

        residual = x

        x_norm = self.temporal_layernorm(
            x
        )

        temporal_output = (
            self.temporal_attention.attention(
                x_norm
            )
        )

        temporal_output = (
            self.temporal_attention.output.dense(
                temporal_output
            )
        )

        x = residual + temporal_output

        # ====================================================
        # TEMPORAL DENSE
        # ====================================================

        x = x + self.temporal_dense(
            x
        )

        return x


# ============================================================
# VIDEO EMBEDDINGS
# ============================================================

class VideoEmbeddings(nn.Module):

    def __init__(self):
        super().__init__()

        self.cls_token = nn.Parameter(
            torch.zeros(
                1,
                1,
                HIDDEN_SIZE
            )
        )

        self.position_embeddings = nn.Parameter(
            torch.zeros(
                1,
                197,
                HIDDEN_SIZE
            )
        )

        self.time_embeddings = nn.Parameter(
            torch.zeros(
                1,
                VIDEO_FRAMES,
                HIDDEN_SIZE
            )
        )

        self.patch_embeddings = nn.Module()

        self.patch_embeddings.projection = nn.Conv2d(
            3,
            HIDDEN_SIZE,
            kernel_size=PATCH_SIZE,
            stride=PATCH_SIZE
        )

    def forward(self, video):

        batch_size, frames, channels, height, width = (
            video.shape
        )

        video = video.reshape(
            batch_size * frames,
            channels,
            height,
            width
        )

        patches = self.patch_embeddings.projection(
            video
        )

        patches = patches.flatten(
            2
        )

        patches = patches.transpose(
            1,
            2
        )

        patches = patches.reshape(
            batch_size,
            frames,
            196,
            HIDDEN_SIZE
        )

        cls = self.cls_token.expand(
            batch_size,
            frames,
            -1,
            -1
        )

        tokens = torch.cat(
            [
                cls,
                patches
            ],
            dim=2
        )

        tokens = (
            tokens
            + self.position_embeddings
        )

        time = self.time_embeddings[
            :,
            :frames,
            :
        ]

        time = time.unsqueeze(
            2
        )

        tokens = tokens + time

        tokens = tokens.reshape(
            batch_size,
            frames * 197,
            HIDDEN_SIZE
        )

        return tokens


# ============================================================
# VIDEO ENCODER
# ============================================================

class VideoEncoder(nn.Module):

    def __init__(self):
        super().__init__()

        self.embeddings = VideoEmbeddings()

        self.encoder = nn.Module()

        self.encoder.layer = nn.ModuleList(
            [
                VideoTransformerLayer()
                for _ in range(VIDEO_LAYERS)
            ]
        )

        self.layernorm = nn.LayerNorm(
            HIDDEN_SIZE
        )

    def forward(self, video):

        x = self.embeddings(
            video
        )

        for layer in self.encoder.layer:

            x = layer(x)

        x = self.layernorm(
            x
        )

        return x


# ============================================================
# POSE ENCODER
# ============================================================

class PoseEncoder(nn.Module):

    def __init__(self):
        super().__init__()

        self.fc_in = nn.Linear(
            POSE_FEATURES,
            HIDDEN_SIZE
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=HIDDEN_SIZE,
            nhead=12,
            dim_feedforward=POSE_FF,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=POSE_LAYERS
        )

    def forward(self, x):

        x = self.fc_in(
            x
        )

        x = self.transformer(
            x
        )

        return x


# ============================================================
# GATED FUSION
# ============================================================

class GatedFusion(nn.Module):

    def __init__(self):
        super().__init__()

        self.visual_gate = nn.Linear(
            HIDDEN_SIZE * 2,
            HIDDEN_SIZE
        )

        self.pose_gate = nn.Linear(
            HIDDEN_SIZE * 2,
            HIDDEN_SIZE
        )

        self.out_proj = nn.Linear(
            HIDDEN_SIZE * 2,
            HIDDEN_SIZE
        )

    def forward(
        self,
        visual,
        pose
    ):

        combined = torch.cat(
            [
                visual,
                pose
            ],
            dim=-1
        )

        visual_gate = torch.sigmoid(
            self.visual_gate(
                combined
            )
        )

        pose_gate = torch.sigmoid(
            self.pose_gate(
                combined
            )
        )

        gated_visual = (
            visual_gate * visual
        )

        gated_pose = (
            pose_gate * pose
        )

        fused = torch.cat(
            [
                gated_visual,
                gated_pose
            ],
            dim=-1
        )

        return self.out_proj(
            fused
        )


# ============================================================
# SENTENCE MODEL
# ============================================================

class SentenceModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.video_encoder = VideoEncoder()

        self.pose_encoder = PoseEncoder()

        self.fusion = GatedFusion()

        self.dim_mapper = nn.Linear(
            HIDDEN_SIZE,
            HIDDEN_SIZE
        )

        t5_config = T5Config(
            vocab_size=T5_VOCAB_SIZE,
            d_model=HIDDEN_SIZE,
            d_ff=T5_FF,
            num_layers=T5_LAYERS,
            num_decoder_layers=T5_LAYERS,
            num_heads=T5_HEADS,
            dropout_rate=0.1,
            feed_forward_proj="relu",
            pad_token_id=0,
            eos_token_id=1,
            decoder_start_token_id=0
        )

        self.text_decoder = T5ForConditionalGeneration(
            t5_config
        )

    # ========================================================
    # FORWARD
    # ========================================================

    def forward(
        self,
        video,
        pose,
        attention_mask=None
    ):

        # ----------------------------------------------------
        # VIDEO
        # ----------------------------------------------------

        visual_tokens = self.video_encoder(
            video
        )

        batch_size = visual_tokens.size(0)

        # ----------------------------------------------------
        # (B, 1576, 768)
        # ->
        # (B, 8, 197, 768)
        # ----------------------------------------------------

        visual_tokens = visual_tokens.reshape(
            batch_size,
            VIDEO_FRAMES,
            197,
            HIDDEN_SIZE
        )

        # ----------------------------------------------------
        # CLS TOKEN FROM EACH FRAME
        # ----------------------------------------------------

        visual = visual_tokens[
            :,
            :,
            0,
            :
        ]

        # ----------------------------------------------------
        # POSE
        # ----------------------------------------------------

        pose = self.pose_encoder(
            pose
        )

        # ----------------------------------------------------
        # FUSION
        # ----------------------------------------------------

        fused = self.fusion(
            visual,
            pose
        )

        # ----------------------------------------------------
        # DIMENSION MAPPER
        # ----------------------------------------------------

        fused = self.dim_mapper(
            fused
        )

        # ----------------------------------------------------
        # T5 ENCODER
        # ----------------------------------------------------

        encoder_outputs = self.text_decoder.encoder(
            inputs_embeds=fused,
            attention_mask=attention_mask
        )

        return encoder_outputs