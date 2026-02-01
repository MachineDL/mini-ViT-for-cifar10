import torch
import torch.nn as nn
from patch_embedding import PatchEmbedding
from transformer_block import TransformerBlock
from vit_embedding import ViTEmbedding


class VisionTransformer(nn.Module):
    def __init__(
        self,
        img_size=32,
        path_size=4,
        embed_dim=64,
        depth=4,
        num_heads=4,
        num_classes=10
    ):
        super().__init__()
        self.patch_embed = PatchEmbedding(
            img_size, path_size, 3, embed_dim
        )
        num_patches = self.patch_embed.num_patches
        self.embedding = ViTEmbedding(num_patches, embed_dim)
        
        self.blocks = nn.Sequential(
            *[TransformerBlock(embed_dim, num_heads) for _ in range(depth)]
        )
        
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
        
    def forward(self, x):
        x = self.patch_embed(x)
        x = self.embedding(x)
        x = self.blocks(x)
        x = self.norm(x)
        cls = x[:, 0]
        return self.head(cls)

if __name__ == "__main__":
    images = torch.randn(10, 3, 32, 32)
    model = VisionTransformer()
    output = model(images)
    print(output.shape)