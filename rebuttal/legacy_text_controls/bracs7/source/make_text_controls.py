import json
from pathlib import Path

import torch
import torch.nn.functional as F

src = Path(r"D:\bracs7\text feature")
out = Path(r"C:\Users\Administrator\Desktop\bracs7_conch_text_content_ablation\text_controls")
perm = torch.tensor([3, 4, 5, 6, 0, 1, 2], dtype=torch.long)
gen = torch.Generator().manual_seed(20260723)

for variant in ("random", "class_shuffled"):
    (out / variant).mkdir(parents=True, exist_ok=True)

summary = {
    "seed": 20260723,
    "class_order": ["N", "PB", "UDH", "FEA", "ADH", "DCIS", "IC"],
    "class_shuffle_perm": perm.tolist(),
    "shuffle_design": "distant severity-level mismatch; no class keeps its original or adjacent text prototype",
    "source": str(src),
    "files": [],
}

for scale in ("5x", "10x", "20x"):
    x = torch.load(src / f"bracs7_conch_text_features_{scale}.pt", map_location="cpu").float()
    random_x = F.normalize(torch.randn(x.shape, generator=gen), dim=-1)
    shuffled_x = x[perm].clone()

    random_path = out / "random" / f"bracs7_conch_text_features_{scale}.pt"
    shuffled_path = out / "class_shuffled" / f"bracs7_conch_text_features_{scale}.pt"
    torch.save(random_x, random_path)
    torch.save(shuffled_x, shuffled_path)

    summary["files"].append({
        "scale": scale,
        "source_shape": list(x.shape),
        "source_mean_norm": float(x.norm(dim=-1).mean()),
        "random_path": str(random_path),
        "random_mean_norm": float(random_x.norm(dim=-1).mean()),
        "class_shuffled_path": str(shuffled_path),
        "class_shuffled_mean_norm": float(shuffled_x.norm(dim=-1).mean()),
    })

(out / "text_control_meta.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2),
    encoding="utf-8",
)
print(json.dumps(summary, ensure_ascii=False, indent=2))
