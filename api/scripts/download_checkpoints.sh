#!/usr/bin/env bash
# Download the public SAM / SAM2.1 checkpoints into weights/.
#
#   api/scripts/download_checkpoints.sh            # SAM ViT-B, SAM2.1 Tiny, SAM2.1 B+
#   api/scripts/download_checkpoints.sh --all      # also SAM ViT-H (2.4 GB)
#
# SAMUS and MedSAM checkpoints are not publicly downloadable by URL; copy them in by hand:
#   weights/samus/SAMUS.pth
#   weights/medsam/medsam_vit_b.pth
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
W="${MAL_WEIGHTS_DIR:-$ROOT/weights}"

fetch() {  # fetch <url> <dest>
  local url="$1" dest="$2"
  if [[ -s "$dest" ]]; then echo "✓ $dest (exists)"; return; fi
  mkdir -p "$(dirname "$dest")"
  echo "↓ $url"
  curl -fsSL --retry 3 -o "$dest.part" "$url" && mv "$dest.part" "$dest"
  echo "✓ $dest"
}

fetch https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth                "$W/sam/sam_vit_b_01ec64.pth"
fetch https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt       "$W/sam2/sam2.1_hiera_tiny.pt"
fetch https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt  "$W/sam2/sam2.1_hiera_base_plus.pt"

if [[ "${1:-}" == "--all" ]]; then
  fetch https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth              "$W/sam/sam_vit_h_4b8939.pth"
fi

mkdir -p "$W/samus" "$W/medsam"
echo
echo "Manual checkpoints (place if you have them):"
for f in samus/SAMUS.pth medsam/medsam_vit_b.pth; do
  [[ -s "$W/$f" ]] && echo "  ✓ weights/$f" || echo "  ✗ weights/$f  (missing)"
done
