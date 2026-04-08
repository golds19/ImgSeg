import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.cluster import KMeans
import segmentation_models_pytorch as smp

# ── Configuration ─────────────────────────────────────────────────────────────
IMAGE_PATH      = "Data2/people.jpg"
ENCODER         = "resnet34"
ENCODER_WEIGHTS = "imagenet"
N_CLUSTERS       = 6
DECODER_CHANNELS = (256, 128, 128, 64, 64)  # last value = extracted feature channels; try 32 or 64
MAX_IMAGE_SIZE   = 1024  # resize longest side to this before processing
DEVICE          = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_image(path: str) -> np.ndarray:
    img_bgr = cv2.imread(path)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not open image: {path}")
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def build_transform() -> A.Compose:
    params = smp.encoders.get_preprocessing_params(ENCODER, ENCODER_WEIGHTS)
    return A.Compose([
        A.LongestMaxSize(max_size=MAX_IMAGE_SIZE),
        A.PadIfNeeded(
            min_height=None,
            min_width=None,
            pad_height_divisor=32,
            pad_width_divisor=32,
            border_mode=cv2.BORDER_CONSTANT,
        ),
        A.Normalize(mean=params["mean"], std=params["std"]),
        ToTensorV2(),
    ])


def preprocess(img_rgb: np.ndarray, transform: A.Compose) -> torch.Tensor:
    tensor = transform(image=img_rgb)["image"].unsqueeze(0).float()
    return tensor.to(DEVICE)


def extract_decoder_features(model: smp.Unet, tensor: torch.Tensor):
    with torch.no_grad():
        enc_features   = model.encoder(tensor)
        decoder_output = model.decoder(enc_features)  # [1, C, H, W]
    B, C, H, W = decoder_output.shape
    features_flat = (
        decoder_output.squeeze(0)       # [C, H, W]
        .permute(1, 2, 0)               # [H, W, C]
        .cpu()
        .numpy()
        .reshape(H * W, C)              # [H*W, C]
    )
    return features_flat, (H, W)


def run_kmeans(features: np.ndarray, spatial_shape: tuple) -> np.ndarray:
    H, W = spatial_shape
    kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init="auto")
    labels = kmeans.fit_predict(features)
    return labels.reshape(H, W)


def visualize(img_rgb: np.ndarray, mask: np.ndarray):
    orig_h, orig_w = img_rgb.shape[:2]
    mask_resized = cv2.resize(
        mask.astype(np.uint8),
        (orig_w, orig_h),
        interpolation=cv2.INTER_NEAREST,
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    axes[0].imshow(img_rgb)
    axes[0].set_title("Original Image", fontsize=14)
    axes[0].axis("off")

    cmap = plt.get_cmap("tab10", N_CLUSTERS)
    im = axes[1].imshow(mask_resized, cmap=cmap, vmin=0, vmax=N_CLUSTERS - 1)
    axes[1].set_title(f"Segmentation Mask (K={N_CLUSTERS})", fontsize=14)
    axes[1].axis("off")
    plt.colorbar(im, ax=axes[1], ticks=range(N_CLUSTERS), label="Cluster ID")

    plt.tight_layout()
    out_path = "Data/segmentation_result.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {out_path}")
    plt.show()


def main():
    print(f"Device: {DEVICE}")

    print(f"[1/5] Loading image: {IMAGE_PATH}")
    img_rgb = load_image(IMAGE_PATH)
    print(f"      Shape: {img_rgb.shape}")

    print(f"[2/5] Building UNet ({ENCODER} + {ENCODER_WEIGHTS})")
    model = smp.Unet(
        encoder_name=ENCODER,
        encoder_weights=ENCODER_WEIGHTS,
        in_channels=3,
        classes=N_CLUSTERS,
        decoder_channels=DECODER_CHANNELS,
    ).to(DEVICE).eval()

    print("[3/5] Preprocessing image")
    transform = build_transform()
    tensor = preprocess(img_rgb, transform)
    print(f"      Tensor shape: {tuple(tensor.shape)}")

    print("[4/5] Extracting decoder features")
    features_flat, spatial_shape = extract_decoder_features(model, tensor)
    print(f"      Features: {features_flat.shape}  spatial: {spatial_shape}")

    print(f"[5/5] Running KMeans (K={N_CLUSTERS})")
    mask = run_kmeans(features_flat, spatial_shape)

    print("Visualizing results")
    visualize(img_rgb, mask)


if __name__ == "__main__":
    main()
