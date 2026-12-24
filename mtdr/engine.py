
"""MTDR conducts pixel-by-pixel training,
updates teacher pseudo-labels after each epoch,
and saves prediction results.
"""

import os
import shutil

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from .data import load_ground_truth
from .metrics import binary_metrics, error_rgb
from .model import Student, make_teacher, update_teacher
from .scoring import infer, threshold_score
from datetime import datetime

# ==================== CHUNK Configuration ====================
Chunk_chose = True   # True: Enable chunking; False: Disable chunking
CHUNK = 8192         # Number of pixels processed per chunk
# =============================================================

IMAGE_TYPES = ("change_map", "difference", "error_map")


def setup(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def perturb(clean, modality, eta):
    # Modality-asymmetric perturbations without clipping.
    scale = 0.5 if modality == "sar" else 0.1
    return clean + scale * eta * torch.randn_like(clean)


def train_epoch(student, teacher, optimizer, x1, x2, modalities, guidance,
                eta, gamma, alpha_max, epoch):
    """
    Full-image training with optional chunked gradient accumulation.

    Chunk_chose = True:
        Process pixels in chunks and accumulate gradients.

    Chunk_chose = False:
        Process all pixels in a single forward/backward pass.

    Both modes perform one AdamW update and one EMA update
    per epoch.
    """
    student.train()
    device = x1.device

    labels = torch.as_tensor(
        guidance["labels"].ravel(),
        dtype=torch.float32,
        device=device
    )

    weights = torch.as_tensor(
        guidance["weights"].ravel(),
        dtype=torch.float32,
        device=device
    )

    optimizer.zero_grad(set_to_none=True)

    # Select the number of pixels processed in each block.
    if Chunk_chose:
        if CHUNK <= 0:
            raise ValueError("CHUNK must be greater than zero.")
        block_size = CHUNK
    else:
        block_size = len(x1)

    total_loss = torch.zeros((), device=device)

    # Forward propagation and gradient accumulation.
    for first in range(0, len(x1), block_size):

        idx = slice(first, first + block_size)

        a = x1[idx]
        b = x2[idx]

        # Modality-asymmetric perturbations.
        noisy_a = perturb(a, modalities[0], eta)
        noisy_b = perturb(b, modalities[1], eta)

        # Student forward propagation.
        rec1, rec2, logits = student(noisy_a, noisy_b)

        # Reconstruction loss.
        rec = 0.5 * (
            F.mse_loss(rec1, a) +
            F.mse_loss(rec2, b)
        )

        # Confidence-weighted pseudo-label loss.
        bce = F.binary_cross_entropy_with_logits(
            logits,
            labels[idx],
            reduction="none"
        )

        # Total loss.
        loss = rec + gamma * (weights[idx] * bce).mean()

        # Scale the chunk loss to obtain the full-image mean.
        loss = loss * (len(a) / len(x1))

        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss.")

        # Accumulate gradients without updating the parameters.
        loss.backward()

        total_loss += loss.detach()

    # One AdamW parameter update per epoch.
    optimizer.step()

    # One EMA teacher update per epoch.
    update_teacher(teacher, student.encoder, epoch, alpha_max)

    return total_loss.item()


def prepare_output(output, epochs):
    folder = output / "epochs"
    folder.mkdir(parents=True, exist_ok=True)

    for kind in IMAGE_TYPES:
        for epoch in range(1, epochs + 1):
            (
                folder / f"epoch_{epoch:03d}_{kind}.png"
            ).unlink(missing_ok=True)

        for tag in ("best", "final"):
            (
                output / f"{tag}_{kind}.png"
            ).unlink(missing_ok=True)


def save_epoch(output, epoch, result, gt, loss, steps, changed, log):
    pred = result["labels"]
    metrics = binary_metrics(pred, gt)

    prefix = output / "epochs" / f"epoch_{epoch:03d}"

    change = pred.astype(np.uint8) * 255
    diff = np.rint(
        result["normalized"] * 255
    ).astype(np.uint8)

    for kind, data in zip(
        IMAGE_TYPES,
        (change, diff, error_rgb(pred, gt))
    ):
        Image.fromarray(data).save(
            f"{prefix}_{kind}.png",
            compress_level=2
        )

    f1_q, f1_r = [
        binary_metrics(
            threshold_score(result[k])[1], gt
        )["F1"]
        for k in ("q", "r")
    ]

    kc = (
        "N/A"
        if metrics["KC"] is None
        else f"{metrics['KC']:.4f}"
    )

    log.write(
        f"{epoch}\t\t"
        f"{loss:.4f}\t"
        f"{metrics['F1']:.4f}\t"
        f"{metrics['OA']:.4f}\t"
        f"{kc}\t"
        f"{metrics['Precision']:.4f}\t"
        f"{metrics['Recall']:.4f}\n"
    )

    log.flush()

    return metrics["F1"]


def copy_images(output, epoch, tag):
    for kind in IMAGE_TYPES:
        source = (
            output / "epochs" /
            f"epoch_{epoch:03d}_{kind}.png"
        )

        shutil.copyfile(
            source,
            output / f"{tag}_{kind}.png"
        )


def train(scene, output, epochs, seed, lr, alpha_max,
          k, eta_max, rpca_lambda, gamma):

    device = setup(seed)

    channels = scene.x1.shape[-1]

    x1, x2 = [
        torch.from_numpy(
            x.reshape(-1, channels)
        ).to(device)
        for x in (scene.x1, scene.x2)
    ]

    print(
        f"Device: {device} | "
        f"Shape: {scene.x1.shape} | "
        f"Superpixels: {scene.labels.max() + 1}",
        flush=True
    )

    print(
        f"Chunk enabled: {Chunk_chose} | "
        f"Chunk size: {CHUNK if Chunk_chose else 'Full image'}",
        flush=True
    )
    print(
        f"Training Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        flush=True
    )

    # Initialize student and teacher networks.
    student = Student(channels).to(device)
    teacher = make_teacher(student)

    optimizer = torch.optim.AdamW(
        student.parameters(),
        lr=lr,
        weight_decay=1e-4
    )

    def predict():
        return infer(
            teacher,
            x1,
            x2,
            scene.labels,
            rpca_lambda
        )

    # Initial teacher pseudo-labels.
    guidance = predict()

    # Ground truth is used only for evaluation.
    gt = load_ground_truth(scene)

    prepare_output(output, epochs)

    best_f1 = -1.0
    best_epoch = 0

    with (
        output / "01_results_save_scores.txt"
    ).open("w", encoding="utf-8") as log:

        log.write(
            f"# MTDR | {scene.name} | "
            f"seed={seed} | "
            f"epochs={epochs} | "
            f"{device} \n "
            
        )

        log.write(
            f"# AdamW lr={lr} | "
            f"alpha_max={alpha_max} | "
            f"k={k} | "
            f"eta_max={eta_max} | "
            f"lambda={rpca_lambda} | "
            f"gamma={gamma} | "
            f"update=full_image\n"
        )

        log.write(
            f"# Chunk_chose={Chunk_chose} | "
            f"CHUNK={CHUNK if Chunk_chose else 'Full image'}\n"
        )

        log.write(
            "# Primary score: q*(1+r). "
            "GT is only used for metrics, "
            "error maps and best images.\n"
        )

        log.write(
            "epoch\tloss\tF1\t\tOA\t\tKC\t\tPre\t\tRecall\n"
        )

        log.flush()

        # ==================== Training Loop ====================
        for epoch in range(1, epochs + 1):

            eta = min(eta_max, k * epoch)

            # Train student and update EMA teacher.
            loss = train_epoch(
                student,
                teacher,
                optimizer,
                x1,
                x2,
                scene.modalities,
                guidance,
                eta,
                gamma,
                alpha_max,
                epoch
            )

            # Update teacher pseudo-labels after each epoch.
            old_labels = guidance["labels"]

            guidance = predict()

            changed = int(
                np.count_nonzero(
                    old_labels != guidance["labels"]
                )
            )

            # Calculate metrics and save images.
            f1 = save_epoch(
                output,
                epoch,
                guidance,
                gt,
                loss,
                1,
                changed,
                log
            )

            # Save best prediction images.
            if f1 > best_f1:
                best_f1 = f1
                best_epoch = epoch

                copy_images(
                    output,
                    epoch,
                    "best"
                )

            if epoch % 10 == 0 or epoch == epochs:
                print(
                    f"{scene.name} | "
                    f"epoch {epoch:02d}/{epochs} | "
                    f"loss={loss:.4f} |"
                    f"F1: {f1:.4f} ",
                   
                    flush=True
                )
            else:
                print(
                f"{scene.name} | "
                f"epoch {epoch:02d}/{epochs} | "
                f"loss={loss:.4f}",
                flush=True
            )

        # =======================================================

        # Save final prediction images.
        copy_images(
            output,
            epochs,
            "final"
        )

        log.write(
            f"# Final epoch: {epochs} | "
            f"F1: {f1:.8f}\n"
        )

        log.write(
            f"# Best epoch by GT F1: {best_epoch} | "
            f"F1: {best_f1:.8f}\n"
        )

    print(
        f"Saved {output}",
        flush=True
    )
