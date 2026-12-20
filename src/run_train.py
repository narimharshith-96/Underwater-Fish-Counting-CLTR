"""Single-process train/eval driver for the OFFICIAL CLTR model.

This file is NOT part of the official release. The official train_distributed.py
requires torch.distributed + mmcv + nni (for multi-GPU cluster training). This script
builds the exact same model/matcher/criterion (Networks.CDETR.build_model, patched only
for device-portability -- see patched_official/README below) and runs an ordinary
single-process training loop, so the architecture can be inspected/run on one GPU or
CPU. No modeling logic is changed.

Usage (after running adapted/prepare_generic.py and adapted/make_npydata_generic.py):

    python run_train.py --train_npy ./npydata/shanghaitech_a_train.npy \
                         --val_npy   ./npydata/shanghaitech_a_val.npy \
                         --epochs 300 --batch_size 8 --crop_size 128
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "patched_official"))  # device-patched official code

_saved_argv, sys.argv = sys.argv, [sys.argv[0]]
from config import return_args as official_args  # noqa: E402  (official Namespace, defaults only)
sys.argv = _saved_argv

import dataset  # noqa: E402  (official dataset.py, unmodified logic)
from Networks.CDETR import build_model  # noqa: E402  (official model/matcher/criterion)


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train_npy", required=True)
    p.add_argument("--val_npy", required=True)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--test_per_epoch", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--crop_size", type=int, default=128)
    p.add_argument("--num_queries", type=int, default=500)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr_backbone", type=float, default=1e-5)
    p.add_argument("--threshold", type=float, default=0.35)
    p.add_argument("--min_num", type=int, default=-1)
    p.add_argument("--num_knn", type=int, default=4)
    p.add_argument("--scale_aug", action="store_true")
    p.add_argument("--no_kmo", action="store_true", help="ablation: regress (x,y) only, drop the knn channel (channel_point=2)")
    p.add_argument("--no_pretrained", action="store_true", help="skip ImageNet-pretrained backbone weights (e.g. offline smoke test)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--num_patch", type=int, default=1, help="crops taken per loaded image (official=1). >1 = more crops per expensive image load")
    p.add_argument("--accum", type=int, default=1, help="gradient accumulation steps (effective batch = batch_size*num_patch*accum)")
    p.add_argument("--lr_step", type=int, default=0, help="epoch at which lr is divided by 10 (official: 1200 of 1500); 0 = no drop")
    p.add_argument("--gray_aug", action="store_true", help="official RandomGrayscale augmentation")
    p.add_argument("--gray_p", type=float, default=0.1)
    p.add_argument("--clip", type=float, default=-1, help="grad-clip max norm; -1 = official train loop (no clipping)")
    p.add_argument("--max_iters", type=int, default=0, help="debug: stop each epoch after this many iterations")
    p.add_argument("--thr_sweep", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.3, 0.35, 0.5], help="extra thresholds reported at eval")
    p.add_argument("--out", default="./save_file/single_gpu")
    p.add_argument("--ckpt", help="resume (weights+optimizer+epoch) or eval checkpoint")
    p.add_argument("--init_weights", help="transfer-learning init (e.g. the official NWPU-trained CLTR 'video_model.pth'): loads matching weights only, epoch counter starts at 0")
    p.add_argument("--eval_only", action="store_true")
    p.add_argument("--save_predictions", help="if set with --eval_only, write per-image (fname,gt,pred,abs_err) to this CSV path")
    return p.parse_args()


def build_official_args(cli):
    """Fill in the official Namespace's fields the way train_distributed.py would, then
    return both the Namespace (model needs attribute access) and its dict twin (dataset.py
    and the training loop use dict access -- this mirrors config.py's own `args`/`return_args`
    split, see train_distributed.py's `vars(merge_parameter(...))`)."""
    a = official_args
    a.batch_size, a.crop_size, a.num_queries = cli.batch_size, cli.crop_size, cli.num_queries
    a.lr, a.lr_backbone, a.threshold = cli.lr, cli.lr_backbone, cli.threshold
    a.min_num, a.num_knn = cli.min_num, cli.num_knn
    a.scale_aug, a.epochs, a.workers = cli.scale_aug, cli.epochs, cli.workers
    a.channel_point = 2 if cli.no_kmo else 3          # <-- the KMO on/off switch (see README)
    a.set_cost_point = a.point_loss_coef = 5           # keep matcher/loss cost weights in sync
    a.device = "cuda" if torch.cuda.is_available() else "cpu"
    a.pretrained_backbone = not cli.no_pretrained
    a.num_patch = cli.num_patch
    a.gray_aug, a.gray_p = cli.gray_aug, cli.gray_p
    a.distributed = False
    a.local_rank = 0
    d = vars(a).copy()
    return a, d


def collate(batch):
    imgs, targets = [], []
    for _, sub_imgs, sub_targets in batch:
        imgs.extend(sub_imgs)
        targets.extend(sub_targets)
    return torch.stack(imgs, 0), targets


def make_transform(gray_p=0.0):
    return transforms.Compose([
        transforms.RandomGrayscale(p=gray_p),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


@torch.no_grad()
def evaluate(model, val_list, a_dict, device, verbose=False, thr_list=(), max_images=0):
    """Same counting rule as official/test.py validate() (top-(num_patches*Q) scores, count those
    above threshold). Returns (mae, mse, nae, per_image, extra) where `extra` holds
      - 'sweep': {thr: (mae, mse, nae)} for every extra threshold (tuned on VAL only!)
      - 'maxprob': mean over images of the largest sigmoid score (diagnostic: ~0.01 => classifier never learned)
    NAE = mean(|pred-gt| / max(gt,1)) -- standard NWPU-Crowd convention (verify against the paper's text).
    """
    model.eval()
    ds = dataset.listDataset(val_list, None, shuffle=False, transform=make_transform(), args=a_dict, train=False)
    thrs = sorted(set([a_dict["threshold"], *thr_list]))
    err = {t: [] for t in thrs}; nae = {t: [] for t in thrs}
    per_image, maxp = [], []
    n = len(ds) if not max_images else min(max_images, len(ds))
    for i in range(n):
        fname, img, kpoint, _, _ = ds[i]
        if len(img.shape) == 3:
            img = img.unsqueeze(0)
        out = model(img.to(device))
        prob = out["pred_logits"].sigmoid().reshape(1, -1)
        gt = kpoint.sum().item()
        maxp.append(prob.max().item())

        # Match the official CLTR test rule: retain the top (patches * queries)
        # scores from the two-class output, then count scores above threshold.
        num_patches = int(img.shape[0])
        top_k = min(num_patches * int(a_dict["num_queries"]), prob.shape[1])
        top_scores = torch.topk(prob, k=top_k, dim=1).values[0]

        base_pred = 0
        for t in thrs:
            c = int((top_scores > t).sum().item())
            err[t].append(abs(c - gt))
            nae[t].append(abs(c - gt) / max(gt, 1.0))
            if t == a_dict["threshold"]:
                base_pred = c
                per_image.append((fname, gt, c, abs(c - gt)))
        if verbose and i % 100 == 0:
            print(f"  [{i}/{n}] {fname} gt={gt:.0f} pred={base_pred} "
                  f"maxprob={maxp[-1]:.4f}", flush=True)
    stat = lambda t: (float(np.mean(err[t])), math.sqrt(float(np.mean(np.square(err[t])))), float(np.mean(nae[t])))
    base = stat(a_dict["threshold"])
    extra = {"sweep": {t: stat(t) for t in thrs}, "maxprob": float(np.mean(maxp))}
    return base[0], base[1], base[2], per_image, extra


def print_extra(extra):
    print(f"   mean max-score={extra['maxprob']:.3f} | threshold sweep (MAE/MSE/NAE): " +
          " ".join(f"[{t:g}: {m:.1f}/{q:.1f}/{n:.3f}]" for t, (m, q, n) in extra["sweep"].items()), flush=True)


def main():
    cli = get_args()
    official_ns, a_dict = build_official_args(cli)
    device = torch.device(a_dict["device"])
    os.makedirs(cli.out, exist_ok=True)

    model, criterion, _ = build_model(official_ns)
    model.to(device)
    start_epoch = 0
    if cli.init_weights:
        sd = torch.load(cli.init_weights, map_location="cpu")
        sd = sd.get("state_dict", sd)
        sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
        own = model.state_dict()
        ok = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
        skipped = [k for k in sd if k not in ok]
        model.load_state_dict(ok, strict=False)
        print(f"init_weights: loaded {len(ok)}/{len(own)} tensors from {cli.init_weights}; skipped {len(skipped)} "
              f"(e.g. {skipped[:3]}). If 'loaded' is far below {len(own)}, --num_queries probably differs from the checkpoint's.")
    if cli.ckpt:
        ckpt = torch.load(cli.ckpt, map_location="cpu")
        model.load_state_dict(ckpt["state_dict"], strict=False)
        start_epoch = ckpt.get("epoch", 0)
        print(f"resumed weights from {cli.ckpt} (checkpoint was at epoch {start_epoch})")

    train_list = np.load(cli.train_npy, allow_pickle=True).tolist()
    val_list = np.load(cli.val_npy, allow_pickle=True).tolist()

    if cli.eval_only:
        mae, mse, nae, per_image, extra = evaluate(model, val_list, a_dict, device, verbose=True, thr_list=cli.thr_sweep)
        print(f"eval: MAE={mae:.2f} MSE={mse:.2f} NAE={nae:.4f}  (n={len(per_image)} images, thr={a_dict['threshold']})")
        print_extra(extra)
        if cli.save_predictions:
            import csv
            with open(cli.save_predictions, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["fname", "gt_count", "pred_count", "abs_error"])
                w.writerows(per_image)
            print(f"per-image predictions written to {cli.save_predictions}")
        return

    train_set = dataset.listDataset(train_list, cli.out, shuffle=True, transform=make_transform(cli.gray_p if cli.gray_aug else 0.0), train=True, args=a_dict)
    loader = torch.utils.data.DataLoader(train_set, batch_size=cli.batch_size, shuffle=True,
                                          num_workers=cli.workers, collate_fn=collate, drop_last=True)

    opt = torch.optim.Adam(model.parameters(), lr=a_dict["lr"], weight_decay=a_dict["weight_decay"])
    if cli.ckpt and "optimizer" in ckpt:
        try:
            opt.load_state_dict(ckpt["optimizer"])
        except Exception as e:
            print("could not restore optimizer state:", e)
    best = ckpt.get("best", 1e9) if cli.ckpt else 1e9
    if start_epoch >= cli.epochs:
        print(f"checkpoint epoch ({start_epoch}) >= --epochs ({cli.epochs}); nothing to do. Raise --epochs.")
        return

    def save(name, ep):
        torch.save({"epoch": ep, "state_dict": model.state_dict(), "optimizer": opt.state_dict(), "best": best},
                   os.path.join(cli.out, name))

    for ep in range(start_epoch + 1, cli.epochs + 1):
        lr_now = a_dict["lr"] * (0.1 if (cli.lr_step and ep > cli.lr_step) else 1.0)
        for g in opt.param_groups:
            g["lr"] = lr_now
        model.train()
        t0, run, ce, pt = time.time(), [], [], []
        opt.zero_grad()
        for it, (img, targets) in enumerate(loader):
            out = model(img.to(device))
            loss_dict = criterion(out, targets)
            loss = sum(loss_dict[k] * criterion.weight_dict[k] for k in loss_dict if k in criterion.weight_dict)
            (loss / cli.accum).backward()
            if (it + 1) % cli.accum == 0:
                if cli.clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), cli.clip)
                opt.step()
                opt.zero_grad()
            run.append(loss.item())
            ce.append(loss_dict["loss_ce"].item()); pt.append(loss_dict["loss_point"].item())
            if cli.max_iters and it + 1 >= cli.max_iters:
                break
        print(f"epoch {ep}/{cli.epochs}  loss={np.mean(run):.4f} (ce={np.mean(ce):.3f} point={np.mean(pt):.4f}) lr={lr_now:.1e} ({time.time() - t0:.0f}s)", flush=True)

        if ep % cli.test_per_epoch == 0 or ep == cli.epochs:
            mae, mse, nae, _, extra = evaluate(model, val_list, a_dict, device, thr_list=cli.thr_sweep)
            print(f"   eval: MAE={mae:.2f} MSE={mse:.2f} NAE={nae:.4f}", flush=True)
            print_extra(extra)
            if mae < best:
                best = mae
                save("best.pth", ep)
            save("last.pth", ep)
    save("last.pth", cli.epochs)


if __name__ == "__main__":
    main()
