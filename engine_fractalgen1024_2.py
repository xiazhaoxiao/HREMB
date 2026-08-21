import math
import sys
import os
import time
import shutil
from typing import Iterable

import torch
import torch.nn as nn
import numpy as np
import cv2

import util.misc as misc
import util.lr_sched as lr_sched
import torch_fidelity
import torchvision.utils as vutils
from torchvision.utils import save_image
import torchvision
import util.log_custom as customlog
import torchvision.transforms as transforms
from util.crop import resize_img,center_crop_arr
from tqdm import tqdm
from PIL import Image
import gc
import random
              
def train_one_epoch(model, data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, loss_scaler, log_writer=None, args=None):
    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    metric_logger.add_meter('criter_loss', misc.SmoothedValue(window_size=20, fmt='{value:.4f}'))

    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 20
    optimizer.zero_grad()
    

    if log_writer is not None:
        print('log_dir: {}'.format(log_writer.log_dir))

    for data_iter_step, data in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        # per iteration (instead of per epoch) lr scheduler
        lr_sched.adjust_learning_rate(optimizer, data_iter_step / len(data_loader) + epoch, args)
        content_imgs = data['content']
        gt = data['gt']
        res_imgs = data['res']
        content_full = data['content_scaled_full']
        neighbors_res = data['neighbors_res']
        abs_pos = data['abs_pos']
    
        content_imgs = content_imgs.to(device, non_blocking=True)
        gt = gt.to(device, non_blocking=True)
        res_imgs = res_imgs.to(device, non_blocking=True)
        content_full = content_full.to(device, non_blocking=True)
        abs_pos = abs_pos.to(device, non_blocking=True)
        neighbors_res = neighbors_res.to(device, non_blocking=True)

        # forward
        with torch.cuda.amp.autocast():
            allloss, loss = model(res_imgs, 
                                  content_imgs, 
                                  gt, 
                                  content_full, 
                                  neighbors_res = neighbors_res, 
                                  abs_pos = abs_pos)
        total_loss = allloss
        
        loss_value = total_loss.item()
        metric_logger.update(criter_loss=loss.item())
        
        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(1)

        loss_scaler(total_loss, optimizer, clip_grad=args.grad_clip, parameters=model.parameters(), update_grad=True)
        optimizer.zero_grad()
        
        if log_writer is not None:
            epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
            if data_iter_step % 20 == 0:
                customlog.log_total_grad_norm(model, epoch_1000x, log_writer)#记录梯度整体梯度L2范数
                customlog.log_update_norm(model,optimizer,epoch_1000x,log_writer)
                customlog.log_grad_ratio(model,epoch_1000x,log_writer)
                customlog.log_topk_and_bottomk_grad_layers(model,epoch_1000x,log_writer,10)

        torch.cuda.synchronize()

        metric_logger.update(loss=loss_value)
        lr = optimizer.param_groups[0]["lr"]
        metric_logger.update(lr=lr)

        loss_value_reduce = misc.all_reduce_mean(loss_value)
        if log_writer is not None:
            # Use epoch_1000x as the x-axis in TensorBoard to calibrate curves.
            epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
            log_writer.add_scalar('train_loss', loss_value_reduce, epoch_1000x)
            log_writer.add_scalar('lr', lr, epoch_1000x)
          
    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}

def compute_nll(model: torch.nn.Module, data_loader: Iterable, device: torch.device, N: int):
    model.eval()
    metric_logger = misc.MetricLogger(delimiter="  ")
    header = ''
    print_freq = 20

    total_samples = 0
    total_bpd = 0.0

    for _, (samples, labels) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        samples = samples.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        loss = 0.0
        # Average multiple forward passes for a stable NLL estimate.
        for _ in range(N):
            with torch.cuda.amp.autocast():
                with torch.no_grad():
                    one_loss = model(samples, labels)
                    loss += one_loss
        loss /= N
        loss_value = loss.item()

        # convert loss to bits/dim
        bpd_value = loss_value / math.log(2)
        total_samples += samples.size(0)
        total_bpd += bpd_value * samples.size(0)

        torch.cuda.synchronize()
        metric_logger.update(bpd=bpd_value)

    print("BPD: {:.5f}".format(total_bpd / total_samples))


def evaluate(model_without_ddp, args, epoch, batch_size=64, log_writer=None):
    model_without_ddp.eval()
    world_size = misc.get_world_size()
    local_rank = misc.get_rank()
    num_steps = args.num_images // (batch_size * world_size) + 1

    # Construct the folder name for saving generated images.
    save_folder = os.path.join(
        args.output_dir,
        "ariter{}-temp{}-{}cfg{}-filter{}-image{}".format(
            args.num_iter_list, args.temperature, args.cfg_schedule,
            args.cfg, args.filter_threshold, args.num_images
        )
    )
    if args.evaluate_gen:
        save_folder += "_evaluate"
    print("Save to:", save_folder)
    if misc.get_rank() == 0 and not os.path.exists(save_folder):
        os.makedirs(save_folder)

    # Ensure that the number of images per class is equal.
    class_num = args.class_num
    assert args.num_images % class_num == 0, "Number of images per class must be the same"
    class_label_gen_world = np.arange(0, class_num).repeat(args.num_images // class_num)
    class_label_gen_world = np.hstack([class_label_gen_world, np.zeros(50000)])

    used_time = 0.0
    gen_img_cnt = 0

    for i in range(num_steps):
        print("Generation step {}/{}".format(i, num_steps))

        start_idx = world_size * batch_size * i + local_rank * batch_size
        end_idx = start_idx + batch_size
        labels_gen = class_label_gen_world[start_idx:end_idx]
        labels_gen = torch.Tensor(labels_gen).long().cuda()

        torch.cuda.synchronize()
        start_time = time.time()

        # generation
        with torch.no_grad():
            with torch.cuda.amp.autocast():
                class_embedding = model_without_ddp.class_emb(labels_gen)
                if not args.cfg == 1.0:
                    # Concatenate fake latent for classifier-free guidance.
                    class_embedding = torch.cat(
                        [class_embedding, model_without_ddp.fake_latent.repeat(batch_size, 1)],
                        dim=0
                    )
                sampled_images = model_without_ddp.sample(
                    cond_list=[class_embedding for _ in range(args.num_conds)],
                    num_iter_list=[int(num_iter) for num_iter in args.num_iter_list.split(",")],
                    cfg=args.cfg, cfg_schedule=args.cfg_schedule,
                    temperature=args.temperature,
                    filter_threshold=args.filter_threshold,
                    fractal_level=0
                )

        # Measure generation speed (skip first batch).
        torch.cuda.synchronize()
        batch_time = time.time() - start_time
        if i >= 1:
            used_time += batch_time
            gen_img_cnt += batch_size
            print("Generating {} images takes {:.5f} seconds, {:.5f} sec per image".format(gen_img_cnt, used_time, used_time / gen_img_cnt))

        torch.distributed.barrier()

        # Denormalize images.
        pix_mean = torch.Tensor([0.485, 0.456, 0.406]).cuda().view(1, -1, 1, 1)
        pix_std = torch.Tensor([0.229, 0.224, 0.225]).cuda().view(1, -1, 1, 1)
        sampled_images = sampled_images * pix_std + pix_mean
        sampled_images = sampled_images.detach().cpu()

        # distributed save images
        for b_id in range(sampled_images.size(0)):
            img_id = i * sampled_images.size(0) * world_size + local_rank * sampled_images.size(0) + b_id
            if img_id >= args.num_images:
                break
            gen_img = np.round(np.clip(sampled_images[b_id].numpy().transpose([1, 2, 0]) * 255, 0, 255))
            gen_img = gen_img.astype(np.uint8)[:, :, ::-1]
            cv2.imwrite(os.path.join(save_folder, '{}.png'.format(str(img_id).zfill(5))), gen_img)

    torch.distributed.barrier()
    time.sleep(10)

    # compute FID and IS
    if log_writer is not None:
        if args.img_size == 64:
            fid_statistics_file = 'fid_stats/adm_in64_stats.npz'
        elif args.img_size == 256:
            fid_statistics_file = 'fid_stats/adm_in256_stats.npz'
        else:
            raise NotImplementedError
        metrics_dict = torch_fidelity.calculate_metrics(
            input1=save_folder,
            input2=None,
            fid_statistics_file=fid_statistics_file,
            cuda=True,
            isc=True,
            fid=True,
            kid=False,
            prc=False,
            verbose=False,
        )
        fid = metrics_dict['frechet_inception_distance']
        inception_score = metrics_dict['inception_score_mean']
        postfix = "_cfg{}".format(args.cfg)
        log_writer.add_scalar('fid{}'.format(postfix), fid, epoch)
        log_writer.add_scalar('is{}'.format(postfix), inception_score, epoch)
        print("FID: {:.4f}, Inception Score: {:.4f}".format(fid, inception_score))
        if not args.evaluate_gen:
            # remove temporal saving folder for online eval
            shutil.rmtree(save_folder)

    torch.distributed.barrier()
    time.sleep(10)
 
    
#4个邻居加overlap
@torch.no_grad()
def emb_gen_multi_model_1024(model_without_ddp, args, epoch, log_writer=None):
    """
    最终版：支持 overlap + 4邻居自回归 + 加权融合

    网格说明：
        patch_size = 64
        overlap = 8
        stride = patch_size - overlap = 56

        每个 patch 的坐标为：
            x0 = j * stride
            y0 = i * stride

    邻居：
        (-1, -1): 左上
        (-1,  0): 上
        (-1, +1): 右上
        ( 0, -1): 左

        必须保证数据来源于同一 overlap 网格
    """
    
    local_rank = misc.get_rank()
    world_size = misc.get_world_size()

    device = next(model_without_ddp.parameters()).device
    model_without_ddp.eval()

    val_origin_dir = args.val_origin_dir

    # ========= patch transform =========
    transform_patch = transforms.Compose([
        transforms.Lambda(lambda pil_image: resize_img(pil_image, (args.img_size, args.img_size))),
        transforms.ToTensor(),
    ])

    # ========= full image transform =========
    transform_full = transforms.ToTensor()

    # ========= normalization =========
    origin_normalize = args.origin_normalize
    res_normalize = args.res_normalize
    res_pix_mean = torch.tensor(args.res_normalize.mean, device=device).view(1, -1, 1, 1)
    res_pix_std  = torch.tensor(args.res_normalize.std,  device=device).view(1, -1, 1, 1)

    # ========= overlap settings =========
    patch_size = args.img_size  # 64
    overlap = 8
    stride = patch_size - overlap  # =56

    # ========= cosine window for blending =========
    def make_cosine_window(ps, device):
        t = torch.linspace(0, torch.pi, ps, device=device)
        w1d = 0.5 * (1 - torch.cos(t))
        w2d = torch.outer(w1d, w1d)
        return w2d

    win2d_gpu  = make_cosine_window(patch_size, device).unsqueeze(0)      # (1,H,W)
    win2d_cpu  = win2d_gpu.cpu()                                          # (1,H,W)

    # ========= collect validation images =========
    all_content_images = sorted([
        os.path.join(val_origin_dir, f)
        for f in os.listdir(val_origin_dir)
        if f.lower().endswith(('.png','.jpg','.jpeg'))
    ])

    local_content_images = all_content_images[local_rank::world_size]

    cfg = 1.0
    num_iter_list = [int(x) for x in args.num_iter_list.split(",")]
    max_batch = getattr(args, "gen_batch", 300)

    # ========= storage for each image =========
    full_inputs    = []   # (3,H,W)
    full_residuals = []   # (3,H,W)
    full_weights   = []   # (1,H,W)
    full_64_list   = []   # (1,3,64,64)
    content_cpu    = {}   # (img_idx,i,j) -> (3,64,64)
    patch_coords   = {}   # (img_idx,i,j) -> (x0,y0)
    grid_ws        = []
    grid_hs        = []
    Ws, Hs         = [], []

    # ========= preprocess all images =========
    tasks = []
    print(f"[Rank {local_rank}] Preprocessing {len(local_content_images)} images ...")

    for img_idx, path in enumerate(local_content_images):
        full_img = Image.open(path).convert("RGB")
        W, H = full_img.size

        Ws.append(W)
        Hs.append(H)

        grid_w = (W - patch_size) // stride + 1
        grid_h = (H - patch_size) // stride + 1
        grid_ws.append(grid_w)
        grid_hs.append(grid_h)

        # full input (for output)
        full_input = transform_full(full_img)
        full_inputs.append(full_input)

        # residual + weight maps
        full_residuals.append(torch.zeros_like(full_input))
        full_weights.append(torch.zeros(1, H, W))

        # full_64
        f64 = transform_patch(full_img).unsqueeze(0).to(device)
        f64 = origin_normalize(f64)
        full_64_list.append(f64)

        # pre-extract content patches from overlap grid
        for i in range(grid_h):
            for j in range(grid_w):
                x0 = j * stride
                y0 = i * stride
                patch = full_img.crop((x0, y0, x0 + patch_size, y0 + patch_size))
                patch_t = transform_patch(patch)  # (3,64,64)
                content_cpu[(img_idx, i, j)] = patch_t
                patch_coords[(img_idx, i, j)] = (x0, y0)

        # autoregressive order: top-left → bottom-right
        for i in range(grid_h):
            for j in range(grid_w):
                tasks.append((img_idx, i, j))

    # storage for generated residual patches
    generated_res = {}

    print(f"[Rank {local_rank}] Total patches to generate: {len(tasks)}")

    # ========= build per-image schedule =========
    per_img_tasks = [[] for _ in range(len(local_content_images))]
    for img_idx, i, j in tasks:
        per_img_tasks[img_idx].append((img_idx, i, j))

    max_steps = max(len(seq) for seq in per_img_tasks)

    # ========= autoregressive inference =========
    for step in tqdm(range(max_steps), desc=f"Rank {local_rank} sampling"):
        cur_step_tasks = []

        for img_idx in range(len(local_content_images)):
            seq = per_img_tasks[img_idx]
            if step < len(seq):
                cur_step_tasks.append(seq[step])

        if not cur_step_tasks:
            continue

        for start in range(0, len(cur_step_tasks), max_batch):
            batch_tasks = cur_step_tasks[start:start + max_batch]
            if len(batch_tasks) == 0:
                continue

            # prepare batch buffers
            B = len(batch_tasks)

            batch_content   = []
            batch_full64    = []
            batch_neighbors = []
            batch_abs_pos   = []
            batch_meta      = []

            for (img_idx, i, j) in batch_tasks:

                grid_w = grid_ws[img_idx]
                grid_h = grid_hs[img_idx]

                # current patch content (CPU → GPU normalized)
                patch_t = content_cpu[(img_idx, i, j)]
                content_img = origin_normalize(patch_t.unsqueeze(0).to(device))

                # =================== 4 neighbors (strict overlap grid) ===================
                neigh_offsets = [
                    (-1, -1),  # up-left
                    (-1,  0),  # up
                    (-1, +1),  # up-right
                    ( 0, -1),  # left
                ]

                neigh_imgs = []

                for di, dj in neigh_offsets:
                    ni = i + di
                    nj = j + dj
                    key = (img_idx, ni, nj)

                    if 0 <= ni < grid_h and 0 <= nj < grid_w and key in generated_res:
                        # ✔ 邻居 residual（推理中已经预测过）
                        n_res = generated_res[key]       # (3,64,64)
                    else:
                        # no neighbor → res = 0
                        n_res = torch.zeros(3, patch_size, patch_size)

                    neigh_imgs.append(n_res)

                neigh_stack = torch.stack(neigh_imgs, dim=0)  # (4,3,64,64)
                neigh_stack = res_normalize(neigh_stack.to(device))

                # abs_pos (optional)
                abs_pos = [j, i, grid_w, grid_h]

                # accumulate
                batch_content.append(content_img)
                batch_full64.append(full_64_list[img_idx])
                batch_neighbors.append(neigh_stack.unsqueeze(0))
                batch_abs_pos.append(abs_pos)
                batch_meta.append((img_idx, i, j))

            # ========= stack batch =========
            content_batch   = torch.cat(batch_content, dim=0)        # (B,3,64,64)
            full64_batch    = torch.cat(batch_full64, dim=0)         # (B,3,64,64)
            neighbors_batch = torch.cat(batch_neighbors, dim=0)      # (B,4,3,64,64)
            abs_pos_batch   = torch.tensor(batch_abs_pos, device=device, dtype=torch.int32)

            # ========= encode multi-branch features =========
            cond_list = model_without_ddp.multi_branch_encoder(
                content_patch=content_batch,
                neighbors_res=neighbors_batch,
                content_full=full64_batch,
            )

            # ========= fractal generation =========
            with torch.cuda.amp.autocast():
                pred_res = model_without_ddp.sample(
                    cond_list=cond_list,
                    num_iter_list=num_iter_list,
                    cfg=1.0,
                    cfg_schedule=args.cfg_schedule,
                    temperature=args.temperature,
                    filter_threshold=args.filter_threshold,
                    fractal_level=0,
                    visualize=True,
                ).detach()

            # remove normalization
            pred_res = pred_res * res_pix_std + res_pix_mean  # (B,3,64,64)

            # ========= merge into full image (weighted overlap) =========
            for k, (img_idx, i, j) in enumerate(batch_meta):
                res_patch = pred_res[k].cpu()  # (3,64,64)
                generated_res[(img_idx, i, j)] = res_patch

                x0, y0 = patch_coords[(img_idx, i, j)]
                x1 = x0 + patch_size
                y1 = y0 + patch_size

                # weighted residual sum
                full_residuals[img_idx][:, y0:y1, x0:x1] += res_patch * win2d_cpu
                full_weights[img_idx][:, y0:y1, x0:x1]   += win2d_cpu

            del (content_batch, full64_batch, neighbors_batch,
                 abs_pos_batch, cond_list, pred_res)
            gc.collect()
            torch.cuda.empty_cache()

    # ========= 4. Save results =========
    for img_idx, path in enumerate(local_content_images):

        file_name = os.path.splitext(os.path.basename(path))[0]

        full_input = full_inputs[img_idx]
        full_res_w = full_residuals[img_idx]
        full_w     = full_weights[img_idx]

        # weighted average
        final_res = full_res_w / (full_w + 1e-6)
        final_img = torch.clamp(full_input + final_res, 0.0, 1.0)

        # output triple (input | residual | stitched)
        triplet = torch.cat([
            full_input.unsqueeze(0),
            final_res.unsqueeze(0),
            final_img.unsqueeze(0)
        ], dim=3)

        save_dir = os.path.join(args.output_dir, f"epoch_{epoch}_cfg_1")
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f"{file_name}.png")

        save_image(triplet, save_path, normalize=True, value_range=(0, 1))

    if torch.distributed.is_initialized():
        torch.distributed.barrier()
    time.sleep(3)
    


@torch.no_grad()
def emb_gen_multi_model_1024_no_overlap(model_without_ddp, args, epoch, log_writer=None):
    """
    无 overlap 版本：
    - patch_size = 64
    - stride = 64
    - 不做加权融合（直接覆盖）
    - 仍然保持相同的 4 邻居、相同的自回归顺序、三路 encoder 条件

    用于对比试验：
        1) 有 overlap + 融合版本（你现在用的）
        2) 无 overlap + 无融合版本（本函数）
    """

    local_rank = misc.get_rank()
    world_size = misc.get_world_size()

    device = next(model_without_ddp.parameters()).device
    model_without_ddp.eval()

    val_origin_dir = args.val_origin_dir

    # patch transform（保持和训练一致）
    transform_patch = transforms.Compose([
        transforms.Lambda(lambda pil_image: resize_img(pil_image, (args.img_size, args.img_size))),
        transforms.ToTensor(),
    ])

    transform_full = transforms.ToTensor()

    origin_normalize = args.origin_normalize
    res_normalize    = args.res_normalize
    res_pix_mean = torch.tensor(args.res_normalize.mean, device=device).view(1,-1,1,1)
    res_pix_std  = torch.tensor(args.res_normalize.std,  device=device).view(1,-1,1,1)

    # ❗ 无 overlap → stride = patch_size
    patch_size = args.img_size  # 64
    stride = patch_size         # 64

    # collect validation images
    all_images = sorted([
        os.path.join(val_origin_dir, f)
        for f in os.listdir(val_origin_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])
    local_images = all_images[local_rank::world_size]

    cfg = 1.0
    num_iter_list = [int(x) for x in args.num_iter_list.split(",")]
    max_batch = getattr(args, "gen_batch", 300)

    # storage
    full_inputs    = []
    full_outputs   = []    # 最终图像
    full_64_list   = []
    content_cpu    = {}
    patch_coords   = {}
    grid_ws        = []
    grid_hs        = []
    Ws, Hs         = [], []

    generated_res = {}     # 存已生成 residual

    print(f"[Rank {local_rank}] Preprocessing {len(local_images)} images ...")

    # ============================
    # 1) 预处理图像
    # ============================
    tasks = []

    for img_idx, path in enumerate(local_images):
        full_img = Image.open(path).convert("RGB")
        W, H = full_img.size
        Ws.append(W)
        Hs.append(H)

        # 无 overlap grid
        grid_w = W // patch_size
        grid_h = H // patch_size
        grid_ws.append(grid_w)
        grid_hs.append(grid_h)

        # 保存内容（用于最后合成）
        full_input = transform_full(full_img)
        full_inputs.append(full_input)

        # 整图缩放到 64
        f64 = transform_patch(full_img).unsqueeze(0).to(device)
        f64 = origin_normalize(f64)
        full_64_list.append(f64)

        # 裁 content patch
        for i in range(grid_h):
            for j in range(grid_w):
                x0 = j * stride
                y0 = i * stride
                patch = full_img.crop((x0, y0, x0 + patch_size, y0 + patch_size))
                patch_t = transform_patch(patch)
                content_cpu[(img_idx, i, j)] = patch_t
                patch_coords[(img_idx, i, j)] = (x0, y0)

        # 自回归顺序：左上→右下
        for i in range(grid_h):
            for j in range(grid_w):
                tasks.append((img_idx, i, j))

    print(f"[Rank {local_rank}] Total patches: {len(tasks)}")

    # ============================
    # 2) 自回归推理（无 overlap）
    # ============================

    # 按每张图拆
    per_img_tasks = [[] for _ in range(len(local_images))]
    for img_idx, i, j in tasks:
        per_img_tasks[img_idx].append((img_idx, i, j))

    max_steps = max(len(seq) for seq in per_img_tasks)

    for step in tqdm(range(max_steps), desc=f"Rank {local_rank} sampling"):
        cur_step = []

        for img_idx in range(len(local_images)):
            seq = per_img_tasks[img_idx]
            if step < len(seq):
                cur_step.append(seq[step])

        if not cur_step:
            continue

        for start in range(0, len(cur_step), max_batch):
            batch = cur_step[start:start + max_batch]
            if not batch:
                continue

            batch_content   = []
            batch_full64    = []
            batch_neighbors = []
            batch_meta      = []

            for (img_idx, i, j) in batch:
                grid_w = grid_ws[img_idx]
                grid_h = grid_hs[img_idx]

                # 当前 content
                content_t = content_cpu[(img_idx, i, j)]
                content_img = origin_normalize(content_t.unsqueeze(0).to(device))

                # ===== 4 邻居（无 overlap grid） =====
                neigh_offsets = [
                    (-1, -1),
                    (-1,  0),
                    (-1, +1),
                    ( 0, -1),
                ]

                neigh_imgs = []

                for di, dj in neigh_offsets:
                    ni = i + di
                    nj = j + dj
                    key = (img_idx, ni, nj)

                    if 0 <= ni < grid_h and 0 <= nj < grid_w and key in generated_res:
                        n_res = generated_res[key]
                    else:
                        n_res = torch.zeros(3, patch_size, patch_size)

                    neigh_imgs.append(n_res)

                neigh_stack = torch.stack(neigh_imgs, dim=0).to(device)
                neigh_stack = res_normalize(neigh_stack)

                full64 = full_64_list[img_idx]

                batch_content.append(content_img)
                batch_full64.append(full64)
                batch_neighbors.append(neigh_stack.unsqueeze(0))
                batch_meta.append((img_idx, i, j))

            content_batch   = torch.cat(batch_content, dim=0)
            full64_batch    = torch.cat(batch_full64, dim=0)
            neighbors_batch = torch.cat(batch_neighbors, dim=0)

            # 三路 encoder
            cond_list = model_without_ddp.multi_branch_encoder(
                content_patch = content_batch,
                neighbors_res  = neighbors_batch,
                content_full  = full64_batch,
            )

            # 生成 residual
            with torch.cuda.amp.autocast():
                pred_res = model_without_ddp.sample(
                    cond_list      = cond_list,
                    num_iter_list  = num_iter_list,
                    cfg            = 1.0,
                    cfg_schedule   = args.cfg_schedule,
                    temperature    = args.temperature,
                    filter_threshold=args.filter_threshold,
                    fractal_level  = 0,
                    visualize      = True,
                ).detach()

            # 反归一化
            pred_res = pred_res * res_pix_std + res_pix_mean  # (B,3,64,64)

            # 写回大图（无 overlap → 直接覆盖）
            for k, (img_idx, i, j) in enumerate(batch_meta):
                r_patch = pred_res[k].cpu()
                generated_res[(img_idx, i, j)] = r_patch

    # ============================
    # 3) 保存结果（简单覆盖）
    # ============================
    for img_idx, path in enumerate(local_images):
        file_name = os.path.splitext(os.path.basename(path))[0]

        W, H = Ws[img_idx], Hs[img_idx]
        grid_w = grid_ws[img_idx]
        grid_h = grid_hs[img_idx]

        stitched = full_inputs[img_idx].clone()  # 原图
        final_residual = torch.zeros_like(stitched)

        for i in range(grid_h):
            for j in range(grid_w):
                r_patch = generated_res[(img_idx, i, j)]
                x0, y0 = patch_coords[(img_idx, i, j)]
                x1 = x0 + patch_size
                y1 = y0 + patch_size

                final_residual[:, y0:y1, x0:x1] = r_patch

        final_img = torch.clamp(stitched + final_residual, 0.0, 1.0)

        triplet = torch.cat([
            stitched.unsqueeze(0),
            final_residual.unsqueeze(0),
            final_img.unsqueeze(0),
        ], dim=3)

        save_dir = os.path.join(args.output_dir,'NO_OVERLAP', f"epoch_{epoch}_cfg_1")
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f"{file_name}.png")

        save_image(triplet, save_path, normalize=True, value_range=(0,1))

    if torch.distributed.is_initialized():
        torch.distributed.barrier()
    time.sleep(3)
