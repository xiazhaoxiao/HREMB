import argparse
import datetime
import numpy as np
import os
import time
from pathlib import Path

import torch
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter
import torchvision.transforms as transforms
import torchvision.datasets as datasets

from util.crop import resize_img
import util.misc as misc
from util.misc import NativeScalerWithGradNormCount as NativeScaler
import util.log_custom as logcustom

from models1024_2 import fractalgen1024_2
from engine_fractalgen1024_2 import train_one_epoch, compute_nll, evaluate ,emb_gen_multi_model_1024,emb_gen_multi_model_1024_no_overlap
from datasets import EmbroideryImgsDataset_1024,EmbroideryImgsDataset_1024_test_1

##  torchrun --nproc_per_node=3 --nnodes=1 --node_rank=0 --master_port=29510 train_emb_64_stitch.py --emb_gen
def get_args_parser():
    parser = argparse.ArgumentParser('Fractal Generative Models', add_help=False)
    parser.add_argument('--batch_size', default=20, type=int,
                        help='Batch size per GPU (effective batch size = batch_size * # GPUs)')
    parser.add_argument('--epochs', default=1000, type=int)
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--resume', default='./output_dir/models/1024/train_10',
                        help='Folder that contains checkpoint to resume from')
    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='Starting epoch')
    parser.add_argument('--num_workers', default=10, type=int)
    parser.add_argument('--pin_mem', action='store_true',
                        help='Pin CPU memory in DataLoader for faster GPU transfers')
    parser.add_argument('--no_pin_mem', action='store_false', dest='pin_mem')
    parser.set_defaults(pin_mem=True)

    # Model parameters
    parser.add_argument('--model', default='fractalmar_in64_custom', type=str, metavar='MODEL',
                        help='Name of the model to train')
    parser.add_argument('--img_size', default=64, type=int, help='Image size')

    # Generation parameters
    parser.add_argument('--num_iter_list', default='64,16', type=str,
                        help='Number of autoregressive iterations for each fractal level')
    parser.add_argument('--num_images', default=80, type=int,
                        help='Number of images to generate')
    parser.add_argument('--cfg', default=6.5, type=float,
                        help='Classifier-free guidance factor')
    parser.add_argument('--cfg_schedule', default='linear', type=str)
    parser.add_argument('--temperature', default=1.02, type=float,
                        help='Sampling temperature')
    parser.add_argument('--filter_threshold', default=1e-4, type=float,
                        help='Filter threshold for low probability tokens in cfg')
    parser.add_argument('--label_drop_prob', default=0.1, type=float)
    parser.add_argument('--eval_freq', type=int, default=40,
                        help='Frequency (in epochs) for evaluation')
    parser.add_argument('--save_last_freq', type=int, default=10,
                        help='Frequency (in epochs) to save checkpoints')
    parser.add_argument('--online_eval', action='store_true')
    parser.add_argument('--evaluate_gen', action='store_true')
    parser.add_argument('--evaluate_nll', action='store_true')
    parser.add_argument('--gen_bsz', type=int, default=20,
                        help='Generation batch size')
    parser.add_argument('--nll_bsz', type=int, default=32,
                        help='NLL evaluation batch size')
    parser.add_argument('--nll_forward_number', type=int, default=1,
                        help='Number of forward passes used to evaluate the NLL for each data sample. '
                             'This does not affect the NLL of  AR model, but for the MAR model, multiple passes (each '
                             'randomly sampling a masking ratio) result in a more accurate NLL estimation.'
    )
    # Optimizer parameters
    parser.add_argument('--weight_decay', type=float, default=0.05,
                        help='Weight decay (default: 0.05)')
    #parser.add_argument('--grad_checkpointing', action='store_true')
    parser.add_argument('--grad_checkpointing', type=bool, default=True)
    parser.add_argument('--lr', type=float, default=1.5e-4, metavar='LR',
                        help='Learning rate (absolute)')
    parser.add_argument('--blr', type=float, default=7.3e-3, metavar='LR',
                        help='Base learning rate: absolute_lr = base_lr * total_batch_size / 256')
    parser.add_argument('--min_lr', type=float, default=6e-5, metavar='LR',
                        help='Minimum LR for cyclic schedulers that hit 0')
    parser.add_argument('--lr_schedule', type=str, default='cosine',
                        help='Learning rate schedule')
    parser.add_argument('--warmup_epochs', type=int, default=50, metavar='N',
                        help='Epochs to warm up LR')

    # Fractal generator parameters
    parser.add_argument('--guiding_pixel', action='store_true',
                        help='Use guiding pixels')
    parser.add_argument('--num_conds', type=int, default=5,
                        help='Number of conditions to use')
    parser.add_argument('--r_weight', type=float, default=5.0,
                        help='Loss weight on the red channel')
    parser.add_argument('--grad_clip', type=float, default=3.0,
                        help='Gradient clipping value')
    parser.add_argument('--attn_dropout', type=float, default=0.1,
                        help='Attention dropout rate')
    parser.add_argument('--proj_dropout', type=float, default=0.1,
                        help='Projection dropout rate')
    
    parser.add_argument('--emb_gen', action='store_true')

    # Dataset parameters
    parser.add_argument('--content_dir',default='/data/xz/datasets/new_data/dpi_180/1024_600/train/origin/',type=str)
    parser.add_argument('--gt_dir',default='/data/xz/datasets/new_data/dpi_180/1024_600/train/gt/',type=str)
    parser.add_argument('--val_origin_dir',default='/data/xz/datasets/new_data/dpi_180/1024_600/val/',type=str)
    parser.add_argument('--class_num', default=4, type=int)
    parser.add_argument('--output_dir', default='./output_dir/models/1024/train_10',
                        help='Directory to save outputs (empty for no saving)')
    parser.add_argument('--device', default='cuda:0',
                        help='Device to use for training/testing')

    # Distributed training parameters
    parser.add_argument('--world_size', default=1, type=int,
                        help='Number of distributed processes')
    parser.add_argument('--local_rank', default=-1, type=int)
    parser.add_argument('--dist_on_itp', action='store_true')
    parser.add_argument('--dist_url', default='env://',
                        help='URL used to set up distributed training')
    parser.add_argument('--no_dist', action='store_true')

    return parser


def main(args):
    
    misc.init_distributed_mode(args)
    global_rank = misc.get_rank()
    if torch.distributed.is_initialized():
        if misc.is_main_process():
            logger = logcustom.setup_logging(args.output_dir)
            
    print('Job directory:', os.path.dirname(os.path.realpath(__file__)))
    print("Arguments:\n{}".format(args).replace(', ', ',\n'))

    #device = torch.device(args.device)
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)  

    # Set seeds for reproducibility
    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)

    cudnn.benchmark = True

    num_tasks = misc.get_world_size()
  

    # Set up TensorBoard logging (only on main process)
    if global_rank == 0 and args.output_dir is not None:
        os.makedirs(args.output_dir, exist_ok=True)
        log_writer = SummaryWriter(log_dir=args.output_dir)
    else:
        log_writer = None

    # Data augmentation transforms (following DiT and ADM)
    transform_train = transforms.Compose([
        transforms.Lambda(lambda pil_image: resize_img(pil_image, (args.img_size,args.img_size))),
        transforms.ToTensor(),
    ])
    
    #下面的是3w张图计算出的残差
    args.origin_normalize =  transforms.Normalize([0.8104, 0.8373, 0.8037],
                                            [0.3563, 0.3108, 0.3573])
    args.gt_normalize =  transforms.Normalize([0.8326, 0.8501, 0.8227],
                                            [0.3049, 0.2779, 0.3119])
    args.res_normalize = transforms.Normalize([0.0222, 0.0128, 0.0190],
                                              [0.1594, 0.1523, 0.1603])
    
    dataset_train = EmbroideryImgsDataset_1024_test_1(
        opt = args,
        transform=transform_train,
    )
    
    sampler_train = torch.utils.data.DistributedSampler(
        dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True
    )
    print("Sampler_train =", sampler_train)
    
    data_loader_train = torch.utils.data.DataLoader(
        dataset_train, sampler=sampler_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True,
    )
    
    # Create fractal generative model
    model = fractalgen1024_2.__dict__[args.model](
        args = args,
        label_drop_prob=args.label_drop_prob,
        attn_dropout=args.attn_dropout,
        proj_dropout=args.proj_dropout,
        guiding_pixel=args.guiding_pixel,
        num_conds=args.num_conds,
        r_weight=args.r_weight,
        grad_checkpointing=args.grad_checkpointing
    )

    print("Model =", model)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Number of trainable parameters: {:.2f}M".format(n_params / 1e6))

    model.to(device)


    eff_batch_size = args.batch_size * misc.get_world_size()
    if args.lr is None:  # only base_lr (blr) is specified
        args.lr = args.blr * eff_batch_size / 256

    print("Base lr: {:.2e}".format(args.lr * 256 / eff_batch_size))
    print("Actual lr: {:.2e}".format(args.lr))
    print("Effective batch size: %d" % eff_batch_size)


    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
        
    model_without_ddp = model if args.distributed== False else model.module

    # Set up optimizer with weight decay adjustment for bias and norm layers
    param_groups = misc.add_weight_decay(model_without_ddp, args.weight_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95))
    print(optimizer)
    loss_scaler = NativeScaler()

    # Resume from checkpoint if provided
    checkpoint_path = os.path.join(args.resume, "checkpoint-last.pth") if args.resume else None
    if checkpoint_path and os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        state_dict = checkpoint['model']
        state_dict = {k: v for k, v in state_dict.items() if not k.startswith('class_emb')}
        model_without_ddp.load_state_dict(state_dict, strict=False)
        emb_gen_multi_model_1024(model_without_ddp, args, 9999, log_writer=log_writer)
        print("Resumed checkpoint from", args.resume)

        if 'optimizer' in checkpoint and 'epoch' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer'])
            args.start_epoch = checkpoint['epoch'] + 1
            #args.start_epoch = 0
            if 'scaler' in checkpoint:
                loss_scaler.load_state_dict(checkpoint['scaler'])
            print("Loaded optimizer & scaler state!")
        del checkpoint
    else:
        print("Training from scratch")

    # Evaluation modes
    if args.evaluate_gen:
        torch.cuda.empty_cache()
        evaluate(model_without_ddp, args, 0, batch_size=args.gen_bsz, log_writer=log_writer)
        return

    # Training loop
    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            data_loader_train.sampler.set_epoch(epoch)
        else:
            data_loader_train.sampler.set_epoch(epoch)#加入打乱顺序

        train_one_epoch(
            model, data_loader_train, optimizer, device, epoch, loss_scaler, log_writer=log_writer, args=args
        )
        
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
        try:     
            if global_rank == 0:
            # Save checkpoint periodically
                if epoch % args.save_last_freq == 0 or epoch + 1 == args.epochs:
                    misc.save_model(
                        args=args,
                        model_without_ddp=model_without_ddp,
                        optimizer=optimizer,
                        loss_scaler=loss_scaler,
                        epoch=epoch,
                        epoch_name="last"
                    )
                
                # 每100个epoch保存一份独立的checkpoint（不覆盖）
                if (epoch + 1) % 100 == 0:
                    misc.save_model(
                        args, 
                        epoch, 
                        model_without_ddp, 
                        optimizer, 
                        loss_scaler,
                        epoch_name=f"{epoch + 1}")
        finally:
            if torch.distributed.is_initialized():
                torch.distributed.barrier()
    
        if args.emb_gen and (epoch % args.eval_freq == 0 or epoch + 1 == args.epochs):
            torch.cuda.empty_cache()
            emb_gen_multi_model_1024(model_without_ddp, args, epoch, log_writer=log_writer)
            torch.cuda.empty_cache()
            if epoch % 120 == 0:
                emb_gen_multi_model_1024_no_overlap(model_without_ddp, args, epoch, log_writer=log_writer)
            
        # Perform online evaluation at specified intervals
        if args.online_eval and (epoch % args.eval_freq == 0 or epoch + 1 == args.epochs):
            torch.cuda.empty_cache()
            evaluate(model_without_ddp, args, epoch, batch_size=args.gen_bsz, log_writer=log_writer)
            torch.cuda.empty_cache()

        if misc.is_main_process() and log_writer is not None:
            log_writer.flush()

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time:', total_time_str)
    
    if torch.distributed.is_initialized():
        torch.distributed.barrier()  # 所有 rank 同步
        if misc.is_main_process():
            logger.close()
            torch.distributed.destroy_process_group()
            

if __name__ == '__main__':
    args = get_args_parser().parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)