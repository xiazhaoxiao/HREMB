import os
import torch
from PIL import Image
import random
import torchvision.transforms.functional as F
from torchvision import transforms
import numpy as np  
    
import os
import random
from PIL import Image
from torch.utils.data import Dataset
from util.crop import resize_img
from pathlib import Path
import torch


def custom_collate_fn(batch):
    elem = batch[0]
    batch_dict = {}

    for key in elem:
        if key == 'mask':
            # 不做 stack，保留 list，方便后续处理每张图自己的 mask
            batch_dict[key] = [item[key] for item in batch]
        else:
            # 其他默认堆叠（例如 content、style 等图像）
            batch_dict[key] = torch.utils.data.default_collate([item[key] for item in batch])

    return batch_dict

def random_flip_and_rotate_sync(img_list, p=0.3):
    """同步水平翻转，一次控制所有 Tensor 图是否翻转。"""
    if random.random() < p:
        if random.random() < 0.5:  # 50%概率翻转
            return [F.hflip(img) for img in img_list]  # flip width
        else:
            k = torch.randint(1, 4, (1,)).item()  # 强制旋转90/180/270度
            return [torch.rot90(img, k=k, dims=[1, 2]) for img in img_list]
    
    return img_list

def random_flip_and_rotate_sync_pil(img_list, p=0.3):
    """对 PIL 图像列表同步执行随机水平翻转和 90/180/270 度旋转"""
    if random.random() < p:
        if random.random() < 0.5:
            # 水平翻转
            return [img.transpose(Image.FLIP_LEFT_RIGHT) for img in img_list]
        else:
            k = random.choice([1, 2, 3])  # 90/180/270 degrees
            return [img.rotate(90 * k, expand=True) for img in img_list]
    return img_list

def random_flip_and_rotate_sync_mixed(img_list, p=0.3):
    """支持混合输入（Tensor + PIL）的同步随机翻转和旋转"""

    if random.random() >= p:
        return img_list  # 不做任何变换

    is_flip = random.random() < 0.5  # True: flip, False: rotate

    if not is_flip:
        k = random.choice([1, 2, 3])  # rotate 90/180/270

    transformed = []
    for img in img_list:
        if isinstance(img, torch.Tensor):
            if is_flip:
                img = F.hflip(img)
            else:
                img = torch.rot90(img, k=k, dims=[1, 2]) if img.ndim == 3 else torch.rot90(img, k=k, dims=[0, 1])
        elif isinstance(img, Image.Image):
            if is_flip:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
            else:
                img = img.rotate(90 * k, expand=True)
        else:
            raise TypeError(f"Unsupported image type: {type(img)}")
        transformed.append(img)

    return transformed


class MultiStyleEmbroideryDataset(Dataset):
    def __init__(self, opt, transform, style_name=None):
        self.opt = opt
        self.transform = transform
        self.content_dir = opt.content_dir
        self.style_dir = opt.style_dir
        self.gt_dir = opt.gt_dir
        self.style_name = style_name
        self.normalize = transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])

        # 获取所有原图路径和文件名
        self.content_imgs = sorted([os.path.join(self.content_dir, f) for f in os.listdir(self.content_dir)])
        self.filenames = [os.path.basename(p) for p in self.content_imgs]

        if style_name:
            # 单风格：只用指定的一个风格目录
            self.style_paths = [os.path.join(self.style_dir, style_name, f) for f in os.listdir(os.path.join(self.style_dir, style_name))]
            self.gt_dict = {
                f: os.path.join(self.gt_dir, style_name, f)
                for f in os.listdir(os.path.join(self.gt_dir, style_name))
            }
            self.style_names = [style_name]  # 单风格时只用这个
        else:
            # 多风格：构建字典结构 {style_name: (style_img_paths, gt_img_dict)}
            self.style_dict = {}
            self.style_names = sorted(os.listdir(self.style_dir))
            for style in self.style_names:
                style_img_dir = os.path.join(self.style_dir, style)
                gt_img_dir = os.path.join(self.gt_dir, style)
                style_imgs = sorted(os.listdir(style_img_dir))
                gt_imgs = sorted(os.listdir(gt_img_dir))

                self.style_dict[style] = {
                    'style_img_paths': [os.path.join(style_img_dir, f) for f in style_imgs],
                    'gt_img_paths': {f: os.path.join(gt_img_dir, f) for f in gt_imgs}
                }
    
    def __getitem__(self, idx):
        fname = self.filenames[idx]
        content_img = Image.open(self.content_imgs[idx]).convert('RGB')

        if self.style_name:
            # 单风格：随机选一张 style 图，GT 图固定和原图同名
            style_img_path = random.choice(self.style_paths)
            style_img = Image.open(style_img_path).convert('RGB')
            gt_img = Image.open(self.gt_dict[fname]).convert('RGB')
            style_label = self.style_name
        else:
            # 多风格：随机选一个风格，再从该风格中选 style 和 GT 图
            style_label = random.choice(self.style_names)
            style_data = self.style_dict[style_label]
            style_img_path = random.choice(style_data['style_img_paths'])
            style_img = Image.open(style_img_path).convert('RGB')
            gt_img = Image.open(style_data['gt_img_paths'][fname]).convert('RGB')
            
        #random_num = random.random()
        content_img = self.transform(content_img)
        gt_img = self.transform(gt_img)
        style_img = self.transform(style_img)
        # content_img = self.random_HorizontalFlip(content_img,random_num)
        # gt_img = self.random_HorizontalFlip(gt_img,random_num)
        # style_img = self.random_HorizontalFlip(style_img,random_num)
        content_img, gt_img, style_img = random_flip_and_rotate_sync(
            [content_img, gt_img, style_img], p=0.5
        )

        return {
            'content': self.normalize(content_img),
            'style': self.normalize(style_img),
            'gt': self.normalize(gt_img),
            'content_tensor':content_img,
            'style_tensor':style_img,
            'style_name': style_label  # 字符串，可用于调试或后续使用
        }

    def __len__(self):
        return len(self.content_imgs)



class MultiStyleEmbroideryExtendDataset(Dataset):
    def __init__(self, opt, transform, style_name=None):
        self.opt = opt
        self.transform = transform
        self.content_dir = opt.content_dir
        self.style_dir = opt.style_dir
        self.gt_dir = opt.gt_dir
        self.style_name = style_name
        self.normalize = transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])

        # 获取所有原图路径和文件名
        self.content_imgs = sorted([os.path.join(self.content_dir, f) for f in os.listdir(self.content_dir)])
        self.filenames = [os.path.basename(p) for p in self.content_imgs]

        if style_name:
            # 单风格：只用指定的一个风格目录
            self.style_paths = [os.path.join(self.style_dir, style_name, f) for f in os.listdir(os.path.join(self.style_dir, style_name))]
            self.gt_dict = {
                f: os.path.join(self.gt_dir, style_name, f)
                for f in os.listdir(os.path.join(self.gt_dir, style_name))
            }
            self.style_names = [style_name]  # 单风格时只用这个
            
            # 创建扩展索引列表（每个原图对应一次）
            self.extended_indices = [(i, 0) for i in range(len(self.content_imgs))]
        else:
            # 多风格：构建字典结构 {style_name: (style_img_paths, gt_img_dict)}
            self.style_dict = {}
            self.style_names = sorted(os.listdir(self.style_dir))
            for style in self.style_names:
                style_img_dir = os.path.join(self.style_dir, style)
                gt_img_dir = os.path.join(self.gt_dir, style)
                style_imgs = sorted(os.listdir(style_img_dir))
                gt_imgs = sorted(os.listdir(gt_img_dir))

                self.style_dict[style] = {
                    'style_img_paths': [os.path.join(style_img_dir, f) for f in style_imgs],
                    'gt_img_paths': {f: os.path.join(gt_img_dir, f) for f in gt_imgs}
                }
            
            # 创建扩展索引列表（每个原图对应每种风格一次）
            self.extended_indices = []
            for style_idx, style in enumerate(self.style_names):
                for content_idx in range(len(self.content_imgs)):
                    self.extended_indices.append((content_idx, style_idx))
        
        # 打乱扩展索引，确保随机性
        random.shuffle(self.extended_indices)
    
    def __getitem__(self, idx):
        # 获取扩展索引中的原图索引和风格索引
        content_idx, style_idx = self.extended_indices[idx]
        style_label = self.style_names[style_idx]
        fname = self.filenames[content_idx]
        
        # 加载内容图像
        content_img = Image.open(self.content_imgs[content_idx]).convert('RGB')

        if self.style_name:
            # 单风格：随机选一张 style 图，GT 图固定和原图同名
            style_img_path = random.choice(self.style_paths)
            style_img = Image.open(style_img_path).convert('RGB')
            gt_img = Image.open(self.gt_dict[fname]).convert('RGB')
        else:
            # 多风格：使用预分配的风格，从该风格中选 style 和 GT 图
            style_data = self.style_dict[style_label]
            style_img_path = random.choice(style_data['style_img_paths'])
            style_img = Image.open(style_img_path).convert('RGB')
            gt_img = Image.open(style_data['gt_img_paths'][fname]).convert('RGB')
            
        # 应用图像转换
        content_img = self.transform(content_img)
        gt_img = self.transform(gt_img)
        style_img = self.transform(style_img)
        
        # 同步随机翻转和旋转
        content_img, gt_img, style_img = random_flip_and_rotate_sync(
            [content_img, gt_img, style_img], p=0.5
        )

        return {
            'content': self.normalize(content_img),
            'style': self.normalize(style_img),
            'gt': self.normalize(gt_img),
            'content_tensor': content_img,
            'style_tensor': style_img,
            'style_name': style_label,
            'style_idx': style_idx,
            'content_idx': content_idx
        }

    def __len__(self):
        # 返回扩展后的数据集大小
        return len(self.extended_indices)

class TinyImageNetDataset(Dataset):
    def __init__(self, root, transform=None):
        """
        root: 例如 'train/' 目录
        假设每个类别文件夹下还有一层 images/
        """
        self.samples = []
        self.class_to_idx = {}
        self.transform = transform

        # 遍历类别
        classes = sorted(entry for entry in os.listdir(root) if os.path.isdir(os.path.join(root, entry)))
        for idx, cls_name in enumerate(classes):
            cls_images_dir = os.path.join(root, cls_name, 'images')
            if not os.path.isdir(cls_images_dir):
                continue  # 如果没有 images 文件夹就跳过

            for fname in os.listdir(cls_images_dir):
                path = os.path.join(cls_images_dir, fname)
                if os.path.isfile(path):
                    self.samples.append((path, idx))
            self.class_to_idx[cls_name] = idx

        print(f"Found {len(self.samples)} images belonging to {len(self.class_to_idx)} classes.")

    def __getitem__(self, index):
        path, label = self.samples[index]
        img = Image.open(path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, label

    def __len__(self):
        return len(self.samples)
    
    
class TxtBasedFractalDataset(Dataset):
    def __init__(self, opt, transform):
        self.opt = opt
        self.transform = transform
        self.content_dir = opt.content_dir
        self.gt_dir = opt.gt_dir
        self.txt_path = opt.txt_path
        self.origin_normalize = opt.origin_normalize
        self.res_normalize = opt.res_normalize
        # self.origin_normalize =  transforms.Normalize([0.7654, 0.6939, 0.5612],
        #                                       [0.2391, 0.2219, 0.2166])
        # self.res_normalize = transforms.Normalize([-0.0088,  0.0091,  0.0557],
        #                                       [0.1980, 0.2054, 0.2160])
        

        # 加载所有样本对
        with open(self.txt_path, 'r') as f:
            lines = f.readlines()

        # 每一行: img_name style_name
        self.samples = [line.strip().split() for line in lines if len(line.strip().split()) == 3]
        
        random.shuffle(self.samples)

    def __getitem__(self, idx):
        img_name, style_name, style_idx = self.samples[idx]

        # 构建路径
        content_path = os.path.join(self.content_dir, img_name)
        gt_path = os.path.join(self.gt_dir, style_name, img_name)

        # 加载图像
        content_img = Image.open(content_path).convert('RGB')
        gt_img = Image.open(gt_path).convert('RGB')
        

        # 处理 transform
        content_img = self.transform(content_img)
        gt_img = self.transform(gt_img)
        
        #同步随机翻转和旋转
        content_img, gt_img = random_flip_and_rotate_sync([content_img, gt_img])
        
        res_img = gt_img - content_img
        
        
        return {
            'content': self.origin_normalize(content_img),
            'gt': self.origin_normalize(gt_img),
            'style_idx': style_idx,
            'res_img': self.res_normalize(res_img)
        }

    def __len__(self):
        return len(self.samples)


class EmbroideryImgsDataset(Dataset):
    def __init__(self, opt, transform):
        self.opt = opt
        self.transform = transform
        self.content_dir = Path(opt.content_dir)
        self.gt_dir = Path(opt.gt_dir)
        self.origin_normalize = opt.origin_normalize
        self.gt_normalize = opt.gt_normalize
        self.res_normalize = opt.res_normalize

        # 获取所有原图文件，并假设文件名与GT图配对
        self.content_files = [f for f in os.listdir(self.content_dir) if os.path.isfile(self.content_dir / f)]
        random.shuffle(self.content_files)
        
    def __getitem__(self, idx):
        # 获取文件名
        img_name = self.content_files[idx]
        
        # 构建路径，假设GT图文件名与原图相同
        content_path = self.content_dir / img_name
        gt_path = self.gt_dir / img_name

        # 加载图像
        content_img_pil = Image.open(content_path).convert('RGB')
        gt_img_pil = Image.open(gt_path).convert('RGB')
        
        # 应用 transform
        content_img = self.transform(content_img_pil)
        gt_img = self.transform(gt_img_pil)
        
        # 同步随机翻转和旋转（如果需要，保留）
        # 如果 transform 中已经包含了这些操作，可以删除下面这行
        content_img, gt_img = random_flip_and_rotate_sync_mixed([content_img, gt_img])
        
        # 计算残差
        res_img = gt_img - content_img

        # 返回原图、GT图和残差，并进行归一化
        return {
            'content': self.origin_normalize(content_img),
            'gt': self.gt_normalize(gt_img),
            'res': self.res_normalize(res_img)
        }

    def __len__(self):
        return len(self.content_files)

class EmbroideryImgsDataset_YC(Dataset):
    def __init__(self, opt, transform):
        self.opt = opt
        self.transform = transform
        self.content_dir = Path(opt.content_dir)
        self.gt_dir = Path(opt.gt_dir)
        self.origin_normalize = opt.origin_normalize
        self.gt_normalize = opt.gt_normalize
        self.res_normalize = opt.res_normalize

        # 只收集 content 图 (c_xxxx.png)
        self.content_files = [f for f in os.listdir(self.content_dir) if f.startswith("c_")]
        random.shuffle(self.content_files)

    def __getitem__(self, idx):
        content_name = self.content_files[idx]

        # 将 c_xxxx.png → e_xxxx.png
        gt_name = content_name.replace("c_", "e_", 1)

        content_path = self.content_dir / content_name
        gt_path = self.gt_dir / gt_name

        content_img_pil = Image.open(content_path).convert("RGB")
        gt_img_pil = Image.open(gt_path).convert("RGB")

        content_img = self.transform(content_img_pil)
        gt_img = self.transform(gt_img_pil)

        content_img, gt_img = random_flip_and_rotate_sync_mixed([content_img, gt_img])

        res_img = gt_img - content_img

        return {
            'content': self.origin_normalize(content_img),
            'gt': self.gt_normalize(gt_img),
            'res': self.res_normalize(res_img)
        }

    def __len__(self):
        return len(self.content_files)

def is_white_image(img_pil):
    """判断是否为纯白图像"""
    img = img_pil.convert("RGB")
    extrema = img.getextrema()
    # extrema 是三个通道的 (min, max)
    return all(ch[0] == 255 and ch[1] == 255 for ch in extrema)


class EmbroideryImgsDataset_1024(Dataset):
    def __init__(self, opt, transform):

        self.opt = opt
        self.transform = transform

        # 原图目录（完整图）
        self.origin_dir = Path(opt.content_dir)
        self.gt_dir     = Path(opt.gt_dir)

        # 新的裁剪后 patch 目录（按patch_size分目录）
        self.origin_new_root = self.origin_dir.parent / "origin_new"
        self.gt_new_root     = self.gt_dir.parent / "gt_new"

        self.origin_new_root.mkdir(exist_ok=True)
        self.gt_new_root.mkdir(exist_ok=True)

        # 64 / 128 / 256 等 patch 大小
        self.patch_size = opt.img_size
        self.subdir = str(self.patch_size)     # "64"

        # 实际 patch 所在目录
        self.origin_new = self.origin_new_root / self.subdir
        self.gt_new     = self.gt_new_root     / self.subdir

        self.origin_new.mkdir(exist_ok=True, parents=True)
        self.gt_new.mkdir(exist_ok=True, parents=True)

        # normalize 和 res 相关操作（你原来就有）
        self.origin_normalize = opt.origin_normalize
        self.gt_normalize     = opt.gt_normalize
        self.res_normalize    = opt.res_normalize

        # 原图名称列表（用于查找对应大图）
        self.content_files = [
            f for f in os.listdir(self.origin_dir)
            if os.path.isfile(self.origin_dir / f)
        ]

        # 预处理裁剪
        self.preprocess()

        # 加载 patch 文件名
        IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        self.patches = [
            f for f in os.listdir(self.origin_new)
            if Path(f).suffix.lower() in IMG_EXT
        ]

        random.shuffle(self.patches)

    # ---------------------------------------------------
    #                  裁剪大图 → 保存 patch
    # ---------------------------------------------------
    def preprocess(self):

        for fname in self.content_files:

            p = Path(fname)
            stem = p.stem     # flower_1024 之类
            ext  = p.suffix

            done_flag = self.origin_new / f"{stem}_done.flag"
            if done_flag.exists():
                continue

            content_img = Image.open(self.origin_dir / fname).convert("RGB")
            gt_img      = Image.open(self.gt_dir     / fname).convert("RGB")

            # 计算 grid 尺寸
            w, h = content_img.size
            grid_w = w // self.patch_size
            grid_h = h // self.patch_size

            for i in range(grid_h):      # 行
                for j in range(grid_w):  # 列

                    x0 = j * self.patch_size
                    y0 = i * self.patch_size
                    x1 = x0 + self.patch_size
                    y1 = y0 + self.patch_size

                    c_patch = content_img.crop((x0, y0, x1, y1))
                    g_patch = gt_img.crop((x0, y0, x1, y1))

                    # 过滤全白（属于你的需求）
                    if is_white_image(c_patch) and is_white_image(g_patch):
                        continue

                    # 文件名包含：原图名 / i / j / grid_h / grid_w
                    patch_name = f"{stem}_{i}_{j}_{grid_h}_{grid_w}{ext}"

                    c_patch.save(self.origin_new / patch_name)
                    g_patch.save(self.gt_new     / patch_name)

            done_flag.write_text("ok")

    # ---------------------------------------------------
    #               取单个 patch（核心）
    # ---------------------------------------------------
    def __getitem__(self, idx):

        patch_name = self.patches[idx]     # 比如 flower_1024_3_5_16_16.png
        p = Path(patch_name)
        stem = p.stem                      # flower_1024_3_5_16_16
        ext  = p.suffix

        # 解析文件名
        parts = stem.rsplit("_", 4)

        origin_stem = parts[0]             # flower_1024
        i        = int(parts[1])           # y_idx
        j        = int(parts[2])           # x_idx
        grid_h   = int(parts[3])           # patch grid 高度
        grid_w   = int(parts[4])           # patch grid 宽度

        origin_name = f"{origin_stem}{ext}"  # 对应原图名

        # 加载 patch
        content_patch = Image.open(self.origin_new / patch_name).convert("RGB")
        gt_patch      = Image.open(self.gt_new     / patch_name).convert("RGB")

        content_t = self.transform(content_patch)
        gt_t      = self.transform(gt_patch)

        res_t = gt_t - content_t

        # 加载整图并缩放（你原来的逻辑）
        content_full = Image.open(self.origin_dir / origin_name).convert("RGB")
        content_scaled_full = self.transform(content_full)

        # -------------------------
        # ⭐ 返回值加上位置编码信息
        # -------------------------
        return {
            "content": self.origin_normalize(content_t),
            "gt":      self.gt_normalize(gt_t),
            "res":     self.res_normalize(res_t),
            "content_scaled_full": self.origin_normalize(content_scaled_full),
            # ⭐ 给模型 forward 的坐标 & grid
            "pos": torch.tensor([j, i, grid_w, grid_h], dtype=torch.int32),
        }

    def __len__(self):
        return len(self.patches)


#一个邻居，加相对坐标和绝对坐标
class EmbroideryImgsDataset_1024_test(Dataset):
    def __init__(self, opt, transform):
        self.opt = opt
        self.transform = transform

        # 原图目录
        self.origin_dir = Path(opt.content_dir)
        self.gt_dir     = Path(opt.gt_dir)

        # patch 根目录
        self.origin_new_root = self.origin_dir.parent / "origin_new"
        self.gt_new_root     = self.gt_dir.parent     / "gt_new"

        self.origin_new_root.mkdir(exist_ok=True)
        self.gt_new_root.mkdir(exist_ok=True)

        self.patch_size = opt.img_size
        self.subdir = str(self.patch_size)

        self.origin_new = self.origin_new_root / self.subdir
        self.gt_new     = self.gt_new_root     / self.subdir

        self.origin_new.mkdir(exist_ok=True, parents=True)
        self.gt_new.mkdir(exist_ok=True, parents=True)

        # normalize
        self.origin_normalize = opt.origin_normalize
        self.gt_normalize     = opt.gt_normalize
        self.res_normalize    = opt.res_normalize

        # 原图名列表
        self.content_files = [
            f for f in os.listdir(self.origin_dir)
            if os.path.isfile(self.origin_dir / f)
        ]

        self.preprocess()

        IMG_EXT = {".jpg",".jpeg",".png",".bmp",".webp"}
        self.patches = [
            f for f in os.listdir(self.origin_new)
            if Path(f).suffix.lower() in IMG_EXT
        ]

        random.shuffle(self.patches)

        # 建立坐标索引
        self.patch_map = {}
        for fname in self.patches:
            p = Path(fname)
            stem = p.stem
            parts = stem.rsplit("_", 4)

            origin_stem = parts[0]
            i = int(parts[1])
            j = int(parts[2])

            self.patch_map[(origin_stem, i, j)] = fname


    # =============================
    # 裁剪成 patch
    # =============================
    def preprocess(self):
        for fname in self.content_files:
            p = Path(fname)
            stem = p.stem
            ext  = p.suffix

            done_flag = self.origin_new / f"{stem}_done.flag"
            if done_flag.exists():
                continue

            content_img = Image.open(self.origin_dir / fname).convert("RGB")
            gt_img      = Image.open(self.gt_dir     / fname).convert("RGB")

            w, h = content_img.size
            grid_w = w // self.patch_size
            grid_h = h // self.patch_size

            for i in range(grid_h):
                for j in range(grid_w):

                    x0 = j * self.patch_size
                    y0 = i * self.patch_size
                    x1 = x0 + self.patch_size
                    y1 = y0 + self.patch_size

                    c_patch = content_img.crop((x0, y0, x1, y1))
                    g_patch = gt_img.crop((x0, y0, x1, y1))

                    if is_white_image(c_patch) and is_white_image(g_patch):
                        continue

                    patch_name = f"{stem}_{i}_{j}_{grid_h}_{grid_w}{ext}"

                    c_patch.save(self.origin_new / patch_name)
                    g_patch.save(self.gt_new     / patch_name)

            done_flag.write_text("ok")


    # =============================
    # 取一个 patch
    # =============================
    def __getitem__(self, idx):

        patch_name = self.patches[idx]
        p = Path(patch_name)
        stem = p.stem
        ext  = p.suffix

        parts = stem.rsplit("_", 4)
        origin_stem = parts[0]
        i = int(parts[1])
        j = int(parts[2])
        grid_h = int(parts[3])
        grid_w = int(parts[4])

        origin_name = f"{origin_stem}{ext}"

        # ===== 自己的 patch =====
        content_patch_self = Image.open(self.origin_new / patch_name).convert("RGB")
        gt_patch_self      = Image.open(self.gt_new     / patch_name).convert("RGB")

        content_t_self = self.transform(content_patch_self)
        gt_t_self      = self.transform(gt_patch_self)
        res_t_self     = gt_t_self - content_t_self

        # ===== 上三角 + 左邻居 =====
        allowed_offsets = [
            (-1, -1),   # 1
            (-1,  0),   # 2
            (-1, +1),   # 3
            ( 0, -1),   # 4
            ( 0,  0),   # 5 (self)
        ]

        neighbors = []
        for di, dj in allowed_offsets:
            ii = i + di
            jj = j + dj
            key = (origin_stem, ii, jj)
            if key in self.patch_map:
                fname = self.patch_map[key]
                neighbors.append((fname, ii, jj))

        if len(neighbors) == 0:
            neighbors = [(patch_name, i, j)]

        # 随机取 target
        random_name, ii2, jj2 = random.choice(neighbors)

        is_self = (ii2 == i and jj2 == j)

        if is_self:
            content_t = content_t_self
            gt_t      = gt_t_self
            res_t     = res_t_self
            n_cond    = content_t_self
        else:
            n_content_patch = Image.open(self.origin_new / random_name).convert("RGB")
            n_gt_patch      = Image.open(self.gt_new     / random_name).convert("RGB")

            content_t = self.transform(n_content_patch)
            gt_t      = self.transform(n_gt_patch)
            res_t     = gt_t - content_t

            n_cond = res_t_self  # 自己的 res

        # ===== 相对坐标 =====
        rel_x = jj2 - j
        rel_y = ii2 - i

        # ===== 绝对坐标 =====
        abs_x = jj2
        abs_y = ii2

        # ===== 缩略整图 =====
        content_full = Image.open(self.origin_dir / origin_name).convert("RGB")
        content_scaled_full = self.transform(content_full)

        return {
            "content": self.origin_normalize(content_t),
            "gt":      self.gt_normalize(gt_t),
            "res":     self.res_normalize(res_t),

            "content_scaled_full": self.origin_normalize(content_scaled_full),

            # ⭐ 相对坐标
            "relative_pos": torch.tensor([rel_x, rel_y], dtype = torch.int32),

            # ⭐ 绝对坐标
            "abs_pos": torch.tensor([abs_x, abs_y,grid_w, grid_h], dtype = torch.int32),

            # ⭐ n_cond
            "n_cond": self.origin_normalize(n_cond),
        }


    def __len__(self):
        return len(self.patches)

#4个邻居
class EmbroideryImgsDataset_1024_test_1(Dataset):
    def __init__(self, opt, transform):
        self.opt = opt
        self.transform = transform

        # 原图目录
        self.origin_dir = Path(opt.content_dir)
        self.gt_dir     = Path(opt.gt_dir)

        # patch 根目录
        self.origin_new_root = self.origin_dir.parent / "origin_new"
        self.gt_new_root     = self.gt_dir.parent     / "gt_new"

        self.origin_new_root.mkdir(exist_ok=True)
        self.gt_new_root.mkdir(exist_ok=True)

        self.patch_size = opt.img_size
        self.subdir = str(self.patch_size)

        self.origin_new = self.origin_new_root / self.subdir
        self.gt_new     = self.gt_new_root     / self.subdir

        self.origin_new.mkdir(exist_ok=True, parents=True)
        self.gt_new.mkdir(exist_ok=True, parents=True)

        # normalize
        self.origin_normalize = opt.origin_normalize
        self.gt_normalize     = opt.gt_normalize
        self.res_normalize    = opt.res_normalize

        # 原图名列表
        self.content_files = [
            f for f in os.listdir(self.origin_dir)
            if os.path.isfile(self.origin_dir / f)
        ]

        self.preprocess()

        IMG_EXT = {".jpg",".jpeg",".png",".bmp",".webp"}
        self.patches = [
            f for f in os.listdir(self.origin_new)
            if Path(f).suffix.lower() in IMG_EXT
        ]

        random.shuffle(self.patches)

        # 建立坐标索引
        self.patch_map = {}
        for fname in self.patches:
            p = Path(fname)
            stem = p.stem
            parts = stem.rsplit("_", 4)

            origin_stem = parts[0]
            i = int(parts[1])
            j = int(parts[2])

            self.patch_map[(origin_stem, i, j)] = fname


    # =============================
    # 裁剪成 patch
    # =============================
    def preprocess(self):
        for fname in self.content_files:
            p = Path(fname)
            stem = p.stem
            ext  = p.suffix

            done_flag = self.origin_new / f"{stem}_done.flag"
            if done_flag.exists():
                continue

            content_img = Image.open(self.origin_dir / fname).convert("RGB")
            gt_img      = Image.open(self.gt_dir     / fname).convert("RGB")

            w, h = content_img.size
            grid_w = w // self.patch_size
            grid_h = h // self.patch_size

            for i in range(grid_h):
                for j in range(grid_w):

                    x0 = j * self.patch_size
                    y0 = i * self.patch_size
                    x1 = x0 + self.patch_size
                    y1 = y0 + self.patch_size

                    c_patch = content_img.crop((x0, y0, x1, y1))
                    g_patch = gt_img.crop((x0, y0, x1, y1))

                    if is_white_image(c_patch) and is_white_image(g_patch):
                        continue

                    patch_name = f"{stem}_{i}_{j}_{grid_h}_{grid_w}{ext}"

                    c_patch.save(self.origin_new / patch_name)
                    g_patch.save(self.gt_new     / patch_name)

            done_flag.write_text("ok")


    # =============================
    # 取一个 patch
    # =============================
    def __getitem__(self, idx):

        patch_name = self.patches[idx]
        p = Path(patch_name)
        stem = p.stem
        ext  = p.suffix

        parts = stem.rsplit("_", 4)
        origin_stem = parts[0]
        i = int(parts[1])
        j = int(parts[2])
        grid_h = int(parts[3])
        grid_w = int(parts[4])

        origin_name = f"{origin_stem}{ext}"

        # ============================
        # 自己的 patch
        # ============================
        content_patch_self = Image.open(self.origin_new / patch_name).convert("RGB")
        gt_patch_self      = Image.open(self.gt_new     / patch_name).convert("RGB")

        content_t_self = self.transform(content_patch_self)  # (3,64,64)
        gt_t_self      = self.transform(gt_patch_self)       # (3,64,64)
        res_t_self     = gt_t_self - content_t_self          # (3,64,64)

        # ============================
        # 上三角 4 个邻居（固定顺序：1~4）
        # 1: (-1, -1) 左上
        # 2: (-1,  0) 正上
        # 3: (-1, +1) 右上
        # 4: ( 0, -1) 左
        # ============================
        neigh_offsets = [
            (-1, -1),  # neighbor1
            (-1,  0),  # neighbor2
            (-1, +1),  # neighbor3
            ( 0, -1),  # neighbor4
        ]

        neigh_res_list = []

        for di, dj in neigh_offsets:
            ii = i + di
            jj = j + dj
            key = (origin_stem, ii, jj)

            if key in self.patch_map:
                # 有对应邻居，就用邻居  res patch
                fname = self.patch_map[key]
                n_content = Image.open(self.origin_new / fname).convert("RGB")
                n_gt      = Image.open(self.gt_new     / fname).convert("RGB")

                n_content_t = self.transform(n_content)
                n_gt_t      = self.transform(n_gt)
                n_res_t     = n_gt_t - n_content_t     # 邻居的 res
                
            else:
                # 没有邻居 → 用 res=0 填充（黑色残差）
                n_res_t = torch.zeros(3, self.patch_size, self.patch_size)

            neigh_res_list.append(n_res_t)  # (3,64,64)

        # (4,3,64,64)
        neigh_res = torch.stack(neigh_res_list, dim=0)

        # ============================
        # 缩略整图（64×64）
        # ============================
        content_full = Image.open(self.origin_dir / origin_name).convert("RGB")
        content_scaled_full = self.transform(content_full)

        # ============================
        # 绝对坐标：用自己的 (j, i, grid_w, grid_h)
        # ============================
        abs_pos = torch.tensor([j, i, grid_w, grid_h], dtype=torch.int32)

        # ============================
        # 返回
        # ============================
        return {
            "content":             self.origin_normalize(content_t_self),   # (3,64,64)
            "gt":                  self.gt_normalize(gt_t_self),            # (3,64,64)
            "res":                 self.res_normalize(res_t_self),          # (3,64,64)
            # 上三角 4 邻居的 GT（顺序固定 1~4）
            "neighbors_res":        self.res_normalize(neigh_res),             # (4,3,64,64)
            "content_scaled_full": self.origin_normalize(content_scaled_full),
            "abs_pos":             abs_pos,                                 # (4,)
            #"img_id":              origin_stem,
        }


    def __len__(self):
        return len(self.patches)


#4个邻居全是GT
class EmbroideryImgsDataset_1024_test_1_no_res(Dataset):
    def __init__(self, opt, transform):
        self.opt = opt
        self.transform = transform

        # 原图目录
        self.origin_dir = Path(opt.content_dir)
        self.gt_dir     = Path(opt.gt_dir)

        # patch 根目录
        self.origin_new_root = self.origin_dir.parent / "origin_new"
        self.gt_new_root     = self.gt_dir.parent     / "gt_new"

        self.origin_new_root.mkdir(exist_ok=True)
        self.gt_new_root.mkdir(exist_ok=True)

        self.patch_size = opt.img_size
        self.subdir = str(self.patch_size)

        self.origin_new = self.origin_new_root / self.subdir
        self.gt_new     = self.gt_new_root     / self.subdir

        self.origin_new.mkdir(exist_ok=True, parents=True)
        self.gt_new.mkdir(exist_ok=True, parents=True)

        # normalize
        self.origin_normalize = opt.origin_normalize
        self.gt_normalize     = opt.gt_normalize
        self.res_normalize    = opt.res_normalize

        # 原图名列表
        self.content_files = [
            f for f in os.listdir(self.origin_dir)
            if os.path.isfile(self.origin_dir / f)
        ]

        self.preprocess()

        IMG_EXT = {".jpg",".jpeg",".png",".bmp",".webp"}
        self.patches = [
            f for f in os.listdir(self.origin_new)
            if Path(f).suffix.lower() in IMG_EXT
        ]

        random.shuffle(self.patches)

        # 建立坐标索引
        self.patch_map = {}
        for fname in self.patches:
            p = Path(fname)
            stem = p.stem
            parts = stem.rsplit("_", 4)

            origin_stem = parts[0]
            i = int(parts[1])
            j = int(parts[2])

            self.patch_map[(origin_stem, i, j)] = fname


    # =============================
    # 裁剪成 patch
    # =============================
    def preprocess(self):
        for fname in self.content_files:
            p = Path(fname)
            stem = p.stem
            ext  = p.suffix

            done_flag = self.origin_new / f"{stem}_done.flag"
            if done_flag.exists():
                continue

            content_img = Image.open(self.origin_dir / fname).convert("RGB")
            gt_img      = Image.open(self.gt_dir     / fname).convert("RGB")

            w, h = content_img.size
            grid_w = w // self.patch_size
            grid_h = h // self.patch_size

            for i in range(grid_h):
                for j in range(grid_w):

                    x0 = j * self.patch_size
                    y0 = i * self.patch_size
                    x1 = x0 + self.patch_size
                    y1 = y0 + self.patch_size

                    c_patch = content_img.crop((x0, y0, x1, y1))
                    g_patch = gt_img.crop((x0, y0, x1, y1))

                    if is_white_image(c_patch) and is_white_image(g_patch):
                        continue

                    patch_name = f"{stem}_{i}_{j}_{grid_h}_{grid_w}{ext}"

                    c_patch.save(self.origin_new / patch_name)
                    g_patch.save(self.gt_new     / patch_name)

            done_flag.write_text("ok")


    # =============================
    # 取一个 patch
    # =============================
    def __getitem__(self, idx):

        patch_name = self.patches[idx]
        p = Path(patch_name)
        stem = p.stem
        ext  = p.suffix

        parts = stem.rsplit("_", 4)
        origin_stem = parts[0]
        i = int(parts[1])
        j = int(parts[2])
        grid_h = int(parts[3])
        grid_w = int(parts[4])

        origin_name = f"{origin_stem}{ext}"

        # ============================
        # 自己的 patch
        # ============================
        content_patch_self = Image.open(self.origin_new / patch_name).convert("RGB")
        gt_patch_self      = Image.open(self.gt_new     / patch_name).convert("RGB")

        content_t_self = self.transform(content_patch_self)  # (3,64,64)
        gt_t_self      = self.transform(gt_patch_self)       # (3,64,64)
        res_t_self     = gt_t_self - content_t_self          # (3,64,64)

        # ============================
        # 上三角 4 个邻居（固定顺序：1~4）
        # 1: (-1, -1) 左上
        # 2: (-1,  0) 正上
        # 3: (-1, +1) 右上
        # 4: ( 0, -1) 左
        # ============================
        neigh_offsets = [
            (-1, -1),  # neighbor1
            (-1,  0),  # neighbor2
            (-1, +1),  # neighbor3
            ( 0, -1),  # neighbor4
        ]

        neigh_gt_list = []
        for di, dj in neigh_offsets:
            ii = i + di
            jj = j + dj
            key = (origin_stem, ii, jj)

            if key in self.patch_map:
                # 有对应邻居 → 用邻居 GT patch
                fname = self.patch_map[key]
                n_gt = Image.open(self.gt_new / fname).convert("RGB")
                n_gt_t = self.transform(n_gt)  # (3,patch,patch)
            else:
                # 没有邻居 → 用 gt=0 填充（黑图）
                n_gt_t = torch.zeros(3, self.patch_size, self.patch_size)

            neigh_gt_list.append(n_gt_t)

        # (4,3,patch,patch)
        neigh_gt = torch.stack(neigh_gt_list, dim=0)

        # ============================
        # 缩略整图（64×64）
        # ============================
        content_full = Image.open(self.origin_dir / origin_name).convert("RGB")
        content_scaled_full = self.transform(content_full)

        # ============================
        # 绝对坐标：用自己的 (j, i, grid_w, grid_h)
        # ============================
        abs_pos = torch.tensor([j, i, grid_w, grid_h], dtype=torch.int32)

        # ============================
        # 返回
        # ============================
        return {
            "content":             self.origin_normalize(content_t_self),   # (3,64,64)
            "gt":                  self.gt_normalize(gt_t_self),            # (3,64,64)
            "res":                 self.res_normalize(res_t_self),          # (3,64,64)
            # 上三角 4 邻居的 GT（顺序固定 1~4）
            "neighbors_gt":        self.gt_normalize(neigh_gt),             # (4,3,64,64)
            "content_scaled_full": self.origin_normalize(content_scaled_full),
            "abs_pos":             abs_pos,                                 # (4,)
            #"img_id":              origin_stem,
        }


    def __len__(self):
        return len(self.patches)


class EmbroideryImgsSRDataset(Dataset):
    def __init__(self, opt, transform):
        self.opt = opt
        self.transform = transform
        self.img_256_dir = Path(opt.img_256_dir)
        self.img_512_dir = Path(opt.img_512_dir)
        
        self.normalize = opt.normalize

        # 获取所有原图文件，并假设文件名与GT图配对
        self.img_256_files = [f for f in os.listdir(self.img_256_dir) if os.path.isfile(self.img_256_dir / f)]
        random.shuffle(self.img_256_files)
        
    def __getitem__(self, idx):
        # 获取文件名
        img_name = self.img_256_files[idx]

        # 构建路径，假设GT图文件名与原图相同
        img_256_path = self.img_256_dir / img_name
        img_512_path = self.img_512_dir / img_name

        # 加载图像
        img_256_pil = Image.open(img_256_path).convert('RGB')
        img_512_pil = Image.open(img_512_path).convert('RGB')
        
        # 应用 transform
        img_256 = self.transform(img_256_pil)
        img_512 = self.transform(img_512_pil)
        
        # 同步随机翻转和旋转（如果需要，保留）
        # 如果 transform 中已经包含了这些操作，可以删除下面这行
        img_256, img_512 = random_flip_and_rotate_sync_mixed([img_256, img_512])

        # 返回原图、GT图和残差，并进行归一化
        return {
            'img_256': img_256,
            'img_512': img_512,
        }

    def __len__(self):
        return len(self.img_256_files)

class TxtBasedFractalAndSegDataset(Dataset):
    def __init__(self, opt, transform, mask_dir):
        self.mask_dir = Path(mask_dir)
        self.opt = opt
        self.transform = transform
        self.content_dir = opt.content_dir
        self.gt_dir = opt.gt_dir
        self.txt_path = opt.txt_path

        #取自train_filter_5style_1000文件夹
        self.origin_normalize =  transforms.Normalize([0.7654, 0.6939, 0.5612],
                                                [0.2391, 0.2219, 0.2166])
        #取自train_filter_5style_1000文件夹
        self.res_normalize = transforms.Normalize([-0.0088,  0.0091,  0.0557],
                                                [0.1980, 0.2054, 0.2160])

        # 加载所有样本对
        with open(self.txt_path, 'r') as f:
            lines = f.readlines()

        # 每一行: img_name style_name
        self.samples = [line.strip().split() for line in lines if len(line.strip().split()) == 3]

        random.shuffle(self.samples)

    def __getitem__(self, idx):
        img_name, style_name, style_idx = self.samples[idx]

        # 构建路径
        content_path = os.path.join(self.content_dir, img_name)
        gt_path = os.path.join(self.gt_dir, style_name, img_name)
        
        # 加载掩码
        mask_path = self.mask_dir / img_name.replace('.jpg', '.pt')  # 你也可以根据实际文件名调整
        if not mask_path.exists():
            raise FileNotFoundError(f"Mask not found: {mask_path}")
        mask_tensor = torch.load(mask_path)  # shape: [H, W] or [1, H, W]

        # 加载图像
        origin_content_img = Image.open(content_path).convert('RGB')
        gt_img = Image.open(gt_path).convert('RGB')
        
        content_img = self.transform(origin_content_img)
        gt_img = self.transform(gt_img)
        
        #同步随机翻转和旋转
        content_img, gt_img, mask_tensor = random_flip_and_rotate_sync_mixed([content_img, gt_img, mask_tensor])
        
        res_img = gt_img - content_img
        #origin_content_img = resize_img(origin_content_img)
        # # 转 numpy (HWC uint8)
        # origin_content_np = np.array(origin_content_img)
        return {
            'mask':mask_tensor,
            'content': self.origin_normalize(content_img),
            'gt': self.origin_normalize(gt_img),
            'res':self.res_normalize(res_img),
            'style_idx': style_idx
        }

    def __len__(self):
        return len(self.samples)

