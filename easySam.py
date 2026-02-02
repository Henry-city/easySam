import os
import glob
import torch
import numpy as np
from PIL import Image

from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


########################################
# 配置区（你只需要改这里）
########################################

BASE_DIR = "/home/tangyuan/project/map/dggt/data/099"   # 你的图片文件夹（里面有 image 子文件夹）
PROMPTS = [
    "sky"
]  # 可能有多个 prompt，就放在这个列表里

# 是否分别保存每一类中每一个物体的mask
SAVE_INDIVIDUAL_MASKS = False  # 设为 True 时，会为每个 prompt 的每个物体单独保存 mask


########################################
# 主逻辑
########################################

def list_images(image_dir):
    exts = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff", "*.webp"]
    paths = []
    for e in exts:
        paths.extend(glob.glob(os.path.join(image_dir, e)))
    paths.sort()
    return paths

def to_numpy_mask(m):
    if isinstance(m, torch.Tensor):
        m = m.detach().cpu().float().numpy()
    return m

def pick_best_mask(masks, scores=None):
    masks = to_numpy_mask(masks)
    # if masks.ndim == 2:
    #     return masks > 0.5

    # # masks: (N, H, W)
    # if scores is not None:
    #     scores = to_numpy_mask(scores).reshape(-1)
    #     idx = int(np.argmax(scores))
    #     return masks[idx] > 0.5
    # else:
    #     # 没分数就全并
    #     return np.any(masks > 0.5, axis=0)
    #####全部合并
    return np.any(masks > 0.5, axis=0) 

def save_individual_mask(mask, save_path):
    """保存单个 mask 图像"""
    mask = np.squeeze(mask)  # 确保是 (H, W) 形状
    save_mask = (mask.astype(np.uint8) * 255)
    save_img = Image.fromarray(save_mask, mode="L")
    save_img.save(save_path)

def main():
    image_dir = os.path.join(BASE_DIR, "images")
    mask_dir = os.path.join(BASE_DIR, "masks")
    os.makedirs(mask_dir, exist_ok=True)
    
    # 如果开启了单独保存，创建子目录
    if SAVE_INDIVIDUAL_MASKS:
        individual_mask_dir = os.path.join(mask_dir, "individual")
        os.makedirs(individual_mask_dir, exist_ok=True)

    img_paths = list_images(image_dir)
    if len(img_paths) == 0:
        print(f"[WARN] No images found in: {image_dir}")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = build_sam3_image_model()
    model.to(device)
    model.eval()
    processor = Sam3Processor(model)


    for p in img_paths:
        # import pdb; pdb.set_trace()
        img = Image.open(p)
        state = processor.set_image(img)

        union_mask = None
        fname = os.path.basename(p)
        fname_base, fname_ext = os.path.splitext(fname)

        for prompt in PROMPTS:
            out = processor.set_text_prompt(state=state, prompt=prompt)
            masks, boxes, scores = out["masks"], out["boxes"], out["scores"]

            if masks is None:
                print(f"[WARN] {prompt} mask is none for {fname}")
                continue

            # 转换 masks 为 numpy
            masks_np = to_numpy_mask(masks)  # 形状: (N, 1, H, W) 或 (N, H, W)
            
            # 如果开启了单独保存功能
            if SAVE_INDIVIDUAL_MASKS:
                # 确保 masks 是 (N, 1, H, W) 或 (N, H, W) 形状
                if masks_np.ndim == 4 and masks_np.shape[1] == 1:
                    masks_np = masks_np.squeeze(1)  # 变成 (N, H, W)
                
                num_masks = masks_np.shape[0]
                
                # 清理 prompt 名称，用于文件名（替换空格和特殊字符）
                prompt_clean = prompt.replace(" ", "_").replace("/", "_").replace("\\", "_")
                
                # 保存每个物体的 mask
                for idx in range(num_masks):
                    individual_mask = masks_np[idx] > 0.5  # (H, W) bool
                    individual_fname = f"{fname_base}_{prompt_clean}_{idx:03d}{fname_ext}"
                    individual_path = os.path.join(individual_mask_dir, individual_fname)
                    save_individual_mask(individual_mask, individual_path)
                    print(f"[INDIVIDUAL] {fname} -> {prompt} mask #{idx} -> {individual_path}")

            # 合并所有 mask（原有逻辑）
            best = pick_best_mask(masks, scores)

            if union_mask is None:
                union_mask = best
            else:
                union_mask = np.logical_or(union_mask, best)

        # 保存合并后的 mask（原有逻辑）
        if union_mask is None:
            union_mask = np.zeros((img.height, img.width), dtype=bool)

        union_mask = np.squeeze(union_mask)          # ✅ 关键：压成 (H, W)
        save_mask = (union_mask.astype(np.uint8) * 255)
        save_img = Image.fromarray(save_mask, mode="L")

        save_path = os.path.join(mask_dir, fname)
        save_img.save(save_path)

        print(f"[OK] {fname} -> {save_path}")

if __name__ == "__main__":
    main()