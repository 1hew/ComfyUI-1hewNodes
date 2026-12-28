from comfy_api.latest import io
import cv2
import numpy as np
import torch
from PIL import Image, ImageColor

class ImageStrokeByMask(io.ComfyNode):
    """
    图像遮罩描边节点
    对输入图像的指定遮罩区域进行描边处理
    """
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="1hew_ImageStrokeByMask",
            display_name="Image Stroke by Mask",
            category="1hewNodes/image",
            inputs=[
                io.Image.Input("image"),
                io.Mask.Input("mask", optional=True),
                io.Combo.Input(
                    "mode",
                    options=["outside", "center", "inside"],
                    default="outside",
                ),
                io.Int.Input("stroke_width", default=20, min=0, max=1000, step=1),
                io.String.Input("stroke_color", default="1.0"),
            ],
            outputs=[
                io.Image.Output(display_name="image"),
                io.Mask.Output(display_name="mask"),
            ],
        )

    @classmethod
    async def execute(
        cls,
        image: torch.Tensor,
        mask: torch.Tensor | None = None,
        mode: str = "outside",
        stroke_width: int = 20,
        stroke_color: str = "1.0",
    ) -> io.NodeOutput:
        """应用描边遮罩效果 - 支持批处理，简化逻辑"""
        if mask is None:
            if image.ndim != 4 or image.shape[-1] < 4:
                raise ValueError(
                    "mask is required when input image has no alpha channel."
                )
            mask = image[..., 3]

        output_alpha = image.ndim == 4 and image.shape[-1] >= 4

        # 获取批次大小
        batch_size = image.shape[0]
        mask_batch_size = mask.shape[0]
        
        # 确定最大批次大小
        max_batch_size = max(batch_size, mask_batch_size)
        
        output_images = []
        output_masks = []
        
        for i in range(max_batch_size):
            # 使用循环索引获取对应的输入
            img_idx = i % batch_size
            mask_idx = i % mask_batch_size
            
            # 转换当前批次的输入
            current_image = image[img_idx:img_idx+1]
            current_mask = mask[mask_idx:mask_idx+1]
            
            image_pil = cls.tensor_to_pil(current_image)
            mask_pil = cls.tensor_to_pil(current_mask)
            
            # 确保图像和遮罩尺寸一致
            if image_pil.size != mask_pil.size:
                mask_pil = mask_pil.resize(image_pil.size, Image.Resampling.LANCZOS)
            
            # 解析描边颜色
            stroke_rgb = cls.parse_color(stroke_color, image_pil, mask_pil)
            
            # 创建描边遮罩
            stroke_mask_pil = cls.create_stroke_mask(mask_pil, stroke_width, mode)

            # 创建输出图像（黑色背景）
            output_image = Image.new('RGB', image_pil.size, (0, 0, 0))

            # 先粘贴原始图像内容到原始遮罩区域
            output_image.paste(image_pil, mask=mask_pil)

            # 再将描边区域填充为指定颜色（内/中描边会覆盖遮罩内边缘）
            stroke_color_image = Image.new('RGB', image_pil.size, stroke_rgb)
            output_image.paste(stroke_color_image, mask=stroke_mask_pil)

            # 4 通道输入输出 RGBA，alpha 为描边与原始遮罩的并集
            if output_alpha:
                alpha_np = np.maximum(
                    np.array(mask_pil), np.array(stroke_mask_pil)
                )
                alpha_pil = Image.fromarray(alpha_np.astype(np.uint8), 'L')
                output_image = output_image.convert('RGBA')
                output_image.putalpha(alpha_pil)

            # 输出的 mask 为绘制的描边区域
            output_mask_pil = stroke_mask_pil
            
            # 转换回tensor并添加到列表
            output_image_tensor = cls.pil_to_tensor(output_image)
            output_mask_tensor = cls.pil_to_tensor(output_mask_pil)
            
            output_images.append(output_image_tensor)
            output_masks.append(output_mask_tensor)
        
        # 合并批次
        device = image.device
        final_images = torch.cat(output_images, dim=0).to(device)
        final_masks = torch.cat(output_masks, dim=0).to(device)
        
        return io.NodeOutput(final_images, final_masks)
    @staticmethod
    def tensor_to_pil(tensor):
        """将tensor转换为PIL图像，自动处理alpha通道"""
        if tensor.dim() == 4:
            tensor = tensor.squeeze(0)
        
        if tensor.dim() == 3:
            if tensor.shape[2] == 3:
                # RGB图像
                np_img = (tensor.detach().cpu().numpy() * 255).astype(np.uint8)
                return Image.fromarray(np_img, 'RGB')
            elif tensor.shape[2] == 4:
                # RGBA图像，去除alpha通道
                tensor = tensor[:, :, :3]  # 只保留RGB通道
                np_img = (tensor.detach().cpu().numpy() * 255).astype(np.uint8)
                return Image.fromarray(np_img, 'RGB')
            elif tensor.shape[0] == 1:
                # 批次维度的遮罩 [1, H, W]
                tensor = tensor.squeeze(0)
                np_img = (tensor.detach().cpu().numpy() * 255).astype(np.uint8)
                return Image.fromarray(np_img, 'L')
            else:
                # 可能是 [H, W, 1] 格式的遮罩
                if tensor.shape[2] == 1:
                    tensor = tensor.squeeze(2)
                    np_img = (tensor.detach().cpu().numpy() * 255).astype(np.uint8)
                    return Image.fromarray(np_img, 'L')
                else:
                    raise ValueError(f"不支持的3维tensor形状: {tensor.shape}")
        elif tensor.dim() == 2:
            # 灰度图像/遮罩
            np_img = (tensor.detach().cpu().numpy() * 255).astype(np.uint8)
            return Image.fromarray(np_img, 'L')
        else:
            raise ValueError(f"不支持的tensor维度: {tensor.shape}")
    
    @staticmethod
    def pil_to_tensor(pil_img):
        """将PIL图像转换为tensor"""
        if pil_img.mode == 'RGB':
            np_img = np.array(pil_img).astype(np.float32) / 255.0
            return torch.from_numpy(np_img).unsqueeze(0)
        elif pil_img.mode == 'RGBA':
            np_img = np.array(pil_img).astype(np.float32) / 255.0
            return torch.from_numpy(np_img).unsqueeze(0)
        elif pil_img.mode == 'L':
            np_img = np.array(pil_img).astype(np.float32) / 255.0
            return torch.from_numpy(np_img).unsqueeze(0)  # 添加批次维度 [1, H, W]
        else:
            raise ValueError(f"不支持的PIL图像模式: {pil_img.mode}")
    
    @staticmethod
    def parse_color(color_str, image_pil=None, mask_pil=None):
        if color_str is None:
            return (255, 255, 255)
        text = str(color_str).strip().lower()
        if text in ("a", "average", "avg") and image_pil is not None:
            img = np.array(image_pil.convert("RGB")).astype(np.float32)
            avg = img.mean(axis=(0, 1))
            return (int(avg[0]), int(avg[1]), int(avg[2]))
        if text in ("mk", "mask") and image_pil is not None and mask_pil is not None:
            img = np.array(image_pil.convert("RGB")).astype(np.float32)
            mk = np.array(mask_pil).astype(np.float32) / 255.0
            if mk.shape[:2] != img.shape[:2]:
                mk = (
                    np.array(
                        mask_pil.resize(image_pil.size, Image.Resampling.LANCZOS)
                    ).astype(np.float32)
                    / 255.0
                )
            m3 = np.repeat(mk[:, :, None], 3, axis=2)
            c = float(mk.sum())
            if c > 0.0:
                avg = (img * m3).sum(axis=(0, 1)) / c
            else:
                avg = img.mean(axis=(0, 1))
            return (int(avg[0]), int(avg[1]), int(avg[2]))
        if text.startswith("(") and text.endswith(")"):
            text = text[1:-1].strip()
        single = {
            "r": "red",
            "g": "lime",
            "b": "blue",
            "c": "cyan",
            "m": "magenta",
            "y": "yellow",
            "k": "black",
            "w": "white",
            "o": "orange",
            "p": "purple",
            "n": "brown",
            "s": "silver",
            "l": "lime",
            "i": "indigo",
            "v": "violet",
            "t": "turquoise",
            "f": "fuchsia",
            "h": "hotpink",
            "d": "darkblue",
        }
        if len(text) == 1 and text in single:
            text = single[text]
        try:
            v = float(text)
            if 0.0 <= v <= 1.0:
                g = int(v * 255)
                return (g, g, g)
        except Exception:
            pass
        if "," in text:
            try:
                parts = [p.strip() for p in text.split(",")]
                if len(parts) >= 3:
                    r = float(parts[0])
                    g = float(parts[1])
                    b = float(parts[2])
                    if max(r, g, b) <= 1.0:
                        return (
                            int(r * 255),
                            int(g * 255),
                            int(b * 255),
                        )
                    return (int(r), int(g), int(b))
            except Exception:
                pass
        hex_text = text[1:] if text.startswith("#") else text
        if len(hex_text) in (3, 6):
            try:
                if len(hex_text) == 3:
                    hex_text = "".join(ch * 2 for ch in hex_text)
                r = int(hex_text[0:2], 16)
                g = int(hex_text[2:4], 16)
                b = int(hex_text[4:6], 16)
                return (r, g, b)
            except ValueError:
                pass
        try:
            rgb = ImageColor.getrgb(text)
            return (rgb[0], rgb[1], rgb[2])
        except Exception:
            return (255, 255, 255)
    
    @staticmethod
    def create_stroke_mask(mask_pil, stroke_width, mode="outside"):
        # 将PIL遮罩转换为numpy数组
        mask_np = np.array(mask_pil)

        width = max(int(stroke_width), 0)
        if width == 0:
            return Image.fromarray(np.zeros_like(mask_np, dtype=np.uint8), 'L')

        if mode == "inside":
            # 内描边：原始遮罩 - 腐蚀后的遮罩
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width * 2 + 1, width * 2 + 1))
            eroded_mask = cv2.erode(mask_np, kernel, iterations=1)
            stroke_mask = mask_np.astype(np.int16) - eroded_mask.astype(np.int16)
        elif mode == "center":
            # 中描边：以边界为中心，向外扩张 outer、向内腐蚀 inner，合计宽度为 width
            outer = (width + 1) // 2
            inner = width // 2
            outer_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (outer * 2 + 1, outer * 2 + 1))
            dilated_mask = cv2.dilate(mask_np, outer_kernel, iterations=1)
            if inner > 0:
                inner_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (inner * 2 + 1, inner * 2 + 1))
                eroded_mask = cv2.erode(mask_np, inner_kernel, iterations=1)
            else:
                eroded_mask = mask_np
            stroke_mask = dilated_mask.astype(np.int16) - eroded_mask.astype(np.int16)
        else:
            # 外描边：膨胀后的遮罩 - 原始遮罩
            stroke_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width * 2 + 1, width * 2 + 1))
            dilated_mask = cv2.dilate(mask_np, stroke_kernel, iterations=1)
            stroke_mask = dilated_mask.astype(np.int16) - mask_np.astype(np.int16)

        # 确保值在0-255范围内
        stroke_mask = np.clip(stroke_mask, 0, 255).astype(np.uint8)

        # 返回描边遮罩
        stroke_mask_pil = Image.fromarray(stroke_mask, 'L')

        return stroke_mask_pil

