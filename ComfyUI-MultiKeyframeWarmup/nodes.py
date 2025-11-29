
import torch

class MultiKeyframeWarmup:
    """
    Multi-Keyframe Warmup Timeline Node

    - Up to 8 keyframe images (image1–image8)
    - Number of keyframes is inferred from how many image inputs are actually connected
    - Even or manual spacing along the timeline
    - Warmup ramp before each keyframe (both image and mask)
    - Fixed mid-gray background (0.5) for non-keyframe / non-warmup frames
    - Outputs:
        images : full timeline [T, C, H, W]
        masks  : timeline mask [T, H, W]
        keyframes : just the connected keyframe images batched [N, C, H, W] (no gray, no warmup)
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                # Required base images
                "image1": ("IMAGE",),
                "image2": ("IMAGE",),
                "image3": ("IMAGE",),
                "image4": ("IMAGE",),

                # Timeline length
                "num_frames": (
                    "INT",
                    {
                        "default": 120,
                        "min": 4,
                        "max": 4096,
                        "step": 1,
                    },
                ),

                # Spacing mode
                "spacing_mode": (
                    ["even", "manual"],
                ),

                # Warmup frames before keyframes
                "warmup_frames": (
                    "INT",
                    {
                        "default": 2,
                        "min": 0,
                        "max": 64,
                        "step": 1,
                    },
                ),

                # Manual frame indices (only the first N are used)
                "frame_1": ("INT", {"default": 0,  "min": 0, "max": 4095, "step": 1}),
                "frame_2": ("INT", {"default": 10, "min": 0, "max": 4095, "step": 1}),
                "frame_3": ("INT", {"default": 20, "min": 0, "max": 4095, "step": 1}),
                "frame_4": ("INT", {"default": 30, "min": 0, "max": 4095, "step": 1}),
                "frame_5": ("INT", {"default": 40, "min": 0, "max": 4095, "step": 1}),
                "frame_6": ("INT", {"default": 50, "min": 0, "max": 4095, "step": 1}),
                "frame_7": ("INT", {"default": 60, "min": 0, "max": 4095, "step": 1}),
                "frame_8": ("INT", {"default": 70, "min": 0, "max": 4095, "step": 1}),
            },
            "optional": {
                # Optional extra images (5–8)
                "image5": ("IMAGE",),
                "image6": ("IMAGE",),
                "image7": ("IMAGE",),
                "image8": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE")
    RETURN_NAMES = ("images", "masks", "keyframes")
    FUNCTION = "build_sequence"
    CATEGORY = "video/timeline"

    def _prepare_single_frame(self, img):
        """Ensure image shape = [1, C, H, W]."""
        if img.ndim == 3:
            img = img.unsqueeze(0)
        if img.shape[0] > 1:
            img = img[:1]
        return img

    def build_sequence(
        self,
        image1,
        image2,
        image3,
        image4,
        num_frames,
        spacing_mode,
        warmup_frames,
        frame_1,
        frame_2,
        frame_3,
        frame_4,
        frame_5,
        frame_6,
        frame_7,
        frame_8,
        image5=None,
        image6=None,
        image7=None,
        image8=None,
    ):
        # Collect all possible images
        all_imgs = [
            image1,
            image2,
            image3,
            image4,
            image5,
            image6,
            image7,
            image8,
        ]

        # Keep only connected (non-None) images
        available_imgs = [img for img in all_imgs if img is not None]

        if len(available_imgs) == 0:
            raise ValueError("MultiKeyframeWarmup: At least one image input must be connected.")

        # Number of keyframes = number of connected images
        N = len(available_imgs)

        # Normalize all used images to [1, C, H, W]
        used_imgs = [self._prepare_single_frame(img) for img in available_imgs]

        # Validate resolution
        h, w = used_imgs[0].shape[2], used_imgs[0].shape[3]
        for idx, im in enumerate(used_imgs[1:], start=2):
            if im.shape[2] != h or im.shape[3] != w:
                raise ValueError(
                    f"All keyframe images must match resolution. First is {h}x{w}, "
                    f"but image {idx} is {im.shape[2]}x{im.shape[3]}."
                )

        # Ensure sane timeline params
        num_frames = max(int(num_frames), 1)
        warmup_frames = max(int(warmup_frames), 0)
        T = num_frames

        device = used_imgs[0].device
        dtype = used_imgs[0].dtype
        C = used_imgs[0].shape[1]

        # Fixed mid-gray background
        gray_level = 0.5
        gray = torch.full((1, C, h, w), float(gray_level), device=device, dtype=dtype)

        # Allocate outputs
        images_out = gray.repeat(T, 1, 1, 1)           # [T, C, H, W]
        masks_out = torch.zeros((T, h, w), device=device, dtype=dtype)  # [T, H, W]

        # Manual frame indices (we only use first N)
        manual_frames = [
            frame_1, frame_2, frame_3, frame_4,
            frame_5, frame_6, frame_7, frame_8
        ][:N]

        # Determine keyframe anchor indices
        if spacing_mode == "manual":
            # Clamp and sort
            key_idx = [
                max(0, min(T - 1, int(f)))
                for f in manual_frames
            ]
            key_idx = sorted(key_idx)
        else:
            # Even spacing
            if N == 1:
                key_idx = [T // 2]
            else:
                key_idx = [
                    round(i * (T - 1) / (N - 1))
                    for i in range(N)
                ]

        # Apply keyframes and warmups
        for anchor, img_tensor in zip(key_idx, used_imgs):
            img = img_tensor[0]  # [C, H, W]

            # Full keyframe
            images_out[anchor] = img
            masks_out[anchor] = 1.0

            # Warmup frames before anchor
            W = warmup_frames
            for d in range(1, W + 1):
                t = anchor - d
                if t < 0:
                    break

                alpha = (W + 1 - d) / float(W + 1)

                # Blend gray + image
                blended = gray[0] * (1.0 - alpha) + img * alpha

                # If something already wrote a stronger mask here, keep that
                current_mask = masks_out[t, 0, 0].item()
                if alpha <= current_mask:
                    continue

                images_out[t] = blended
                masks_out[t] = alpha

        # Build keyframes-only batch [N, C, H, W]
        keyframes_batch = torch.cat(used_imgs, dim=0)

        return images_out, masks_out, keyframes_batch


NODE_CLASS_MAPPINGS = {
    "MultiKeyframeWarmup": MultiKeyframeWarmup,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MultiKeyframeWarmup": "Multi-Keyframe Warmup Timeline",
}
