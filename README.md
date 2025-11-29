Multi-Keyframe Warmup Timeline for ComfyUI

Multi-Keyframe Warmup Timeline is a ComfyUI custom node that builds a fully-controlled video timeline from 1–8 keyframe images. It generates smooth warmup ramps into each keyframe, supports even or manual spacing, and outputs clean masks compatible with WAN, HuMo, VACE, and other video-to-video pipelines.

This node replaces entire Start/End/Blend/Replace spaghetti graphs with a single, predictable, drop-in timeline generator.

✨ Features

Accepts 1–8 keyframe images (extra inputs optional)

Automatically detects how many are connected — no config needed

Even spacing or manual frame index placement

Warmup ramp frames before each keyframe
(blended gray → image with matching ramped masks)

Outputs:

images: full timeline [T, C, H, W]

masks: single-channel [T, H, W]

keyframes: clean batch of just the connected keyframes [N, C, H, W]

Fixed 50% gray background for non-keyframe frames

Resolution is auto-validated across all connected inputs

Compatible with:

WAN Video Wrapper

WAN HuMo & FLF pipelines

ComfyUI AnimateDiff-style flows

Custom temporal workflows

📦 Installation

Clone or download this repository into your ComfyUI custom_nodes directory:

ComfyUI/custom_nodes/ComfyUI-MultiKeyframeWarmup/


Restart ComfyUI.

The node will appear under:

video / timeline
→ Multi-Keyframe Warmup Timeline


No additional dependencies required.

🧠 How It Works

The node analyzes which image inputs are actually connected and treats those as keyframes. For each keyframe:

A pure keyframe is inserted into the timeline.

A configurable number of warmup frames are generated before it:

Blended between gray and the keyframe image

With masks ramping from 0 → 1

Gaps are filled with mid-gray frames.

Even or manual spacing determines anchor locations.

Masks are emitted as 3D tensors so they work out-of-the-box with WAN video tools.

🛠 Inputs
Input	Description

image1–image4	Required keyframe inputs

image5–image8	Optional keyframe inputs

num_frames	Length of the output timeline

warmup_frames	Number of ramp frames before each keyframe

spacing_mode	"even" or "manual"

frame_1–frame_8	Manual frame indices (used only in manual mode)

📤 Outputs

Output	Shape	Description

images	[T, C, H, W]	Full timeline: gray + warmups + keyframes

masks	[T, H, W]	Ramped masks aligned with timeline

keyframes	[N, C, H, W]	Only the connected keyframe image batch

📘 Example Use Cases

WAN/HuMo video generation

Punch-in or punch-out between scenes

Smooth transitions between character poses

Auto-timeline construction for v2v workflows

Pre-conditioning video pipelines with predictable structure

📄 License

MIT License — free to use, modify, and integrate into your own node packs.





⭐ If this node helps your workflow…

Give the repo a star! It helps others discover it and supports further development.
