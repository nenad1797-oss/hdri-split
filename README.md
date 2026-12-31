# HDRI Split

Blender **4.2–5.3+** extension that splits high-resolution `.exr` / `.hdr` environment maps into:
- a **low-res 16-bit half-float linear EXR** (`<name>/<name>_<W>px.exr`, default `1024px`) for lighting, GI, and HDR excess recovery
- an **un-tonemapped sRGB `[0, 1]` JPEG** (`<name>/<name>.jpeg`, default original width, quality `95%`) for crisp background detail

Unlike a classic JPEG-on-camera-ray split, **Hybrid HDR** mode feeds:
- **Lighting / diffuse / volume rays:** `lowres.exr`
- **Camera ray** *(and optionally glossy/transmission)*: `jpeg + max(0, lowres.exr - 1.0) * HDR_Excess`

This keeps **Compositor Glare**, **Lens Sim** (OSL bloom/glare/halation), **Saffron** (`Raw` view transform), **Flim OCIO**, and **AgX** working accurately with massive disk savings and no NaNs/Infs.

## Folder Layout (Stateless / Zero Cache)

Originals stay flat in the root folder for instant previews and add-on compatibility (e.g. Materialiq / Engon):

```text
00_HDRIs/
├── world1.exr
└── world1/
    ├── world1_1024px.exr   # linear 16-bit half-float, box-filtered, stores hdri_split:jpeg_quality header
    └── world1.jpeg         # IEC 61966-2-1 sRGB, clamped [0,1], 4:4:4
```

Detection is completely stateless (works across PCs even if the original `.exr`/`.hdr` was deleted). HDRIs loaded from `blenderkit_data/hdrs` are copied flat into your Asset Library folder with their splits placed in `<name>/`.

## UI Location

- **Shader Editor (World mode) → `N` sidebar → HDRI Split**
- Compact mirror panel in **Properties → World → HDRI Split** (closed by default)
- Includes a native **Cast Shadow Caustics** checkbox (`world.cycles.is_caustics_light`)
- **Select...** loads an HDRI directly without auto-splitting; **Batch...** processes multiple files in a background thread with a live in-panel progress bar
- **Re-Split** automatically hides when the selected EXR width, JPEG width, JPEG quality, and `Delete Original` state already match the split on disk

## Install & Test

```powershell
# Install and enable in Blender 5.3
.\install.ps1

# Run headless test suite
& "$env:LOCALAPPDATA\Programs\Blender Foundation\Blender 5.3\blender.exe" --background --factory-startup --python-exit-code 1 --python tests\test_hdri_split.py
```

## Headless / Agent Scripting API

The extension is designed to work cleanly inside `blender --background --python ...` scripts:

- `hdri_split.split_active()` and `hdri_split.batch_split()` **auto-run synchronously** when `bpy.app.background` is `True` (or when passed `sync=True`), so scripts always get completed files and wired World nodes before exiting.
- For direct Python usage (preferred in scripts):

```python
from bl_ext.user_default.hdri_split import core, nodes
import bpy

# 1. Inspect statelessly (works even if original was deleted)
info = core.inspect_hdri_path(r"C:\path\to\world1.exr")

# 2. Split (zero bpy calls, thread-safe, OCIO-independent)
if not info.has_split:
    res = core.split_hdri(
        r"C:\path\to\world1.exr",
        lowres_width=1024,      # 512 / 1024 / 2048 / 4096 / custom
        jpeg_max_width=None,    # None = original width (never upscales)
        jpeg_quality=95,
        delete_original=False,
    )
    exr_path, jpg_path, orig_path = res.lowres_exr_path, res.jpeg_path, res.original_path
else:
    exr_path, jpg_path, orig_path = info.lowres_exr_path, info.jpeg_path, info.original_path

# 3. Wire into World shader (preserves Strength & Rotation)
nodes.build_or_update_split_world(
    bpy.context.scene.world,
    lowres_exr_path=exr_path,
    jpeg_path=jpg_path,
    original_path=orig_path,
    mode="HYBRID",            # "HYBRID" (recommended) | "JPEG_ONLY" | "EXR_ONLY"
    sharp_reflections=False,  # True -> Hybrid on Glossy + Transmission too
)
```

## Verified Benchmark (`kloofendal_48d_partly_cloudy_puresky_16k.exr`, RTX 2060 OptiX, `960×540`)

| Pipeline | Hybrid PSNR vs Orig | JPEG-Only PSNR vs Orig | Hybrid Bright Energy Ratio | JPEG-Only Bright Energy Ratio |
| --- | ---: | ---: | ---: | ---: |
| Base (AgX) | **50.37 dB** | 29.85 dB | **1.0005** | 0.8143 |
| Compositor Glare (Streaks + Bloom) | **43.14 dB** | 17.65 dB | **1.0000** | 0.7736 |
| Lens Sim (OSL, OptiX) | **47.78 dB** | 30.57 dB | **0.9952** | 0.8989 |
| Saffron + Halation (`Raw`) | **46.36 dB** | 25.93 dB | **1.0006** | 0.7088 |
| Flim OCIO (`flim (default)`) | **50.91 dB** | 31.64 dB | **1.0003** | 0.8583 |
| Standard (sRGB) | **51.65 dB** | 50.81 dB | **0.9998** | 0.9991 |

- Disk size: `1,075.70 MB` → **`15.40 MB`** (70× smaller)
- Note: on 6 GB GPUs, capping `jpeg_max_width` at `8192` (~132 MB GPU texture) or `4096` (~36 MB GPU texture) saves far more VRAM and CPU sync RAM than a `16384` JPEG (~512 MB GPU texture / ~6 GB sync peak RAM).
