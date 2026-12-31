from __future__ import annotations

import ctypes
import ctypes.wintypes
import json
import math
import os
import sys
import time
from pathlib import Path

import bpy
import numpy as np
import OpenImageIO as oiio
from mathutils import Vector

OUT_DIR = Path(os.environ.get("HDRI_STRESS_OUT", str(Path(__file__).resolve().parent / "stress_renders")))
OUT_DIR.mkdir(parents=True, exist_ok=True)

BLENDER_DOCS = Path(os.environ.get("HDRI_BLENDER_DOCS", str(Path.home() / "Documents" / "Blender")))
ASSET_LIB = Path(os.environ.get("HDRI_ASSET_LIB", str(BLENDER_DOCS / "AssetLibrary")))
HDRI_DIR = ASSET_LIB / "00_HDRIs"
ORIG_EXR = HDRI_DIR / "kloofendal_48d_partly_cloudy_puresky_16k.exr"
SPLIT_DIR = HDRI_DIR / "kloofendal_48d_partly_cloudy_puresky_16k"
LOWRES_EXR = SPLIT_DIR / "kloofendal_48d_partly_cloudy_puresky_16k_1024px.exr"
SPLIT_JPG = SPLIT_DIR / "kloofendal_48d_partly_cloudy_puresky_16k.jpeg"
SAFFRON_BLEND = ASSET_LIB / "06_Compositor" / "Saffron" / "Saffron-main" / "Saffron v0.3.1.blend"
FLIM_OCIO = BLENDER_DOCS / "ColorManagement" / "flim" / "config.ocio"

MODE = os.environ.get("HDRI_STRESS_MODE", "ALL")  # "FAST_SPLITS", "ORIG_ONLY", "LENS_SIM", "POST", "FLIM"


def _log(msg: str) -> None:
    print(msg, flush=True)


def _peak_ram_mb() -> float:
    """Return Windows process PeakWorkingSetSize in MB."""
    try:
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.wintypes.DWORD),
                ("PageFaultCount", ctypes.wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        h = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
            return round(pmc.PeakWorkingSetSize / (1024 * 1024), 1)
    except Exception:
        pass
    return -1.0


def _find_sun_direction_from_exr(exr_path: Path) -> tuple[float, float, Vector]:
    buf = oiio.ImageBuf(str(exr_path))
    buf.read(force=True, convert=oiio.FLOAT)
    px = np.asarray(buf.get_pixels(oiio.FLOAT), dtype=np.float32)
    h, w, _ = px.shape
    lum = px.mean(axis=2)
    iy, ix = np.unravel_index(np.argmax(lum), lum.shape)
    u = (ix + 0.5) / w
    v = (iy + 0.5) / h
    # Blender Equirectangular mapping (Generated -> image):
    # u = 0.5 - atan2(y, x) / (2*pi);  v=0 is +Z, v=1 is -Z
    phi = (0.5 - u) * 2.0 * math.pi
    theta = v * math.pi
    dx = math.sin(theta) * math.cos(phi)
    dy = math.sin(theta) * math.sin(phi)
    dz = math.cos(theta)
    return u, v, Vector((dx, dy, dz)).normalized()


def _setup_cycles(scene: bpy.types.Scene, samples: int = 24, osl: bool = False) -> str:
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.seed = 42
    scene.cycles.shading_system = osl

    cprefs = bpy.context.preferences.addons["cycles"].preferences
    cprefs.get_devices()
    cprefs.compute_device_type = "OPTIX"
    enabled_one = False
    for d in cprefs.devices:
        if d.type == "OPTIX" and not enabled_one:
            d.use = True
            enabled_one = True
        else:
            d.use = False
    if enabled_one:
        scene.cycles.device = "GPU"
        return "OPTIX"
    scene.cycles.device = "CPU"
    return "CPU"


def _look_at(obj: bpy.types.Object, target: Vector) -> None:
    obj.rotation_euler = (target - obj.location).to_track_quat("-Z", "Y").to_euler()


def _build_scene(sun_dir: Vector) -> tuple[bpy.types.Scene, bpy.types.Object]:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.resolution_percentage = 50  # 960x540 (50%)
    scene.render.image_settings.color_mode = "RGB"

    horiz = Vector((sun_dir.x, sun_dir.y, 0.0)).normalized()
    right = horiz.cross(Vector((0, 0, 1))).normalized()

    # Camera looking toward sun tilted down slightly so sun sits upper-center and spheres lower-center.
    cam_data = bpy.data.cameras.new("StressCam")
    cam_data.lens = 20.0
    cam_obj = bpy.data.objects.new("StressCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    cam_obj.location = Vector((0.0, 0.0, 0.0))

    aim_dir = (sun_dir + Vector((0, 0, -0.32))).normalized()
    _look_at(cam_obj, cam_obj.location + aim_dir * 10.0)

    # Position spheres right in front of the camera's lower half.
    cam_fwd = aim_dir
    cam_up = right.cross(cam_fwd).normalized()
    center = cam_fwd * 5.0 - cam_up * 1.15

    def _add_sphere(name: str, loc: Vector, radius: float, mat: bpy.types.Material) -> None:
        bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=radius, location=loc)
        obj = bpy.context.active_object
        obj.name = name
        bpy.ops.object.shade_smooth()
        obj.data.materials.append(mat)

    m_chrome = bpy.data.materials.new("Chrome")
    m_chrome.use_nodes = True
    b = m_chrome.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (0.96, 0.96, 0.98, 1.0)
    b.inputs["Metallic"].default_value = 1.0
    b.inputs["Roughness"].default_value = 0.015
    _add_sphere("ChromeSphere", center - right * 1.55, 0.78, m_chrome)

    m_gold = bpy.data.materials.new("BrushedGold")
    m_gold.use_nodes = True
    b = m_gold.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (0.90, 0.74, 0.45, 1.0)
    b.inputs["Metallic"].default_value = 1.0
    b.inputs["Roughness"].default_value = 0.25
    _add_sphere("BrushedSphere", center, 0.68, m_gold)

    m_glass = bpy.data.materials.new("Glass")
    m_glass.use_nodes = True
    b = m_glass.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    b.inputs["Roughness"].default_value = 0.01
    b.inputs["IOR"].default_value = 1.5
    b.inputs["Transmission Weight"].default_value = 1.0
    _add_sphere("GlassSphere", center + right * 1.55, 0.78, m_glass)

    world = bpy.data.worlds.new("StressWorld")
    scene.world = world
    world.use_nodes = True
    return scene, cam_obj


def _set_world_variant(world: bpy.types.World, variant: str, exr_override: Path | None = None) -> None:
    from bl_ext.user_default.hdri_split import nodes as hs_nodes

    if variant == "ORIG":
        hs_nodes.restore_original_world(world, exr_override or ORIG_EXR)
    elif variant == "HYBRID":
        hs_nodes.build_or_update_split_world(world, LOWRES_EXR, SPLIT_JPG, ORIG_EXR, mode="HYBRID", sharp_reflections=False)
    elif variant == "HYBRID_REFL":
        hs_nodes.build_or_update_split_world(world, LOWRES_EXR, SPLIT_JPG, ORIG_EXR, mode="HYBRID", sharp_reflections=True)
    elif variant == "JPEG_ONLY":
        hs_nodes.build_or_update_split_world(world, LOWRES_EXR, SPLIT_JPG, ORIG_EXR, mode="JPEG_ONLY", sharp_reflections=False)
    elif variant == "EXR_ONLY":
        hs_nodes.build_or_update_split_world(world, LOWRES_EXR, SPLIT_JPG, ORIG_EXR, mode="EXR_ONLY", sharp_reflections=False)
    else:
        raise ValueError(variant)


def _read_img_float(path: Path) -> np.ndarray:
    buf = oiio.ImageBuf(str(path))
    buf.read(force=True, convert=oiio.FLOAT)
    return np.asarray(buf.get_pixels(oiio.FLOAT), dtype=np.float32)


def _render_raw_exr(scene: bpy.types.Scene, out_exr: Path, variant: str, exr_override: Path | None = None) -> dict:
    _set_world_variant(scene.world, variant, exr_override=exr_override)
    scene.use_nodes = False
    scene.compositing_node_group = None
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.render.filepath = str(out_exr)
    t0 = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    dt = time.perf_counter() - t0
    px = _read_img_float(out_exr)
    info = {
        "variant": variant,
        "render_s": round(dt, 2),
        "peak_ram_mb": _peak_ram_mb(),
        "min": round(float(px.min()), 4),
        "median": round(float(np.median(px)), 4),
        "p99": round(float(np.percentile(px, 99)), 4),
        "max": round(float(px.max()), 2),
        "pct_gt_1": round(float((px.max(axis=2) > 1.0).mean() * 100.0), 2),
        "nans": int(np.isnan(px).sum()),
    }
    _log(f"  [RENDER {variant}] {dt:.2f}s | peakRAM={info['peak_ram_mb']}MB | max={info['max']} | >1.0={info['pct_gt_1']}% | nan={info['nans']}")
    return info


def _apply_comp_to_exr(src_exr: Path, out_png: Path, comp_mode: str, view_transform: str) -> None:
    """Run Blender's Compositor + View Transform on a saved linear EXR in < 1 second."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.render.resolution_x = 960
    scene.render.resolution_y = 540
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0

    img = bpy.data.images.load(str(src_exr), check_existing=False)
    try:
        img.colorspace_settings.name = "Linear Rec.709"
    except TypeError:
        img.colorspace_settings.name = "Non-Color"

    scene.use_nodes = True
    ng = bpy.data.node_groups.new(f"Post_{comp_mode}", "CompositorNodeTree")
    ng.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    n_img = ng.nodes.new("CompositorNodeImage")
    n_img.image = img
    n_img.location = (-700, 0)
    n_out = ng.nodes.new("NodeGroupOutput")
    n_out.location = (600, 0)

    if comp_mode == "NONE":
        ng.links.new(n_img.outputs["Image"], n_out.inputs["Image"])
        scene.view_settings.view_transform = view_transform
    elif comp_mode == "GLARE":
        streaks = ng.nodes.new("CompositorNodeGlare")
        streaks.location = (-300, 0)
        streaks.inputs["Type"].default_value = "Streaks"
        streaks.inputs["Quality"].default_value = "High"
        streaks.inputs["Threshold"].default_value = 2.0
        streaks.inputs["Strength"].default_value = 1.0
        streaks.inputs["Streaks"].default_value = 6
        streaks.inputs["Fade"].default_value = 0.92
        streaks.inputs["Size"].default_value = 0.7

        bloom = ng.nodes.new("CompositorNodeGlare")
        bloom.location = (100, 0)
        bloom.inputs["Type"].default_value = "Bloom"
        bloom.inputs["Quality"].default_value = "High"
        bloom.inputs["Threshold"].default_value = 1.5
        bloom.inputs["Strength"].default_value = 1.0
        bloom.inputs["Size"].default_value = 0.75

        ng.links.new(n_img.outputs["Image"], streaks.inputs["Image"])
        ng.links.new(streaks.outputs["Image"], bloom.inputs["Image"])
        ng.links.new(bloom.outputs["Image"], n_out.inputs["Image"])
        scene.view_settings.view_transform = view_transform
    elif comp_mode == "SAFFRON":
        needed = ["Saffron Grade", "Saffron Effects", "[View] flim v1.2.0 default"]
        with bpy.data.libraries.load(str(SAFFRON_BLEND), link=False) as (src, dst):
            dst.node_groups = [n for n in needed if n in src.node_groups]
        n_grade = ng.nodes.new("CompositorNodeGroup")
        n_grade.node_tree = bpy.data.node_groups["Saffron Grade"]
        n_grade.location = (-380, 0)
        n_fx = ng.nodes.new("CompositorNodeGroup")
        n_fx.node_tree = bpy.data.node_groups["Saffron Effects"]
        n_fx.location = (-80, 0)
        for inp in n_fx.inputs:
            if "halation" in inp.name.lower() and inp.type == "VALUE":
                inp.default_value = 0.8
        n_view = ng.nodes.new("CompositorNodeGroup")
        n_view.node_tree = bpy.data.node_groups["[View] flim v1.2.0 default"]
        n_view.location = (220, 0)
        ng.links.new(n_img.outputs["Image"], n_grade.inputs[0])
        ng.links.new(n_grade.outputs[0], n_fx.inputs[0])
        ng.links.new(n_fx.outputs[0], n_view.inputs[0])
        ng.links.new(n_view.outputs[0], n_out.inputs["Image"])
        scene.view_settings.view_transform = "Raw"

    scene.compositing_node_group = ng
    scene.render.filepath = str(out_png)
    # Render a single fast empty dummy frame? No! Use compositor via image save_render or render with 1 sample and no world!
    scene.cycles.samples = 1
    scene.render.render(write_still=True) if False else bpy.ops.render.render(write_still=True)


def _compute_metrics(ref: np.ndarray, test: np.ndarray) -> dict:
    diff = np.abs(ref - test)
    mae = float(diff.mean())
    mse = float(((ref - test) ** 2).mean())
    psnr = float(10.0 * math.log10(1.0 / mse)) if mse > 1e-12 else 99.9
    max_diff = float(diff.max())
    lum_ref = ref.mean(axis=2)
    mask_hi = lum_ref >= np.percentile(lum_ref, 98.0)
    hi_mae = float(diff[mask_hi].mean()) if mask_hi.any() else mae
    hi_ratio = float(test[mask_hi].mean() / max(ref[mask_hi].mean(), 1e-6)) if mask_hi.any() else 1.0
    return {
        "mae": round(mae, 5),
        "psnr_db": round(psnr, 2),
        "max_diff": round(max_diff, 4),
        "bright_top2pct_mae": round(hi_mae, 5),
        "bright_top2pct_energy_ratio": round(hi_ratio, 4),
    }


def _save_sheet(out_path: Path, imgs: list[Path], ref_path: Path) -> None:
    """2x3 grid: top = [ORIG | HYBRID | JPEG_ONLY], bottom = [ORIG_DIFFx0(=HYBRID) | |ORIG-HYB|x5 | |ORIG-JPG|x5]."""
    arrs = [np.clip(_read_img_float(p), 0.0, 1.0) for p in imgs]
    ref = np.clip(_read_img_float(ref_path), 0.0, 1.0)
    d1 = np.clip(np.abs(ref - arrs[1]) * 5.0, 0.0, 1.0)
    d2 = np.clip(np.abs(ref - arrs[2]) * 5.0, 0.0, 1.0)
    top = np.concatenate([arrs[0], arrs[1], arrs[2]], axis=1)
    bot = np.concatenate([arrs[1], d1, d2], axis=1)
    sheet = np.concatenate([top, bot], axis=0)
    u8 = np.clip(np.round(sheet * 255.0), 0, 255).astype(np.uint8)
    h, w, _ = ref.shape
    spec = oiio.ImageSpec(w * 3, h * 2, 3, oiio.UINT8)
    out = oiio.ImageOutput.create(str(out_path))
    out.open(str(out_path), spec)
    out.write_image(u8)
    out.close()


def _enable_lens_sim(scene: bpy.types.Scene, cam_obj: bpy.types.Object) -> bool:
    import addon_utils
    addon_utils.enable("bl_ext.user_default.lens_sim", default_set=False, persistent=False)
    bpy.context.view_layer.objects.active = cam_obj
    cam_obj.select_set(True)
    bpy.ops.object.convert_camera_from_list()
    cnt = cam_obj.data.node_tree
    if cnt is None:
        return False
    found = []
    for node in cnt.nodes:
        for inp in node.inputs:
            if inp.name == "bloom_amount":
                inp.default_value = 0.4
                found.append(inp.name)
            elif inp.name == "glare_amount":
                inp.default_value = 0.4
                found.append(inp.name)
            elif inp.name == "glare_size":
                inp.default_value = 0.5
            elif inp.name == "bloom_size":
                inp.default_value = 0.5
            elif inp.name == "glare_streaks":
                inp.default_value = 6
    _log(f"  [LENS SIM] enabled inputs={found}")
    return bool(found)


def main() -> None:
    u, v, sun_dir = _find_sun_direction_from_exr(LOWRES_EXR)
    _log(f"=== MODE={MODE} | sun u={u:.4f} v={v:.4f} dir={tuple(round(c,3) for c in sun_dir)} ===")

    if MODE == "FAST_SPLITS":
        scene, _ = _build_scene(sun_dir)
        dev = _setup_cycles(scene, samples=24, osl=False)
        _log(f"Device: {dev}")
        stats = {}
        for var in ("HYBRID", "HYBRID_REFL", "JPEG_ONLY", "EXR_ONLY"):
            stats[var] = _render_raw_exr(scene, OUT_DIR / f"RAW_{var}.exr", var)
        (OUT_DIR / "stats_splits.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    elif MODE == "ORIG_ONLY":
        scene, _ = _build_scene(sun_dir)
        dev = _setup_cycles(scene, samples=24, osl=False)
        _log(f"Device: {dev} | Rendering original 16K EXR...")
        info = _render_raw_exr(scene, OUT_DIR / "RAW_ORIG.exr", "ORIG")
        (OUT_DIR / "stats_orig.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    elif MODE == "POST":
        report = {}
        for suite, comp, vt in [
            ("01_base_agx", "NONE", "AgX"),
            ("02_glare_agx", "GLARE", "AgX"),
            ("04_saffron_raw", "SAFFRON", "Raw"),
            ("06_standard", "NONE", "Standard"),
        ]:
            _log(f"\n--- POST SUITE: {suite} ({comp}, {vt}) ---")
            p_orig = OUT_DIR / f"{suite}_ORIG.png"
            p_hyb = OUT_DIR / f"{suite}_HYBRID.png"
            p_jpg = OUT_DIR / f"{suite}_JPEG_ONLY.png"
            _apply_comp_to_exr(OUT_DIR / "RAW_ORIG.exr", p_orig, comp, vt)
            _apply_comp_to_exr(OUT_DIR / "RAW_HYBRID.exr", p_hyb, comp, vt)
            _apply_comp_to_exr(OUT_DIR / "RAW_JPEG_ONLY.exr", p_jpg, comp, vt)

            ref = _read_img_float(p_orig)
            m_hyb = _compute_metrics(ref, _read_img_float(p_hyb))
            m_jpg = _compute_metrics(ref, _read_img_float(p_jpg))
            _log(f"  HYBRID   vs ORIG: {m_hyb}")
            _log(f"  JPEGONLY vs ORIG: {m_jpg}")
            _save_sheet(OUT_DIR / f"SHEET_{suite}.png", [p_orig, p_hyb, p_jpg], p_orig)
            report[suite] = {"HYBRID": m_hyb, "JPEG_ONLY": m_jpg}

        # Also compare Sharp Reflections toggle vs standard Hybrid vs Orig (AgX)
        p_o = OUT_DIR / "01_base_agx_ORIG.png"
        p_hr = OUT_DIR / "07_sharp_refl_HYBRID_REFL.png"
        _apply_comp_to_exr(OUT_DIR / "RAW_HYBRID_REFL.exr", p_hr, "NONE", "AgX")
        ref = _read_img_float(p_o)
        m_hr = _compute_metrics(ref, _read_img_float(p_hr))
        _log(f"\n--- 07_sharp_refl_agx ---")
        _log(f"  HYBRID_REFL vs ORIG: {m_hr}")
        _save_sheet(OUT_DIR / "SHEET_07_sharp_refl.png", [p_o, OUT_DIR / "01_base_agx_HYBRID.png", p_hr], p_o)
        report["07_sharp_refl_agx"] = {"HYBRID_REFL": m_hr}

        (OUT_DIR / "report_post.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    elif MODE == "FLIM":
        _log("\n--- POST SUITE: 05_flim_ocio (flim (default)) ---")
        p_orig = OUT_DIR / "05_flim_ORIG.png"
        p_hyb = OUT_DIR / "05_flim_HYBRID.png"
        p_jpg = OUT_DIR / "05_flim_JPEG_ONLY.png"
        _apply_comp_to_exr(OUT_DIR / "RAW_ORIG.exr", p_orig, "NONE", "flim (default)")
        _apply_comp_to_exr(OUT_DIR / "RAW_HYBRID.exr", p_hyb, "NONE", "flim (default)")
        _apply_comp_to_exr(OUT_DIR / "RAW_JPEG_ONLY.exr", p_jpg, "NONE", "flim (default)")
        ref = _read_img_float(p_orig)
        m_hyb = _compute_metrics(ref, _read_img_float(p_hyb))
        m_jpg = _compute_metrics(ref, _read_img_float(p_jpg))
        _log(f"  HYBRID   vs ORIG: {m_hyb}")
        _log(f"  JPEGONLY vs ORIG: {m_jpg}")
        _save_sheet(OUT_DIR / "SHEET_05_flim.png", [p_orig, p_hyb, p_jpg], p_orig)
        (OUT_DIR / "report_flim.json").write_text(json.dumps({"HYBRID": m_hyb, "JPEG_ONLY": m_jpg}, indent=2), encoding="utf-8")

    elif MODE == "LENS_SIM":
        scene, cam_obj = _build_scene(sun_dir)
        dev = _setup_cycles(scene, samples=16, osl=True)
        _log(f"Device: {dev} | OSL=True (Lens Sim)")
        if not _enable_lens_sim(scene, cam_obj):
            raise RuntimeError("Failed to enable Lens Sim on camera")
        stats = {}
        # Use 4K downscaled ref for Lens Sim ONLY if RAW_ORIG 16K isn't wanted, or try 16K directly?
        # Let's render HYBRID & JPEG_ONLY first, then ORIG (if fast)!
        exr_ref = OUT_DIR / "kloofendal_4k_ref.exr"
        if not exr_ref.exists():
            # Keep a tiny note: we use REAL 16K ORIG via EXR_ONLY=16K in separate check if needed.
            pass
        for var in ("HYBRID", "JPEG_ONLY", "ORIG"):
            out_exr = OUT_DIR / f"LS_{var}.exr"
            stats[var] = _render_raw_exr(scene, out_exr, var)
            # Save AgX PNG preview immediately.
            p_png = OUT_DIR / f"03_lens_sim_{var}.png"
            _apply_comp_to_exr(out_exr, p_png, "NONE", "AgX")
            # Rebuild scene for next variant (since _apply_comp_to_exr resets factory settings).
            if var != "ORIG":
                scene, cam_obj = _build_scene(sun_dir)
                _setup_cycles(scene, samples=16, osl=True)
                _enable_lens_sim(scene, cam_obj)

        ref = _read_img_float(OUT_DIR / "03_lens_sim_ORIG.png")
        m_hyb = _compute_metrics(ref, _read_img_float(OUT_DIR / "03_lens_sim_HYBRID.png"))
        m_jpg = _compute_metrics(ref, _read_img_float(OUT_DIR / "03_lens_sim_JPEG_ONLY.png"))
        _log(f"  LENS_SIM HYBRID   vs ORIG: {m_hyb}")
        _log(f"  LENS_SIM JPEGONLY vs ORIG: {m_jpg}")
        _save_sheet(OUT_DIR / "SHEET_03_lens_sim.png", [OUT_DIR / "03_lens_sim_ORIG.png", OUT_DIR / "03_lens_sim_HYBRID.png", OUT_DIR / "03_lens_sim_JPEG_ONLY.png"], OUT_DIR / "03_lens_sim_ORIG.png")
        (OUT_DIR / "report_lens_sim.json").write_text(json.dumps({"stats": stats, "HYBRID": m_hyb, "JPEG_ONLY": m_jpg}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
