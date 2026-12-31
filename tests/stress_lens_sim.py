from __future__ import annotations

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
ASSET_LIB = Path(os.environ.get("HDRI_ASSET_LIB", str(Path.home() / "Documents" / "Blender" / "AssetLibrary")))
HDRI_DIR = ASSET_LIB / "00_HDRIs"
ORIG_EXR = HDRI_DIR / "kloofendal_48d_partly_cloudy_puresky_16k.exr"
SPLIT_DIR = HDRI_DIR / "kloofendal_48d_partly_cloudy_puresky_16k"
LOWRES_EXR = SPLIT_DIR / "kloofendal_48d_partly_cloudy_puresky_16k_1024px.exr"
SPLIT_JPG = SPLIT_DIR / "kloofendal_48d_partly_cloudy_puresky_16k.jpeg"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hdri_split import nodes as hs_nodes


def _read_img_float(path: Path) -> np.ndarray:
    buf = oiio.ImageBuf(str(path))
    buf.read(force=True, convert=oiio.FLOAT)
    return np.asarray(buf.get_pixels(oiio.FLOAT), dtype=np.float32)


def _compute_metrics(ref: np.ndarray, test: np.ndarray) -> dict:
    diff = np.abs(ref - test)
    mae = float(diff.mean())
    mse = float(((ref - test) ** 2).mean())
    psnr = float(10.0 * math.log10(1.0 / mse)) if mse > 1e-12 else 99.9
    lum_ref = ref.mean(axis=2)
    mask_hi = lum_ref >= np.percentile(lum_ref, 98.0)
    return {
        "mae": round(mae, 5),
        "psnr_db": round(psnr, 2),
        "max_diff": round(float(diff.max()), 4),
        "bright_top2pct_mae": round(float(diff[mask_hi].mean()), 5),
        "bright_top2pct_energy_ratio": round(float(test[mask_hi].mean() / max(ref[mask_hi].mean(), 1e-6)), 4),
    }


def _find_sun() -> Vector:
    px = _read_img_float(LOWRES_EXR)
    h, w, _ = px.shape
    iy, ix = np.unravel_index(np.argmax(px.mean(axis=2)), (h, w))
    u, v = (ix + 0.5) / w, (iy + 0.5) / h
    phi, theta = (0.5 - u) * 2.0 * math.pi, v * math.pi
    return Vector((math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), math.cos(theta))).normalized()


def _setup_scene_without_factory_reset(sun_dir: Vector):
    scene = bpy.context.scene
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

    scene.render.engine = "CYCLES"
    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.resolution_percentage = 50
    scene.render.image_settings.color_mode = "RGB"
    scene.cycles.samples = 16
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.seed = 42
    scene.cycles.shading_system = True
    scene.use_nodes = False
    scene.compositing_node_group = None
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0

    cp = bpy.context.preferences.addons["cycles"].preferences
    cp.get_devices()
    cp.compute_device_type = "OPTIX"
    one = False
    for d in cp.devices:
        if d.type == "OPTIX" and not one:
            d.use = True
            one = True
        else:
            d.use = False
    scene.cycles.device = "GPU"

    horiz = Vector((sun_dir.x, sun_dir.y, 0.0)).normalized()
    right = horiz.cross(Vector((0, 0, 1))).normalized()
    aim_dir = (sun_dir + Vector((0, 0, -0.32))).normalized()
    cam_up = right.cross(aim_dir).normalized()

    cam_data = bpy.data.cameras.new("LSCam")
    cam_data.lens = 20.0
    cam_obj = bpy.data.objects.new("LSCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    cam_obj.location = Vector((0, 0, 0))
    cam_obj.rotation_euler = aim_dir.to_track_quat("-Z", "Y").to_euler()

    center = aim_dir * 5.0 - cam_up * 1.15
    for name, offset, r, base, rough, metal, trans in [
        ("Chrome", -right * 1.55, 0.78, (0.96, 0.96, 0.98, 1.0), 0.015, 1.0, 0.0),
        ("Gold", Vector((0, 0, 0)), 0.68, (0.90, 0.74, 0.45, 1.0), 0.25, 1.0, 0.0),
        ("Glass", right * 1.55, 0.78, (1.0, 1.0, 1.0, 1.0), 0.01, 0.0, 1.0),
    ]:
        bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=r, location=center + offset)
        obj = bpy.context.active_object
        obj.name = name
        bpy.ops.object.shade_smooth()
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        b = mat.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = base
        b.inputs["Roughness"].default_value = rough
        b.inputs["Metallic"].default_value = metal
        b.inputs["Transmission Weight"].default_value = trans
        obj.data.materials.append(mat)

    # Convert active camera to real Lens Sim OSL camera!
    orig_loc = cam_obj.location.copy()
    orig_rot = cam_obj.rotation_euler.copy()
    bpy.context.view_layer.objects.active = cam_obj
    cam_obj.select_set(True)
    bpy.ops.object.convert_camera_from_list()

    ls_cam = bpy.data.objects.get("LensSim_Camera")
    if ls_cam is None:
        raise RuntimeError("LensSim_Camera was not created")
    ls_cam.location = orig_loc
    ls_cam.rotation_euler = orig_rot
    scene.camera = ls_cam

    ls_data = ls_cam.data
    ls_data["lens sim bloom amount"] = 0.45
    ls_data["lens sim bloom size"] = 0.55
    ls_data["lens sim glare amount"] = 0.55
    ls_data["lens sim glare size"] = 0.6
    ls_data["lens sim glare streaks"] = 6
    ls_data["lens sim halation amount"] = 0.35
    # Trigger depsgraph update so Lens Sim recompiles its OSL shader if needed.
    bpy.context.view_layer.update()
    print(f"[LENS SIM] active={scene.camera.name} type={ls_data.type} bloom={ls_data.get('lens sim bloom amount')} glare={ls_data.get('lens sim glare amount')}", flush=True)
    return scene, ls_cam


def main() -> None:
    sun_dir = _find_sun()
    scene, cam_obj = _setup_scene_without_factory_reset(sun_dir)
    world = scene.world

    # Inspect if Lens Sim stores settings on a PropertyGroup on cam_obj/cam_data
    for tgt in (cam_obj, cam_obj.data, scene):
        for attr in dir(tgt):
            if "lens_sim" in attr.lower() or "my_cam" in attr.lower() or "ls_" in attr.lower():
                val = getattr(tgt, attr, None)
                if hasattr(val, "bl_rna"):
                    ks = [k for k in val.bl_rna.properties.keys() if "bloom" in k.lower() or "glare" in k.lower()]
                    if ks:
                        print(f"[LENS SIM PG] {attr}: {ks}", flush=True)

    # Check Lens Sim OSL node group / camera shader text if present
    print(f"[LENS SIM] texts={[t.name for t in bpy.data.texts]}", flush=True)
    print(f"[LENS SIM] cam custom props={[k for k in cam_obj.data.keys() if 'bloom' in k.lower() or 'glare' in k.lower()]}", flush=True)
    # Also boost bloom/glare directly inside any Lens Sim camera shader property group if found
    cam_pg = getattr(cam_obj.data, "lens_sim_props", None) or getattr(cam_obj, "lens_sim_props", None)
    if cam_pg:
        print(f"[LENS SIM] cam_pg={cam_pg}", flush=True)

    # Use real Lens Sim render for ORIG, HYBRID, JPEG_ONLY!
    timings = {}
    png_paths = {}
    for var in ("ORIG", "HYBRID", "JPEG_ONLY"):
        if var == "ORIG":
            hs_nodes.restore_original_world(world, ORIG_EXR)
        elif var == "HYBRID":
            hs_nodes.build_or_update_split_world(world, LOWRES_EXR, SPLIT_JPG, ORIG_EXR, mode="HYBRID", sharp_reflections=False)
        else:
            hs_nodes.build_or_update_split_world(world, LOWRES_EXR, SPLIT_JPG, ORIG_EXR, mode="JPEG_ONLY", sharp_reflections=False)

        out_png = OUT_DIR / f"03_lens_sim_{var}.png"
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_depth = "8"
        scene.render.filepath = str(out_png)
        t0 = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        dt = time.perf_counter() - t0
        timings[var] = round(dt, 2)
        png_paths[var] = out_png
        print(f"  [LENS SIM {var}] {dt:.2f}s -> {out_png.name}", flush=True)

    ref = _read_img_float(png_paths["ORIG"])
    m_hyb = _compute_metrics(ref, _read_img_float(png_paths["HYBRID"]))
    m_jpg = _compute_metrics(ref, _read_img_float(png_paths["JPEG_ONLY"]))
    print(f"  LENS_SIM HYBRID   vs ORIG: {m_hyb}", flush=True)
    print(f"  LENS_SIM JPEGONLY vs ORIG: {m_jpg}", flush=True)

    # Save 2x3 comparison sheet
    a = np.clip(ref, 0.0, 1.0)
    b = np.clip(_read_img_float(png_paths["HYBRID"]), 0.0, 1.0)
    c = np.clip(_read_img_float(png_paths["JPEG_ONLY"]), 0.0, 1.0)
    d1 = np.clip(np.abs(a - b) * 5.0, 0.0, 1.0)
    d2 = np.clip(np.abs(a - c) * 5.0, 0.0, 1.0)
    sheet = np.concatenate([np.concatenate([a, b, c], axis=1), np.concatenate([b, d1, d2], axis=1)], axis=0)
    u8 = np.clip(np.round(sheet * 255.0), 0, 255).astype(np.uint8)
    h, w, _ = a.shape
    out = oiio.ImageOutput.create(str(OUT_DIR / "SHEET_03_lens_sim.png"))
    out.open(str(OUT_DIR / "SHEET_03_lens_sim.png"), oiio.ImageSpec(w * 3, h * 2, 3, oiio.UINT8))
    out.write_image(u8)
    out.close()

    (OUT_DIR / "report_lens_sim.json").write_text(json.dumps({"timings_s": timings, "HYBRID": m_hyb, "JPEG_ONLY": m_jpg}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
