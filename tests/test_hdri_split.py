from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np
import OpenImageIO as oiio

# Ensure the project root is importable so we test the source package directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import hdri_split
from hdri_split import core, nodes


def _write_synthetic_hdr(path: Path, width: int = 2048, height: int = 1024) -> None:
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    img = np.zeros((height, width, 3), dtype=np.float32)
    # Smooth sky gradient in [0.05, 0.8]
    img[..., 0] = 0.05 + 0.55 * y
    img[..., 1] = 0.15 + 0.45 * y
    img[..., 2] = 0.80 - 0.50 * y
    # Bright HDR sun disc at (0.5, 0.25) with value 250.0
    dist2 = (x - 0.5) ** 2 + (y - 0.25) ** 2
    sun = dist2 < (0.015 ** 2)
    img[sun] = np.array([250.0, 220.0, 180.0], dtype=np.float32)
    if path.suffix.lower() == ".exr":
        # Inject NaN, Inf, and negative pixel to verify sanitization.
        img[0, 0] = np.array([np.nan, np.inf, -5.0], dtype=np.float32)

    spec = oiio.ImageSpec(width, height, 3, oiio.FLOAT)
    out = oiio.ImageOutput.create(str(path))
    assert out is not None and out.open(str(path), spec)
    assert out.write_image(img)
    out.close()


def _srgb_to_linear(s: np.ndarray) -> np.ndarray:
    return np.where(s <= 0.04045, s / 12.92, np.power((s + 0.055) / 1.055, 2.4))


def test_exr_split_and_detection(tmp: Path) -> None:
    src = tmp / "world1.exr"
    _write_synthetic_hdr(src, width=2048, height=1024)

    info_before = core.inspect_hdri_path(src)
    assert info_before.status == "UNPROCESSED", info_before

    res = core.split_hdri(src, lowres_width=1024, jpeg_max_width=None, jpeg_quality=95, delete_original=False)
    assert res.lowres_exr_path == tmp / "world1" / "world1_1024px.exr", res.lowres_exr_path
    assert res.jpeg_path == tmp / "world1" / "world1.jpeg", res.jpeg_path
    assert res.lowres_size == (1024, 512), res.lowres_size
    assert res.jpeg_size == (2048, 1024), res.jpeg_size
    assert src.exists(), "Original should remain when delete_original=False"

    # Verify EXR properties: HALF, finite, non-negative, preserves HDR sun > 10.
    exr_buf = oiio.ImageBuf(str(res.lowres_exr_path))
    assert exr_buf.read(force=True, convert=oiio.FLOAT)
    exr_spec = exr_buf.spec()
    assert exr_spec.width == 1024 and exr_spec.height == 512 and exr_spec.nchannels == 3
    exr_px = np.asarray(exr_buf.get_pixels(oiio.FLOAT), dtype=np.float32)
    assert np.all(np.isfinite(exr_px)), "EXR contains NaN/Inf!"
    assert exr_px.min() >= 0.0, f"EXR contains negative value: {exr_px.min()}"
    assert exr_px.max() > 100.0, f"EXR lost HDR sun peak: {exr_px.max()}"

    # Verify JPEG decodes back to accurate un-tonemapped linear sky & clamped sun.
    jpg_buf = oiio.ImageBuf(str(res.jpeg_path))
    assert jpg_buf.read(force=True, convert=oiio.UINT8)
    jpg_px = np.asarray(jpg_buf.get_pixels(oiio.UINT8), dtype=np.float32) / 255.0
    jpg_lin = _srgb_to_linear(jpg_px)
    # Check a mid-sky pixel at y=0.5, x=0.2 (expected linear RGB ~ [0.325, 0.375, 0.55])
    sample = jpg_lin[512, 400]
    expected = np.array([0.325, 0.375, 0.55], dtype=np.float32)
    assert np.allclose(sample, expected, atol=0.02), f"JPEG linear mismatch: {sample} vs {expected}"
    # Check sun center is clamped near 1.0
    assert np.all(jpg_px[256, 1024] >= 0.98), jpg_px[256, 1024]

    # Detection when original is present.
    info_after = core.inspect_hdri_path(src)
    assert info_after.status == "SPLIT_READY", info_after
    assert info_after.original_path == src
    assert info_after.lowres_exr_path == res.lowres_exr_path
    assert info_after.jpeg_path == res.jpeg_path

    # Verify smart settings-match check (hides Re-Split when settings match existing split).
    assert core.split_matches_settings(info_after, 1024, None, target_jpeg_quality=95, delete_original=False) is True
    assert core.split_matches_settings(info_after, 1024, 2048, target_jpeg_quality=95, delete_original=False) is True
    assert core.split_matches_settings(info_after, 1024, None, target_jpeg_quality=91, delete_original=False) is False
    assert core.split_matches_settings(info_after, 512, None, target_jpeg_quality=95, delete_original=False) is False
    assert core.split_matches_settings(info_after, 1024, 1024, target_jpeg_quality=95, delete_original=False) is False
    assert core.split_matches_settings(info_after, 1024, None, target_jpeg_quality=95, delete_original=True) is False

    # Re-run with custom 512px width and delete_original=True -> still SPLIT_READY after deletion.
    res_512 = core.split_hdri(src, lowres_width=512, jpeg_max_width=1024, jpeg_quality=92, delete_original=True)
    assert res_512.lowres_exr_path.name == "world1_512px.exr"
    assert res_512.jpeg_size == (1024, 512)
    assert res_512.deleted_original is True
    assert not src.exists(), "Original should have been deleted"

    info_deleted = core.inspect_hdri_path(res_512.lowres_exr_path)
    assert info_deleted.status == "SPLIT_READY"
    assert info_deleted.original_path is None
    assert info_deleted.jpeg_path == res_512.jpeg_path
    print("[PASS] test_exr_split_and_detection")


def test_blenderkit_copy_and_protected_pack(tmp: Path) -> None:
    bk_root = tmp / "blenderkit_data"
    bk_hdr = bk_root / "hdrs" / "test-sky_1234-5678" / "test_sky_2K.exr"
    bk_hdr.parent.mkdir(parents=True)
    _write_synthetic_hdr(bk_hdr, width=1024, height=512)

    asset_lib = tmp / "AssetLibrary" / "00_HDRIs"
    res = core.split_hdri(
        bk_hdr,
        lowres_width=512,
        asset_library_dir=str(asset_lib),
        blenderkit_dir=str(bk_root),
        preserve_bk_subfolder=True,
        delete_original=False,
    )
    assert res.copied_from_blenderkit is True
    assert res.original_path == asset_lib / "test_sky_2K.exr"
    assert res.original_path.exists()
    assert res.lowres_exr_path == asset_lib / "test_sky_2K" / "test_sky_2K_512px.exr"
    assert res.jpeg_path == asset_lib / "test_sky_2K" / "test_sky_2K.jpeg"

    mq_path = tmp / "AssetLibrary" / "02_Materials" / "Materialiq" / "hdrs" / "mq_test.hdr"
    assert core.is_protected_addon_pack(mq_path) is True
    assert core.is_protected_addon_pack(asset_lib / "x.exr") is False
    print("[PASS] test_blenderkit_copy_and_protected_pack")


def test_world_nodes_and_caustics(tmp: Path) -> None:
    src = tmp / "studio.exr"
    _write_synthetic_hdr(src, width=1024, height=512)
    res = core.split_hdri(src, lowres_width=512, delete_original=False)

    world = bpy.data.worlds.new("TestSplitWorld")
    bpy.context.scene.world = world
    nt = nodes.ensure_world_nodes(world)
    nt.nodes.clear()

    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Rotation"].default_value = (0.0, 0.0, 1.25)
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(str(src))
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 2.75
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
    nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    # Active detection before splitting.
    act = nodes.get_active_world_hdri(world)
    assert act is not None and not act.is_managed
    assert abs(act.strength - 2.75) < 1e-4
    assert abs(act.rotation[2] - 1.25) < 1e-4

    # Build split node group.
    gn = nodes.build_or_update_split_world(
        world,
        lowres_exr_path=res.lowres_exr_path,
        jpeg_path=res.jpeg_path,
        original_path=res.original_path,
        mode="HYBRID",
        sharp_reflections=True,
    )
    assert gn.node_tree.get(nodes.MANAGED_FLAG) is True
    assert abs(gn.inputs["Strength"].default_value - 2.75) < 1e-4
    assert abs(gn.inputs["Rotation Z"].default_value - 1.25) < 1e-4

    # Verify Mix nodes are unclamped and colorspaces are right.
    ng = gn.node_tree
    assert ng.nodes[nodes.NODE_NAME_CAM_IS_JPEG].clamp_result is False
    assert ng.nodes[nodes.NODE_NAME_CAM_IS_EXR].clamp_result is False
    assert ng.nodes[nodes.NODE_NAME_JPEG].image.colorspace_settings.name == "sRGB"
    assert ng.nodes[nodes.NODE_NAME_EXR].image.colorspace_settings.name in ("Linear Rec.709", "Linear", "Non-Color")
    assert ng.nodes[nodes.NODE_NAME_RAY_MIX].inputs[0].default_value == 1.0

    # Verify mode switch.
    nodes.apply_mode_to_group(gn, "JPEG_ONLY")
    assert ng.nodes[nodes.NODE_NAME_CAM_IS_JPEG].inputs[0].default_value == 1.0
    assert ng.nodes[nodes.NODE_NAME_CAM_IS_EXR].inputs[0].default_value == 0.0
    nodes.apply_mode_to_group(gn, "EXR_ONLY")
    assert ng.nodes[nodes.NODE_NAME_CAM_IS_EXR].inputs[0].default_value == 1.0
    nodes.apply_mode_to_group(gn, "HYBRID")
    assert ng.nodes[nodes.NODE_NAME_CAM_IS_JPEG].inputs[0].default_value == 0.0
    assert ng.nodes[nodes.NODE_NAME_CAM_IS_EXR].inputs[0].default_value == 0.0

    # Verify Shadow Caustics native property toggle.
    world.cycles.is_caustics_light = True
    assert world.cycles.is_caustics_light is True

    # Verify restore original preserves strength and rotation.
    restored_env = nodes.restore_original_world(world, src)
    assert restored_env.type == "TEX_ENVIRONMENT"
    act_after = nodes.get_active_world_hdri(world)
    assert act_after is not None and not act_after.is_managed
    assert abs(act_after.strength - 2.75) < 1e-4
    assert abs(act_after.rotation[2] - 1.25) < 1e-4
    # Verify progress callback fires monotonically and select_hdri does NOT auto-split.
    plain_hdr = tmp / "plain_only.exr"
    _write_synthetic_hdr(plain_hdr, width=512, height=256)
    seen_progress: list[tuple[float, str]] = []
    res_cb = core.split_hdri(
        plain_hdr,
        lowres_width=256,
        progress_cb=lambda f, m: seen_progress.append((f, m)),
    )
    assert len(seen_progress) >= 4, seen_progress
    assert seen_progress[-1][0] == 1.0, seen_progress
    assert all(seen_progress[i][0] <= seen_progress[i + 1][0] for i in range(len(seen_progress) - 1)), seen_progress
    assert res_cb.lowres_exr_path.exists()

    # select_hdri should ONLY load the HDRI (zero split created).
    unsplit = tmp / "just_load_me.exr"
    _write_synthetic_hdr(unsplit, width=512, height=256)
    res_op = bpy.ops.hdri_split.select_hdri(filepath=str(unsplit))
    assert res_op == {"FINISHED"}
    assert not (tmp / "just_load_me").exists(), "select_hdri must NOT auto-split!"
    act_loaded = nodes.get_active_world_hdri(world)
    assert act_loaded is not None and not act_loaded.is_managed
    assert Path(act_loaded.filepath) == unsplit

    # Headless split_active must run synchronously and produce wired split files before returning.
    bpy.context.scene.hdri_split.lowres_res = "CUSTOM"
    bpy.context.scene.hdri_split.lowres_custom = 256
    bpy.context.scene.hdri_split.jpeg_res = "ORIGINAL"
    bpy.context.scene.hdri_split.jpeg_quality = 93
    res_split = bpy.ops.hdri_split.split_active()
    assert res_split == {"FINISHED"}
    expected_exr = tmp / "just_load_me" / "just_load_me_256px.exr"
    expected_jpg = tmp / "just_load_me" / "just_load_me.jpeg"
    assert expected_exr.is_file(), f"Missing {expected_exr} after sync headless split_active!"
    assert expected_jpg.is_file(), f"Missing {expected_jpg} after sync headless split_active!"
    act_split = nodes.get_active_world_hdri(world)
    assert act_split is not None and act_split.is_managed
    print("[PASS] test_world_nodes_and_caustics")


def test_real_materialiq_hdr_copy(tmp: Path) -> None:
    real_hdr = Path.home() / "Documents" / "Blender" / "AssetLibrary" / "02_Materials" / "Materialiq" / "hdrs" / "mq_0000_Moonlit.hdr"
    if not real_hdr.is_file():
        print("[SKIP] test_real_materialiq_hdr_copy (sample file missing)")
        return
    copy_hdr = tmp / real_hdr.name
    shutil.copy2(real_hdr, copy_hdr)
    res = core.split_hdri(copy_hdr, lowres_width=1024, jpeg_max_width=None, jpeg_quality=95)
    assert res.lowres_exr_path.name == "mq_0000_Moonlit_1024px.exr"
    assert res.jpeg_path.name == "mq_0000_Moonlit.jpeg"
    assert res.lowres_exr_path.stat().st_size > 1000
    assert res.jpeg_path.stat().st_size > 1000
    print(
        f"[PASS] test_real_materialiq_hdr_copy "
        f"(exr={res.lowres_exr_path.stat().st_size // 1024}KB, "
        f"jpeg={res.jpeg_path.stat().st_size // 1024}KB, "
        f"src={copy_hdr.stat().st_size // 1024}KB)"
    )


def main() -> None:
    # Verify clean register / unregister / register cycle.
    hdri_split.register()
    assert hasattr(bpy.types.Scene, "hdri_split")
    hdri_split.unregister()
    assert not hasattr(bpy.types.Scene, "hdri_split")
    hdri_split.register()

    with tempfile.TemporaryDirectory(prefix="hdri_split_test_") as td:
        tmp = Path(td)
        test_exr_split_and_detection(tmp)
        test_blenderkit_copy_and_protected_pack(tmp)
        test_world_nodes_and_caustics(tmp)
        test_real_materialiq_hdr_copy(tmp)

    print("ALL HDRI SPLIT TESTS PASSED")


if __name__ == "__main__":
    main()
