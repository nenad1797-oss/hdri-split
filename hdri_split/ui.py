from __future__ import annotations

import os
from pathlib import Path

import bpy

from . import core, nodes, prefs


def _draw_hdri_split_panel(layout: bpy.types.UILayout, context: bpy.types.Context) -> None:
    scene = context.scene
    world = scene.world
    settings = scene.hdri_split
    addon_prefs = prefs.get_addon_prefs(context)
    bk_dir = addon_prefs.blenderkit_dir if addon_prefs else ""
    asset_lib = addon_prefs.asset_library_dir if addon_prefs else ""

    if world is None:
        layout.label(text="No active World.", icon="ERROR")
        return

    active = nodes.get_active_world_hdri(world)
    target_low_w = int(settings.lowres_res) if settings.lowres_res != "CUSTOM" else int(settings.lowres_custom)
    target_jpg_w = (
        None
        if settings.jpeg_res == "ORIGINAL"
        else (int(settings.jpeg_custom) if settings.jpeg_res == "CUSTOM" else int(settings.jpeg_res))
    )

    info = None
    if active and active.filepath and not active.is_packed:
        info = core.inspect_hdri_path(
            active.filepath,
            blenderkit_dir=bk_dir,
            preferred_lowres_width=target_low_w,
        )

    matches_existing = (
        core.split_matches_settings(
            info,
            target_lowres_width=target_low_w,
            target_jpeg_max_width=target_jpg_w,
            target_jpeg_quality=int(settings.jpeg_quality),
            delete_original=bool(settings.delete_original),
        )
        if info is not None
        else False
    )

    # --- Compact Active HDRI Header (2 rows) ---
    box = layout.box()
    col_top = box.column(align=True)
    row_hdr = col_top.row(align=True)
    if active and active.is_packed:
        row_hdr.label(text="Packed HDRI (unpack first)", icon="PACKAGE")
    elif info is not None:
        if info.status == "SPLIT_READY":
            badge = f"{info.lowres_width}px"
            row_hdr.label(text=info.stem, icon="CHECKMARK")
            sub_b = row_hdr.row(align=True)
            sub_b.alignment = "RIGHT"
            sub_b.label(text=badge)
        elif info.status == "PARTIAL":
            row_hdr.label(text=info.stem, icon="ERROR")
        else:
            row_hdr.label(text=info.stem, icon="IMAGE_DATA")
    else:
        row_hdr.label(text="No World HDRI", icon="INFO")

    # Compact inline warning only when relevant.
    if info is not None:
        if info.is_blenderkit:
            msg = "BlenderKit → Asset Library" if asset_lib else "Set Asset Library in Prefs!"
            col_top.label(text=msg, icon="IMPORT" if asset_lib else "ERROR")
        elif info.is_protected_pack and settings.delete_original:
            col_top.label(text="Pack file: deleting may break add-on", icon="LOCKED")

    row_pick = col_top.row(align=True)
    row_pick.operator("hdri_split.select_hdri", icon="FILEBROWSER", text="Select...")
    row_pick.operator("hdri_split.batch_split", icon="DOCUMENTS", text="Batch...")

    # Live background progress bar (no UI freeze, no black 0.00 cursor).
    if settings.is_processing:
        pbox = layout.box()
        pbox.progress(
            factor=settings.progress,
            type="BAR",
            text=settings.progress_text or "Processing...",
        )

    # --- Compact Split Settings Box ---
    sbox = layout.box()
    col_s = sbox.column(align=True)

    row_exr = col_s.row(align=True)
    split = row_exr.split(factor=0.30, align=True)
    split.label(text="EXR")
    split.prop(settings, "lowres_res", text="")
    if settings.lowres_res == "CUSTOM":
        col_s.prop(settings, "lowres_custom", text="EXR Width")

    row_jpg = col_s.row(align=True)
    split = row_jpg.split(factor=0.30, align=True)
    split.label(text="JPG")
    split.prop(settings, "jpeg_res", text="")
    if settings.jpeg_res == "CUSTOM":
        col_s.prop(settings, "jpeg_custom", text="JPG Width")

    col_s.prop(settings, "jpeg_quality", text="Quality")

    row_del = col_s.row(align=True)
    row_del.prop(settings, "delete_original", text="Delete Original")

    # Single compact action row (left/right split when both actions apply).
    can_split = (
        not settings.is_processing
        and bool(active and active.filepath and not active.is_packed and (info is None or info.original_path is not None))
        and not matches_existing
    )
    can_wire = bool(info and info.has_split and not (active and active.is_managed))

    if can_split and can_wire:
        row_act = col_s.row(align=True)
        row_act.scale_y = 1.2
        row_act.operator("hdri_split.split_active", text="Re-Split", icon="PLAY")
        row_act.operator("hdri_split.wire_existing", text="Wire", icon="LINKED")
    elif can_split:
        row_act = col_s.row(align=True)
        row_act.scale_y = 1.2
        label = "Re-Split & Wire" if (info and info.status == "SPLIT_READY") else "Split & Wire"
        row_act.operator("hdri_split.split_active", text=label, icon="PLAY")
    elif can_wire:
        row_act = col_s.row(align=True)
        row_act.scale_y = 1.2
        row_act.operator("hdri_split.wire_existing", text="Wire Existing Split", icon="LINKED")
    elif info and info.has_split and active and active.is_managed:
        if not matches_existing:
            pass
        else:
            row_ok = col_s.row(align=True)
            row_ok.label(text="Split matches current settings", icon="CHECKMARK")

    # --- Active Node Group Controls ---
    if active and active.is_managed and active.group_node is not None:
        gbox = layout.box()
        col_g = gbox.column(align=True)
        split = col_g.split(factor=0.32, align=True)
        split.label(text="Mode")
        split.prop(settings, "camera_mode", text="")

        row_rs = col_g.row(align=True)
        if "Rotation Z" in active.group_node.inputs:
            row_rs.prop(active.group_node.inputs["Rotation Z"], "default_value", text="Rot Z")
        if "Strength" in active.group_node.inputs:
            row_rs.prop(active.group_node.inputs["Strength"], "default_value", text="Str")
        if "HDR Excess" in active.group_node.inputs and settings.camera_mode == "HYBRID":
            col_g.prop(active.group_node.inputs["HDR Excess"], "default_value", text="HDR Excess")
        col_g.prop(settings, "sharp_reflections", text="Sharp Reflections")

        row_utils = col_g.row(align=True)
        row_utils.operator("hdri_split.reveal_files", text="Reveal", icon="FOLDER_REDIRECT")
        row_restore = row_utils.row(align=True)
        row_restore.enabled = bool(info and info.original_path is not None)
        row_restore.operator("hdri_split.restore_original", text="Restore", icon="LOOP_BACK")
    elif info is not None and active and active.filepath and os.path.isdir(str(Path(active.filepath).parent)):
        layout.operator("hdri_split.reveal_files", text="Reveal Files", icon="FOLDER_REDIRECT")

    # --- World Shadow Caustics (single row) ---
    if hasattr(world, "cycles") and hasattr(world.cycles, "is_caustics_light"):
        cbox = layout.box()
        row_c = cbox.row(align=True)
        row_c.prop(world.cycles, "is_caustics_light", text="Cast Shadow Caustics")
        if scene.render.engine != "CYCLES":
            row_c.label(text="", icon="INFO")

    if settings.last_summary and not settings.is_processing:
        layout.label(text=settings.last_summary, icon="CHECKMARK")


class HDRISPLIT_PT_shader_panel(bpy.types.Panel):
    bl_idname = "HDRISPLIT_PT_shader_panel"
    bl_label = "HDRI Split"
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = "HDRI Split"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        space = context.space_data
        return (
            space is not None
            and space.type == "NODE_EDITOR"
            and space.tree_type == "ShaderNodeTree"
            and space.shader_type == "WORLD"
        )

    def draw(self, context: bpy.types.Context) -> None:
        _draw_hdri_split_panel(self.layout, context)


class HDRISPLIT_PT_world_panel(bpy.types.Panel):
    bl_idname = "HDRISPLIT_PT_world_panel"
    bl_label = "HDRI Split"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "world"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return context.scene is not None and context.scene.world is not None

    def draw(self, context: bpy.types.Context) -> None:
        _draw_hdri_split_panel(self.layout, context)


CLASSES = (
    HDRISPLIT_PT_shader_panel,
    HDRISPLIT_PT_world_panel,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
