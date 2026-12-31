from __future__ import annotations

import os
from pathlib import Path

import bpy
from bpy.props import BoolProperty, EnumProperty, IntProperty, StringProperty


def _default_asset_library_dir() -> str:
    candidate = Path.home() / "Documents" / "Blender" / "AssetLibrary" / "00_HDRIs"
    return str(candidate) if candidate.exists() else ""


def _default_blenderkit_dir() -> str:
    candidate = Path.home() / "blenderkit_data"
    return str(candidate) if candidate.exists() else ""


def get_addon_prefs(context: bpy.types.Context | None = None) -> "HDRISplitPreferences | None":
    if context is None:
        context = bpy.context
    addon = context.preferences.addons.get(__package__)
    if addon is not None:
        return addon.preferences
    return None


LOWRES_ITEMS = [
    ("512", "512px", "Smallest VRAM; soft shadows and sun core"),
    ("1024", "1024px (1K)", "Recommended sweet spot for GI and lighting"),
    ("2048", "2048px (2K)", "Sharper reflections and tighter sun core for glare"),
    ("4096", "4096px (4K)", "High detail lighting and reflections"),
    ("CUSTOM", "Custom", "Set a custom low-res EXR width in pixels"),
]

JPEG_RES_ITEMS = [
    ("ORIGINAL", "Original", "Keep the original HDRI width for the JPEG"),
    ("16384", "16K (16384px)", "Cap JPEG width at 16384px (no upscaling)"),
    ("8192", "8K (8192px)", "Cap JPEG width at 8192px (no upscaling)"),
    ("4096", "4K (4096px)", "Cap JPEG width at 4096px (no upscaling)"),
    ("2048", "2K (2048px)", "Cap JPEG width at 2048px (no upscaling)"),
    ("CUSTOM", "Custom", "Set a custom maximum JPEG width in pixels"),
]


class HDRISplitPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    asset_library_dir: StringProperty(
        name="Asset Library HDRIs Folder",
        description="Destination folder where BlenderKit HDRIs (original + splits) are saved permanently",
        subtype="DIR_PATH",
        default=_default_asset_library_dir(),
    )
    blenderkit_dir: StringProperty(
        name="BlenderKit Data Folder",
        description="Detected BlenderKit cache folder. HDRIs loaded from inside this folder are copied to your Asset Library",
        subtype="DIR_PATH",
        default=_default_blenderkit_dir(),
    )
    preserve_blenderkit_subfolder: BoolProperty(
        name="Put Splits in <name>/ Subfolder",
        description="Store the generated low-res EXR and JPEG inside a subfolder named after the HDRI while keeping the original flat in the folder",
        default=True,
    )
    default_lowres_res: EnumProperty(
        name="Default Low-Res EXR",
        items=LOWRES_ITEMS,
        default="1024",
    )
    default_lowres_custom: IntProperty(
        name="Custom Low-Res Width",
        default=1024,
        min=128,
        max=16384,
        subtype="PIXEL",
    )
    default_jpeg_res: EnumProperty(
        name="Default JPEG Width",
        items=JPEG_RES_ITEMS,
        default="ORIGINAL",
    )
    default_jpeg_custom: IntProperty(
        name="Custom JPEG Width",
        default=8192,
        min=256,
        max=32768,
        subtype="PIXEL",
    )
    default_jpeg_quality: IntProperty(
        name="Default JPEG Quality",
        default=95,
        min=50,
        max=100,
        subtype="PERCENTAGE",
    )

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        box = layout.box()
        box.label(text="Paths", icon="FILE_FOLDER")
        box.prop(self, "asset_library_dir")
        box.prop(self, "blenderkit_dir")
        box.prop(self, "preserve_blenderkit_subfolder")

        if self.asset_library_dir and not os.path.isdir(bpy.path.abspath(self.asset_library_dir)):
            box.label(text="Warning: Asset Library folder does not exist yet.", icon="ERROR")

        box2 = layout.box()
        box2.label(text="Defaults", icon="PREFERENCES")
        box2.prop(self, "default_lowres_res")
        if self.default_lowres_res == "CUSTOM":
            box2.prop(self, "default_lowres_custom")
        box2.prop(self, "default_jpeg_res")
        if self.default_jpeg_res == "CUSTOM":
            box2.prop(self, "default_jpeg_custom")
        box2.prop(self, "default_jpeg_quality")


CLASSES = (HDRISplitPreferences,)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
