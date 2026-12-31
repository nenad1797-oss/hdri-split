from __future__ import annotations

import bpy

from . import operators, prefs, ui


def _sync_defaults_from_prefs(scene: bpy.types.Scene | None) -> None:
    if scene is None or not hasattr(scene, "hdri_split"):
        return
    addon_prefs = prefs.get_addon_prefs()
    if addon_prefs is None:
        return
    s = scene.hdri_split
    s.lowres_res = addon_prefs.default_lowres_res
    s.lowres_custom = addon_prefs.default_lowres_custom
    s.jpeg_res = addon_prefs.default_jpeg_res
    s.jpeg_custom = addon_prefs.default_jpeg_custom
    s.jpeg_quality = addon_prefs.default_jpeg_quality


def register() -> None:
    prefs.register()
    operators.register()
    ui.register()
    try:
        if bpy.context and bpy.context.scene:
            _sync_defaults_from_prefs(bpy.context.scene)
    except Exception:
        pass


def unregister() -> None:
    ui.unregister()
    operators.unregister()
    prefs.unregister()
