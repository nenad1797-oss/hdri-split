from __future__ import annotations

import os
import subprocess
import sys
import threading
from pathlib import Path

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    StringProperty,
)
from bpy_extras.io_utils import ImportHelper

from . import core, nodes, prefs

# Shared thread-safe job state for the active background split (prevents overlapping jobs & UI freeze).
_JOB_LOCK = threading.Lock()
_JOB_STATE = {
    "running": False,
    "progress": 0.0,
    "message": "",
    "results": [],
    "errors": [],
    "skipped": 0,
    "total": 0,
    "wire_target_world": "",
    "wire_after": False,
}


def is_job_running() -> bool:
    with _JOB_LOCK:
        return bool(_JOB_STATE["running"])


def get_job_snapshot() -> tuple[bool, float, str]:
    with _JOB_LOCK:
        return bool(_JOB_STATE["running"]), float(_JOB_STATE["progress"]), str(_JOB_STATE["message"])


def _resolve_lowres_width(settings) -> int:
    if settings.lowres_res == "CUSTOM":
        return max(128, int(settings.lowres_custom))
    return int(settings.lowres_res)


def _resolve_jpeg_max_width(settings) -> int | None:
    if settings.jpeg_res == "ORIGINAL":
        return None
    if settings.jpeg_res == "CUSTOM":
        return max(256, int(settings.jpeg_custom))
    return int(settings.jpeg_res)


def _on_mode_update(self, context: bpy.types.Context) -> None:
    world = context.scene.world if context.scene else None
    active = nodes.get_active_world_hdri(world)
    if active and active.is_managed and active.group_node is not None:
        nodes.apply_mode_to_group(active.group_node, self.camera_mode)


def _on_sharp_refl_update(self, context: bpy.types.Context) -> None:
    world = context.scene.world if context.scene else None
    active = nodes.get_active_world_hdri(world)
    if active and active.is_managed and active.group_node is not None:
        nodes.apply_sharp_reflections_to_group(active.group_node, self.sharp_reflections)


class HDRISplitSettings(bpy.types.PropertyGroup):
    lowres_res: EnumProperty(
        name="Low-Res EXR",
        description="Target width for the linear 16-bit half-float EXR used for lighting and HDR excess",
        items=prefs.LOWRES_ITEMS,
        default="1024",
    )
    lowres_custom: IntProperty(
        name="Custom EXR Width",
        default=1024,
        min=128,
        max=16384,
        subtype="PIXEL",
    )
    jpeg_res: EnumProperty(
        name="JPEG Output",
        description="Maximum width for the un-tonemapped sRGB [0,1] JPEG (never upscales)",
        items=prefs.JPEG_RES_ITEMS,
        default="ORIGINAL",
    )
    jpeg_custom: IntProperty(
        name="Custom JPEG Width",
        default=8192,
        min=256,
        max=32768,
        subtype="PIXEL",
    )
    jpeg_quality: IntProperty(
        name="JPEG Quality",
        default=95,
        min=50,
        max=100,
        subtype="PERCENTAGE",
    )
    delete_original: BoolProperty(
        name="Delete Original",
        description="Delete the original HDRI after BOTH split files are verified on disk (default: No)",
        default=False,
    )
    camera_mode: EnumProperty(
        name="Mode",
        description="How the camera ray renders the split HDRI",
        items=[
            ("HYBRID", "Hybrid HDR", "Sharp JPEG + HDR excess from low-res EXR (keeps Glare, Lens Sim, Saffron & Flim)"),
            ("JPEG_ONLY", "JPEG Only", "Pure sRGB JPEG on camera ray (clamped to [0, 1])"),
            ("EXR_ONLY", "Low-Res EXR", "Use the low-res EXR for everything"),
        ],
        default="HYBRID",
        update=_on_mode_update,
    )
    sharp_reflections: BoolProperty(
        name="Sharp Glossy/Glass Reflections",
        description="Also use Hybrid JPEG + HDR excess for glossy and transmission rays (crisper chrome/car/glass)",
        default=False,
        update=_on_sharp_refl_update,
    )
    is_processing: BoolProperty(
        name="Is Processing",
        default=False,
        options={"SKIP_SAVE"},
    )
    progress: FloatProperty(
        name="Progress",
        default=0.0,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        options={"SKIP_SAVE"},
    )
    progress_text: StringProperty(
        name="Progress Status",
        default="",
        options={"SKIP_SAVE"},
    )
    last_summary: StringProperty(
        name="Last Status",
        default="",
    )


def _sync_settings_from_group(settings: HDRISplitSettings, group_node: bpy.types.Node) -> None:
    ng = group_node.node_tree
    if ng is None:
        return
    mode = ng.get(nodes.META_MODE, "HYBRID")
    sharp = bool(ng.get(nodes.META_SHARP_REFL, False))
    if settings.camera_mode != mode:
        settings.camera_mode = mode
    if settings.sharp_reflections != sharp:
        settings.sharp_reflections = sharp


def _redraw_all_ui(context: bpy.types.Context) -> None:
    wm = context.window_manager
    if wm is None:
        return
    for window in wm.windows:
        for area in window.screen.areas:
            if area.type in {"NODE_EDITOR", "PROPERTIES"}:
                area.tag_redraw()


def _worker_split_job(
    sources: list[Path],
    low_w: int,
    jpg_w: int | None,
    quality: int,
    delete_original: bool,
    asset_lib: str,
    bk_dir: str,
    preserve_bk: bool,
) -> None:
    total = len(sources)
    results: list[core.SplitResult] = []
    errors: list[str] = []
    skipped = 0

    for idx, src in enumerate(sources):
        prefix = f"[{idx + 1}/{total}] " if total > 1 else ""
        if core.LOWRES_SUFFIX_RE.match(src.stem) and src.suffix.lower() == ".exr":
            skipped += 1
            continue

        def _cb(frac: float, msg: str, _i=idx, _p=prefix) -> None:
            overall = (_i + frac) / max(1, total)
            with _JOB_LOCK:
                _JOB_STATE["progress"] = overall
                _JOB_STATE["message"] = f"{_p}{msg}"

        try:
            res = core.split_hdri(
                source_path=src,
                lowres_width=low_w,
                jpeg_max_width=jpg_w,
                jpeg_quality=quality,
                delete_original=delete_original,
                asset_library_dir=asset_lib,
                blenderkit_dir=bk_dir,
                preserve_bk_subfolder=preserve_bk,
                progress_cb=_cb,
            )
            results.append(res)
        except Exception as exc:
            errors.append(f"{src.name}: {exc}")

    with _JOB_LOCK:
        _JOB_STATE["results"] = results
        _JOB_STATE["errors"] = errors
        _JOB_STATE["skipped"] = skipped
        _JOB_STATE["progress"] = 1.0
        _JOB_STATE["running"] = False


def _finalize_split_results(
    operator: bpy.types.Operator,
    context: bpy.types.Context,
    settings: HDRISplitSettings,
    results: list[core.SplitResult],
    errors: list[str],
    skipped: int,
    total: int,
    wire_after: bool,
    world_name: str,
) -> bool:
    """Wire World nodes (if requested), update summary, and report. Returns True if no errors."""
    if wire_after and results:
        target_world = bpy.data.worlds.get(world_name) or context.scene.world
        if target_world is not None:
            res = results[-1]
            gn = nodes.build_or_update_split_world(
                world=target_world,
                lowres_exr_path=res.lowres_exr_path,
                jpeg_path=res.jpeg_path,
                original_path=res.original_path,
                mode=settings.camera_mode,
                sharp_reflections=settings.sharp_reflections,
            )
            _sync_settings_from_group(settings, gn)

    settings.is_processing = False
    settings.progress = 0.0
    settings.progress_text = ""

    if total == 1 and results and not errors:
        r = results[0]
        bk_note = " (copied from BlenderKit)" if r.copied_from_blenderkit else ""
        del_note = " (original deleted)" if r.deleted_original else ""
        summary = (
            f"Created {r.lowres_exr_path.name} ({r.lowres_size[0]}px) + "
            f"{r.jpeg_path.name} ({r.jpeg_size[0]}px){bk_note}{del_note}"
        )
        settings.last_summary = summary
        operator.report({"INFO"}, summary)
        return True

    summary = f"Processed {len(results)}/{total} HDRI(s)"
    if skipped:
        summary += f", skipped {skipped} low-res"
    if errors:
        summary += f", {len(errors)} failed"
        for err in errors[:3]:
            operator.report({"ERROR"}, err)
    settings.last_summary = summary
    operator.report({"INFO" if not errors else "WARNING"}, summary)
    return not errors


class HDRISPLIT_OT_run_background_job(bpy.types.Operator):
    """Internal modal timer operator that monitors the background split thread without freezing UI."""

    bl_idname = "hdri_split.run_background_job"
    bl_label = "HDRI Split Background Job"
    bl_options = {"INTERNAL"}

    _timer: bpy.types.Timer | None = None

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event):
        wm = context.window_manager
        self._timer = wm.event_timer_add(0.1, window=context.window)
        wm.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context: bpy.types.Context, event: bpy.types.Event):
        if event.type != "TIMER":
            return {"PASS_THROUGH"}

        settings: HDRISplitSettings = context.scene.hdri_split
        running, prog, msg = get_job_snapshot()
        settings.is_processing = running
        settings.progress = prog
        settings.progress_text = msg
        _redraw_all_ui(context)

        if running:
            return {"PASS_THROUGH"}

        # Thread finished: remove timer and finalize on the main thread.
        if self._timer is not None:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None

        with _JOB_LOCK:
            results: list[core.SplitResult] = list(_JOB_STATE["results"])
            errors: list[str] = list(_JOB_STATE["errors"])
            skipped: int = int(_JOB_STATE["skipped"])
            total: int = int(_JOB_STATE["total"])
            wire_after: bool = bool(_JOB_STATE["wire_after"])
            world_name: str = str(_JOB_STATE["wire_target_world"])

        _finalize_split_results(
            self, context, settings, results, errors, skipped, total, wire_after, world_name
        )
        _redraw_all_ui(context)
        return {"FINISHED"}

    def cancel(self, context: bpy.types.Context) -> None:
        if self._timer is not None:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None


def _start_background_split(
    operator: bpy.types.Operator,
    context: bpy.types.Context,
    sources: list[Path],
    wire_after: bool,
    sync: bool = False,
) -> bool:
    if is_job_running():
        operator.report({"WARNING"}, "A split job is already running in the background.")
        return False

    settings: HDRISplitSettings = context.scene.hdri_split
    addon_prefs = prefs.get_addon_prefs(context)
    asset_lib = addon_prefs.asset_library_dir if addon_prefs else ""
    bk_dir = addon_prefs.blenderkit_dir if addon_prefs else ""
    preserve_bk = addon_prefs.preserve_blenderkit_subfolder if addon_prefs else True

    if any(core.is_blenderkit_path(p, bk_dir) for p in sources) and not asset_lib:
        operator.report(
            {"WARNING"},
            "Asset Library folder is not set in HDRI Split Preferences; saving inside BlenderKit cache.",
        )

    low_w = _resolve_lowres_width(settings)
    jpg_w = _resolve_jpeg_max_width(settings)
    quality = int(settings.jpeg_quality)
    delete_original = bool(settings.delete_original)
    abs_lib = bpy.path.abspath(asset_lib) if asset_lib else ""
    abs_bk = bpy.path.abspath(bk_dir) if bk_dir else ""
    world_name = context.scene.world.name if context.scene.world else ""

    with _JOB_LOCK:
        _JOB_STATE.update({
            "running": True,
            "progress": 0.0,
            "message": f"Starting {sources[0].name}...",
            "results": [],
            "errors": [],
            "skipped": 0,
            "total": len(sources),
            "wire_target_world": world_name,
            "wire_after": wire_after,
        })

    # Headless Blender (--background) has no modal timer event loop; run synchronously so
    # scripts and agents always receive completed files and wired World nodes immediately.
    run_sync = sync or bpy.app.background
    if run_sync:
        _worker_split_job(sources, low_w, jpg_w, quality, delete_original, abs_lib, abs_bk, preserve_bk)
        with _JOB_LOCK:
            results: list[core.SplitResult] = list(_JOB_STATE["results"])
            errors: list[str] = list(_JOB_STATE["errors"])
            skipped: int = int(_JOB_STATE["skipped"])
            total: int = int(_JOB_STATE["total"])
        ok = _finalize_split_results(
            operator, context, settings, results, errors, skipped, total, wire_after, world_name
        )
        return ok or bool(results)

    settings.is_processing = True
    settings.progress = 0.0
    settings.progress_text = f"Starting {sources[0].name}..."
    _redraw_all_ui(context)

    t = threading.Thread(
        target=_worker_split_job,
        args=(sources, low_w, jpg_w, quality, delete_original, abs_lib, abs_bk, preserve_bk),
        daemon=True,
    )
    t.start()
    bpy.ops.hdri_split.run_background_job("INVOKE_DEFAULT")
    return True


class HDRISPLIT_OT_select_hdri(bpy.types.Operator, ImportHelper):
    bl_idname = "hdri_split.select_hdri"
    bl_label = "Select HDRI..."
    bl_description = "Load an .exr or .hdr straight into the World shader without splitting it"
    bl_options = {"REGISTER", "UNDO"}

    filter_glob: StringProperty(
        default="*.exr;*.hdr",
        options={"HIDDEN"},
    )

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event):
        addon_prefs = prefs.get_addon_prefs(context)
        if addon_prefs and addon_prefs.asset_library_dir and os.path.isdir(addon_prefs.asset_library_dir):
            self.filepath = addon_prefs.asset_library_dir + os.sep
        return super().invoke(context, event)

    def execute(self, context: bpy.types.Context):
        path = Path(self.filepath)
        if not path.is_file() or path.suffix.lower() not in core.SUPPORTED_HDRI_EXTS:
            self.report({"ERROR"}, "Please select a valid .exr or .hdr file.")
            return {"CANCELLED"}
        if context.scene.world is None:
            self.report({"ERROR"}, "No active World.")
            return {"CANCELLED"}

        nodes.restore_original_world(context.scene.world, path)
        context.scene.hdri_split.last_summary = f"Loaded {path.name}"
        self.report({"INFO"}, f"Loaded {path.name}")
        return {"FINISHED"}


class HDRISPLIT_OT_split_active(bpy.types.Operator):
    bl_idname = "hdri_split.split_active"
    bl_label = "Split & Wire Active HDRI"
    bl_description = "Generate <name>/<name>_<W>px.exr + <name>/<name>.jpeg in the background and wire them into the World"
    bl_options = {"REGISTER", "UNDO"}

    sync: BoolProperty(
        name="Synchronous",
        description="Wait for split to finish before returning (automatically enabled in --background mode)",
        default=False,
        options={"SKIP_SAVE"},
    )

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return context.scene is not None and context.scene.world is not None and not is_job_running()

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event):
        settings: HDRISplitSettings = context.scene.hdri_split
        active = nodes.get_active_world_hdri(context.scene.world)
        if active is None or not active.filepath:
            self.report({"ERROR"}, "No HDRI file found in the active World shader.")
            return {"CANCELLED"}
        if active.is_packed:
            self.report({"ERROR"}, "Active HDRI is packed inside the .blend file. Unpack it first.")
            return {"CANCELLED"}

        addon_prefs = prefs.get_addon_prefs(context)
        bk_dir = addon_prefs.blenderkit_dir if addon_prefs else ""
        info = core.inspect_hdri_path(active.filepath, blenderkit_dir=bk_dir)

        if settings.delete_original and info.original_path is not None:
            return context.window_manager.invoke_confirm(self, event)
        return self.execute(context)

    def execute(self, context: bpy.types.Context):
        active = nodes.get_active_world_hdri(context.scene.world)
        if active is None or not active.filepath:
            self.report({"ERROR"}, "No HDRI file found in the active World shader.")
            return {"CANCELLED"}
        if active.is_packed:
            self.report({"ERROR"}, "Active HDRI is packed inside the .blend file. Unpack it first.")
            return {"CANCELLED"}

        addon_prefs = prefs.get_addon_prefs(context)
        bk_dir = addon_prefs.blenderkit_dir if addon_prefs else ""
        info = core.inspect_hdri_path(active.filepath, blenderkit_dir=bk_dir)
        src = info.original_path or info.query_path

        if not _start_background_split(self, context, [src], wire_after=True, sync=bool(self.sync)):
            return {"CANCELLED"}
        return {"FINISHED"}


class HDRISPLIT_OT_batch_split(bpy.types.Operator, ImportHelper):
    bl_idname = "hdri_split.batch_split"
    bl_label = "Batch Split HDRIs..."
    bl_description = "Pick multiple .exr / .hdr files to split in the background without freezing Blender"
    bl_options = {"REGISTER"}

    filter_glob: StringProperty(
        default="*.exr;*.hdr",
        options={"HIDDEN"},
    )
    files: CollectionProperty(
        type=bpy.types.OperatorFileListElement,
        options={"HIDDEN", "SKIP_SAVE"},
    )
    directory: StringProperty(
        subtype="DIR_PATH",
        options={"HIDDEN", "SKIP_SAVE"},
    )
    sync: BoolProperty(
        name="Synchronous",
        description="Wait for batch split to finish before returning (automatically enabled in --background mode)",
        default=False,
        options={"SKIP_SAVE"},
    )

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return not is_job_running()

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event):
        addon_prefs = prefs.get_addon_prefs(context)
        if addon_prefs and addon_prefs.asset_library_dir and os.path.isdir(addon_prefs.asset_library_dir):
            self.filepath = addon_prefs.asset_library_dir + os.sep
        return super().invoke(context, event)

    def execute(self, context: bpy.types.Context):
        selected: list[Path] = []
        if self.files:
            base = Path(self.directory)
            for f in self.files:
                if f.name:
                    selected.append(base / f.name)
        elif self.filepath:
            selected.append(Path(self.filepath))

        selected = [p for p in selected if p.is_file() and p.suffix.lower() in core.SUPPORTED_HDRI_EXTS]
        if not selected:
            self.report({"ERROR"}, "No valid .exr or .hdr files selected.")
            return {"CANCELLED"}

        if not _start_background_split(self, context, selected, wire_after=False, sync=bool(self.sync)):
            return {"CANCELLED"}
        return {"FINISHED"}


class HDRISPLIT_OT_wire_existing(bpy.types.Operator):
    bl_idname = "hdri_split.wire_existing"
    bl_label = "Wire Existing Split"
    bl_description = "Connect the detected low-res EXR and JPEG siblings without re-exporting"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return context.scene is not None and context.scene.world is not None

    def execute(self, context: bpy.types.Context):
        active = nodes.get_active_world_hdri(context.scene.world)
        if active is None or not active.filepath:
            self.report({"ERROR"}, "No HDRI found in the active World shader.")
            return {"CANCELLED"}
        addon_prefs = prefs.get_addon_prefs(context)
        bk_dir = addon_prefs.blenderkit_dir if addon_prefs else ""
        pref_w = _resolve_lowres_width(context.scene.hdri_split)
        info = core.inspect_hdri_path(active.filepath, blenderkit_dir=bk_dir, preferred_lowres_width=pref_w)
        if not info.has_split:
            self.report({"ERROR"}, f"No complete split pair found for '{info.stem}'.")
            return {"CANCELLED"}

        gn = nodes.build_or_update_split_world(
            world=context.scene.world,
            lowres_exr_path=info.lowres_exr_path,
            jpeg_path=info.jpeg_path,
            original_path=info.original_path,
            mode=context.scene.hdri_split.camera_mode,
            sharp_reflections=context.scene.hdri_split.sharp_reflections,
        )
        _sync_settings_from_group(context.scene.hdri_split, gn)
        self.report({"INFO"}, f"Wired {info.lowres_exr_path.name} + {info.jpeg_path.name}")
        return {"FINISHED"}


class HDRISPLIT_OT_restore_original(bpy.types.Operator):
    bl_idname = "hdri_split.restore_original"
    bl_label = "Restore Original"
    bl_description = "Swap the World shader back to the single original EXR/HDR file"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return context.scene is not None and context.scene.world is not None

    def execute(self, context: bpy.types.Context):
        active = nodes.get_active_world_hdri(context.scene.world)
        if active is None or not active.filepath:
            self.report({"ERROR"}, "No active HDRI found.")
            return {"CANCELLED"}
        addon_prefs = prefs.get_addon_prefs(context)
        bk_dir = addon_prefs.blenderkit_dir if addon_prefs else ""
        info = core.inspect_hdri_path(active.filepath, blenderkit_dir=bk_dir)
        if info.original_path is None:
            self.report({"ERROR"}, f"Original EXR/HDR for '{info.stem}' was deleted or not found on disk.")
            return {"CANCELLED"}

        nodes.restore_original_world(context.scene.world, info.original_path)
        self.report({"INFO"}, f"Restored {info.original_path.name}")
        return {"FINISHED"}


class HDRISPLIT_OT_reveal_files(bpy.types.Operator):
    bl_idname = "hdri_split.reveal_files"
    bl_label = "Reveal Files"
    bl_description = "Open the folder containing the active HDRI in your file manager"

    def execute(self, context: bpy.types.Context):
        active = nodes.get_active_world_hdri(context.scene.world)
        if active is None or not active.filepath:
            self.report({"ERROR"}, "No active HDRI path to reveal.")
            return {"CANCELLED"}
        folder = str(Path(active.filepath).parent)
        if not os.path.isdir(folder):
            self.report({"ERROR"}, f"Folder does not exist: {folder}")
            return {"CANCELLED"}
        if sys.platform == "win32":
            os.startfile(folder)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", folder])
        else:
            subprocess.Popen(["xdg-open", folder])
        return {"FINISHED"}


CLASSES = (
    HDRISplitSettings,
    HDRISPLIT_OT_run_background_job,
    HDRISPLIT_OT_select_hdri,
    HDRISPLIT_OT_split_active,
    HDRISPLIT_OT_batch_split,
    HDRISPLIT_OT_wire_existing,
    HDRISPLIT_OT_restore_original,
    HDRISPLIT_OT_reveal_files,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.hdri_split = bpy.props.PointerProperty(type=HDRISplitSettings)


def unregister() -> None:
    if hasattr(bpy.types.Scene, "hdri_split"):
        del bpy.types.Scene.hdri_split
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
