from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import bpy

from . import core

MANAGED_FLAG = "hdri_split_managed"
META_STEM = "hdri_split_stem"
META_DIR = "hdri_split_dir"
META_EXR = "hdri_split_exr"
META_JPEG = "hdri_split_jpeg"
META_ORIGINAL = "hdri_split_original"
META_MODE = "hdri_split_mode"
META_SHARP_REFL = "hdri_split_sharp_reflections"

NODE_NAME_GROUP = "HDRI_Split_World"
NODE_NAME_MAP = "HS_Mapping"
NODE_NAME_EXR = "HS_Env_EXR"
NODE_NAME_JPEG = "HS_Env_JPEG"
NODE_NAME_EXCESS_SUB = "HS_Excess_Sub"
NODE_NAME_EXCESS_MAX = "HS_Excess_Max"
NODE_NAME_EXCESS_SCALE = "HS_Excess_Scale"
NODE_NAME_HYBRID_ADD = "HS_Hybrid_Add"
NODE_NAME_CAM_IS_JPEG = "HS_Cam_Is_JPEG"
NODE_NAME_CAM_IS_EXR = "HS_Cam_Is_EXR"
NODE_NAME_REFL_MAX1 = "HS_Refl_Max1"
NODE_NAME_REFL_MAX2 = "HS_Refl_Max2"
NODE_NAME_RAY_MIX = "HS_Ray_Mix"
NODE_NAME_BG_LIGHT = "HS_BG_Light"
NODE_NAME_BG_CAM = "HS_BG_Cam"
NODE_NAME_MIX_SHADER = "HS_Mix_Shader"


@dataclass
class ActiveWorldHDRI:
    world: bpy.types.World
    filepath: str | None = None
    is_packed: bool = False
    is_managed: bool = False
    group_node: bpy.types.Node | None = None
    env_node: bpy.types.Node | None = None
    strength: float = 1.0
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0)
    location: tuple[float, float, float] = (0.0, 0.0, 0.0)
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)


def ensure_world_nodes(world: bpy.types.World) -> bpy.types.NodeTree:
    """Return world's node tree, enabling nodes cleanly on Blender 4.2-5.3+."""
    if getattr(world, "node_tree", None) is None:
        world.use_nodes = True
    return world.node_tree


def _get_world_output(nt: bpy.types.NodeTree) -> bpy.types.Node:
    for node in nt.nodes:
        if node.type == "OUTPUT_WORLD" and node.is_active_output:
            return node
    for node in nt.nodes:
        if node.type == "OUTPUT_WORLD":
            return node
    out = nt.nodes.new("ShaderNodeOutputWorld")
    out.location = (400, 0)
    return out


def _get_mix_rgba_sockets(node: bpy.types.Node):
    fac = node.inputs[0]
    rgba_in = [s for s in node.inputs if s.type == "RGBA"]
    rgba_out = next(s for s in node.outputs if s.type == "RGBA")
    return fac, rgba_in[0], rgba_in[1], rgba_out


def _set_colorspace(image: bpy.types.Image, candidates: tuple[str, ...]) -> None:
    """Set the first colorspace name supported by the active OCIO config."""
    try:
        items = {item.identifier for item in image.colorspace_settings.bl_rna.properties["name"].enum_items}
    except Exception:
        items = set()
    for name in candidates:
        if not items or name in items:
            try:
                image.colorspace_settings.name = name
                return
            except TypeError:
                continue


def load_or_reuse_image(path: str | Path, is_linear: bool) -> bpy.types.Image:
    """Load an image reusing an existing datablock with the same resolved path."""
    target = os.path.normpath(os.path.abspath(os.fspath(path)))
    for img in bpy.data.images:
        if img.source != "FILE" or not img.filepath:
            continue
        try:
            existing = os.path.normpath(os.path.abspath(bpy.path.abspath(img.filepath)))
        except Exception:
            continue
        if existing.lower() == target.lower():
            img.reload()
            if is_linear:
                _set_colorspace(img, ("Linear Rec.709", "Linear", "Non-Color"))
            else:
                _set_colorspace(img, ("sRGB",))
            return img

    img = bpy.data.images.load(target, check_existing=False)
    if is_linear:
        _set_colorspace(img, ("Linear Rec.709", "Linear", "Non-Color"))
    else:
        _set_colorspace(img, ("sRGB",))
    return img


def _extract_transform_and_strength(
    nt: bpy.types.NodeTree,
    env_node: bpy.types.Node | None,
) -> tuple[float, tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    strength = 1.0
    rotation = (0.0, 0.0, 0.0)
    location = (0.0, 0.0, 0.0)
    scale = (1.0, 1.0, 1.0)

    # Read Strength from any Background node feeding World Output.
    out = _get_world_output(nt)
    if out.inputs["Surface"].is_linked:
        src = out.inputs["Surface"].links[0].from_node
        if src.type == "BACKGROUND":
            strength = float(src.inputs["Strength"].default_value)
        elif src.type == "GROUP" and src.node_tree and src.node_tree.get(MANAGED_FLAG):
            if "Strength" in src.inputs:
                strength = float(src.inputs["Strength"].default_value)

    if env_node is not None and env_node.inputs["Vector"].is_linked:
        vec_src = env_node.inputs["Vector"].links[0].from_node
        if vec_src.type == "MAPPING":
            rotation = tuple(float(v) for v in vec_src.inputs["Rotation"].default_value)
            location = tuple(float(v) for v in vec_src.inputs["Location"].default_value)
            scale = tuple(float(v) for v in vec_src.inputs["Scale"].default_value)

    return strength, rotation, location, scale


def _find_upstream_env_node(start_node: bpy.types.Node, visited: set[int] | None = None) -> bpy.types.Node | None:
    if visited is None:
        visited = set()
    ptr = start_node.as_pointer()
    if ptr in visited:
        return None
    visited.add(ptr)

    if start_node.type == "TEX_ENVIRONMENT":
        return start_node

    if start_node.type == "GROUP" and start_node.node_tree:
        for gn in start_node.node_tree.nodes:
            if gn.type == "GROUP_OUTPUT":
                found = _find_upstream_env_node(gn, visited)
                if found is not None:
                    return found

    for inp in start_node.inputs:
        for link in inp.links:
            found = _find_upstream_env_node(link.from_node, visited)
            if found is not None:
                return found
    return None


def get_active_world_hdri(world: bpy.types.World | None) -> ActiveWorldHDRI | None:
    """Detect the active HDRI (managed split group or plain Environment Texture) in a World."""
    if world is None:
        return None
    if getattr(world, "node_tree", None) is None:
        return ActiveWorldHDRI(world=world)

    nt = world.node_tree
    out = _get_world_output(nt)

    # 1) Check for our managed HDRI Split group connected to World Output.
    if out.inputs["Surface"].is_linked:
        top_node = out.inputs["Surface"].links[0].from_node
        if top_node.type == "GROUP" and top_node.node_tree and top_node.node_tree.get(MANAGED_FLAG):
            ng = top_node.node_tree
            exr_path = ng.get(META_EXR, "")
            orig_path = ng.get(META_ORIGINAL, "")
            jpeg_path = ng.get(META_JPEG, "")
            chosen = ""
            for candidate in (orig_path, exr_path, jpeg_path):
                if candidate and os.path.isfile(candidate):
                    chosen = candidate
                    break
            if not chosen:
                chosen = exr_path or orig_path or jpeg_path

            mapping = ng.nodes.get(NODE_NAME_MAP)
            rotation = tuple(float(v) for v in mapping.inputs["Rotation"].default_value) if mapping else (0.0, 0.0, 0.0)
            if mapping and mapping.inputs["Rotation"].is_linked:
                rot_src = mapping.inputs["Rotation"].links[0].from_node
                if rot_src.type == "COMBXYZ":
                    rz = float(top_node.inputs["Rotation Z"].default_value) if "Rotation Z" in top_node.inputs else float(rot_src.inputs["Z"].default_value)
                    rotation = (
                        float(rot_src.inputs["X"].default_value),
                        float(rot_src.inputs["Y"].default_value),
                        rz,
                    )
            location = tuple(float(v) for v in mapping.inputs["Location"].default_value) if mapping else (0.0, 0.0, 0.0)
            scale = tuple(float(v) for v in mapping.inputs["Scale"].default_value) if mapping else (1.0, 1.0, 1.0)
            strength = float(top_node.inputs["Strength"].default_value) if "Strength" in top_node.inputs else 1.0
            return ActiveWorldHDRI(
                world=world,
                filepath=chosen or None,
                is_managed=True,
                group_node=top_node,
                strength=strength,
                rotation=rotation,
                location=location,
                scale=scale,
            )

    # 2) Walk upstream from World Output for any Environment Texture.
    env_node = _find_upstream_env_node(out)
    # 3) Fallback: any Environment Texture in the world node tree.
    if env_node is None:
        for node in nt.nodes:
            if node.type == "TEX_ENVIRONMENT" and node.image is not None:
                env_node = node
                break

    if env_node is None:
        return ActiveWorldHDRI(world=world)

    strength, rotation, location, scale = _extract_transform_and_strength(nt, env_node)
    img = env_node.image
    if img is None:
        return ActiveWorldHDRI(
            world=world,
            env_node=env_node,
            strength=strength,
            rotation=rotation,
            location=location,
            scale=scale,
        )

    is_packed = img.packed_file is not None
    raw_path = bpy.path.abspath(img.filepath) if img.filepath else ""
    resolved = os.path.normpath(os.path.abspath(raw_path)) if raw_path else None
    return ActiveWorldHDRI(
        world=world,
        filepath=resolved,
        is_packed=is_packed,
        env_node=env_node,
        strength=strength,
        rotation=rotation,
        location=location,
        scale=scale,
    )


def _ensure_interface_socket(ng: bpy.types.NodeTree, name: str, in_out: str, socket_type: str, default=None, min_val=None, max_val=None):
    for item in ng.interface.items_tree:
        if item.item_type == "SOCKET" and item.name == name and item.in_out == in_out:
            return item
    sock = ng.interface.new_socket(name=name, in_out=in_out, socket_type=socket_type)
    if default is not None and hasattr(sock, "default_value"):
        sock.default_value = default
    if min_val is not None and hasattr(sock, "min_value"):
        sock.min_value = min_val
    if max_val is not None and hasattr(sock, "max_value"):
        sock.max_value = max_val
    return sock


def build_or_update_split_world(
    world: bpy.types.World,
    lowres_exr_path: str | Path,
    jpeg_path: str | Path,
    original_path: str | Path | None = None,
    mode: str = "HYBRID",
    sharp_reflections: bool = False,
    hdr_excess: float = 1.0,
) -> bpy.types.Node:
    """Create or update the managed Hybrid HDR Split World node group on `world`.

    Graph math (scene-referred linear, OCIO-agnostic):
      - All lighting / diffuse / volume rays -> lowres_exr (Linear)
      - Camera (and optionally Glossy / Transmission) rays:
          HYBRID:    jpeg(sRGB->linear) + max(0, lowres_exr - 1.0) * HDR_Excess
          JPEG_ONLY: jpeg(sRGB->linear)
          EXR_ONLY:  lowres_exr
    """
    nt = ensure_world_nodes(world)
    out = _get_world_output(nt)
    active = get_active_world_hdri(world)

    strength = active.strength if active else 1.0
    rotation = active.rotation if active else (0.0, 0.0, 0.0)
    location = active.location if active else (0.0, 0.0, 0.0)
    scale = active.scale if active else (1.0, 1.0, 1.0)

    exr_img = load_or_reuse_image(lowres_exr_path, is_linear=True)
    jpg_img = load_or_reuse_image(jpeg_path, is_linear=False)

    info = core.inspect_hdri_path(lowres_exr_path)
    stem = info.stem

    # Reuse existing managed group node if present on this World, else create a new one.
    group_node = active.group_node if (active and active.is_managed) else None
    if group_node is not None and group_node.node_tree is not None:
        ng = group_node.node_tree
        ng.nodes.clear()
        ng.links.clear()
    else:
        ng_name = f"HDRI Split - {stem}"
        ng = bpy.data.node_groups.new(ng_name, "ShaderNodeTree")
        group_node = nt.nodes.new("ShaderNodeGroup")
        group_node.name = NODE_NAME_GROUP
        group_node.label = f"HDRI Split ({stem})"
        group_node.node_tree = ng
        group_node.location = (out.location.x - 320, out.location.y)

    # Clear and define clean group interface sockets.
    ng.interface.clear()
    _ensure_interface_socket(ng, "Surface", "OUTPUT", "NodeSocketShader")
    s_strength = _ensure_interface_socket(ng, "Strength", "INPUT", "NodeSocketFloat", default=strength, min_val=0.0)
    s_rot = _ensure_interface_socket(ng, "Rotation Z", "INPUT", "NodeSocketFloat", default=rotation[2])
    s_rot.subtype = "ANGLE"
    _ensure_interface_socket(ng, "HDR Excess", "INPUT", "NodeSocketFloat", default=hdr_excess, min_val=0.0)

    # Build internal node graph.
    g_in = ng.nodes.new("NodeGroupInput")
    g_in.location = (-1100, -100)
    g_out = ng.nodes.new("NodeGroupOutput")
    g_out.location = (700, 0)

    tex_coord = ng.nodes.new("ShaderNodeTexCoord")
    tex_coord.location = (-1250, 220)

    comb_rot = ng.nodes.new("ShaderNodeCombineXYZ")
    comb_rot.location = (-1050, 40)
    comb_rot.inputs["X"].default_value = rotation[0]
    comb_rot.inputs["Y"].default_value = rotation[1]
    ng.links.new(g_in.outputs["Rotation Z"], comb_rot.inputs["Z"])

    mapping = ng.nodes.new("ShaderNodeMapping")
    mapping.name = NODE_NAME_MAP
    mapping.location = (-860, 220)
    mapping.inputs["Location"].default_value = location
    mapping.inputs["Scale"].default_value = scale
    ng.links.new(tex_coord.outputs["Generated"], mapping.inputs["Vector"])
    ng.links.new(comb_rot.outputs["Vector"], mapping.inputs["Rotation"])

    env_exr = ng.nodes.new("ShaderNodeTexEnvironment")
    env_exr.name = NODE_NAME_EXR
    env_exr.label = "Low-Res EXR (Lighting + HDR Excess)"
    env_exr.image = exr_img
    env_exr.location = (-600, 320)
    ng.links.new(mapping.outputs["Vector"], env_exr.inputs["Vector"])

    env_jpg = ng.nodes.new("ShaderNodeTexEnvironment")
    env_jpg.name = NODE_NAME_JPEG
    env_jpg.label = "High-Res JPEG (sRGB [0,1])"
    env_jpg.image = jpg_img
    env_jpg.location = (-600, 0)
    ng.links.new(mapping.outputs["Vector"], env_jpg.inputs["Vector"])

    # Hybrid HDR excess recovery: jpeg + max(0, exr - 1.0) * hdr_excess
    sub = ng.nodes.new("ShaderNodeVectorMath")
    sub.name = NODE_NAME_EXCESS_SUB
    sub.operation = "SUBTRACT"
    sub.inputs[1].default_value = (1.0, 1.0, 1.0)
    sub.location = (-300, 180)
    ng.links.new(env_exr.outputs["Color"], sub.inputs[0])

    vmax = ng.nodes.new("ShaderNodeVectorMath")
    vmax.name = NODE_NAME_EXCESS_MAX
    vmax.operation = "MAXIMUM"
    vmax.inputs[1].default_value = (0.0, 0.0, 0.0)
    vmax.location = (-120, 180)
    ng.links.new(sub.outputs["Vector"], vmax.inputs[0])

    vscale = ng.nodes.new("ShaderNodeVectorMath")
    vscale.name = NODE_NAME_EXCESS_SCALE
    vscale.operation = "SCALE"
    vscale.location = (60, 180)
    ng.links.new(vmax.outputs["Vector"], vscale.inputs[0])
    ng.links.new(g_in.outputs["HDR Excess"], vscale.inputs["Scale"])

    vadd = ng.nodes.new("ShaderNodeVectorMath")
    vadd.name = NODE_NAME_HYBRID_ADD
    vadd.operation = "ADD"
    vadd.location = (240, 120)
    ng.links.new(env_jpg.outputs["Color"], vadd.inputs[0])
    ng.links.new(vscale.outputs["Vector"], vadd.inputs[1])

    # Un-clamped mode switches (controlled by panel EnumProperty).
    mix_jpeg = ng.nodes.new("ShaderNodeMix")
    mix_jpeg.name = NODE_NAME_CAM_IS_JPEG
    mix_jpeg.data_type = "RGBA"
    mix_jpeg.blend_type = "MIX"
    mix_jpeg.clamp_factor = True
    mix_jpeg.clamp_result = False
    mix_jpeg.location = (60, -80)
    fac_j, a_j, b_j, out_j = _get_mix_rgba_sockets(mix_jpeg)
    fac_j.default_value = 1.0 if mode == "JPEG_ONLY" else 0.0
    ng.links.new(vadd.outputs["Vector"], a_j)
    ng.links.new(env_jpg.outputs["Color"], b_j)

    mix_exr = ng.nodes.new("ShaderNodeMix")
    mix_exr.name = NODE_NAME_CAM_IS_EXR
    mix_exr.data_type = "RGBA"
    mix_exr.blend_type = "MIX"
    mix_exr.clamp_factor = True
    mix_exr.clamp_result = False
    mix_exr.location = (240, -80)
    fac_e, a_e, b_e, out_e = _get_mix_rgba_sockets(mix_exr)
    fac_e.default_value = 1.0 if mode == "EXR_ONLY" else 0.0
    ng.links.new(out_j, a_e)
    ng.links.new(env_exr.outputs["Color"], b_e)

    # Light Path selector: Camera ray, optionally OR Glossy OR Transmission.
    lp = ng.nodes.new("ShaderNodeLightPath")
    lp.location = (-300, -300)

    rmax1 = ng.nodes.new("ShaderNodeMath")
    rmax1.name = NODE_NAME_REFL_MAX1
    rmax1.operation = "MAXIMUM"
    rmax1.location = (-80, -340)
    ng.links.new(lp.outputs["Is Glossy Ray"], rmax1.inputs[0])
    ng.links.new(lp.outputs["Is Transmission Ray"], rmax1.inputs[1])

    rmax2 = ng.nodes.new("ShaderNodeMath")
    rmax2.name = NODE_NAME_REFL_MAX2
    rmax2.operation = "MAXIMUM"
    rmax2.location = (100, -300)
    ng.links.new(lp.outputs["Is Camera Ray"], rmax2.inputs[0])
    ng.links.new(rmax1.outputs["Value"], rmax2.inputs[1])

    ray_mix = ng.nodes.new("ShaderNodeMix")
    ray_mix.name = NODE_NAME_RAY_MIX
    ray_mix.data_type = "FLOAT"
    ray_mix.location = (280, -260)
    ray_mix.inputs[0].default_value = 1.0 if sharp_reflections else 0.0
    ng.links.new(lp.outputs["Is Camera Ray"], ray_mix.inputs[2])
    ng.links.new(rmax2.outputs["Value"], ray_mix.inputs[3])

    bg_light = ng.nodes.new("ShaderNodeBackground")
    bg_light.name = NODE_NAME_BG_LIGHT
    bg_light.location = (400, 260)
    ng.links.new(env_exr.outputs["Color"], bg_light.inputs["Color"])
    ng.links.new(g_in.outputs["Strength"], bg_light.inputs["Strength"])

    bg_cam = ng.nodes.new("ShaderNodeBackground")
    bg_cam.name = NODE_NAME_BG_CAM
    bg_cam.location = (400, 40)
    ng.links.new(out_e, bg_cam.inputs["Color"])
    ng.links.new(g_in.outputs["Strength"], bg_cam.inputs["Strength"])

    mix_shader = ng.nodes.new("ShaderNodeMixShader")
    mix_shader.name = NODE_NAME_MIX_SHADER
    mix_shader.location = (560, 120)
    ng.links.new(ray_mix.outputs[0], mix_shader.inputs["Fac"])
    ng.links.new(bg_light.outputs["Background"], mix_shader.inputs[1])
    ng.links.new(bg_cam.outputs["Background"], mix_shader.inputs[2])

    ng.links.new(mix_shader.outputs["Shader"], g_out.inputs["Surface"])

    # Push metadata onto the node group (informational only; disk remains source of truth).
    ng[MANAGED_FLAG] = True
    ng[META_STEM] = stem
    ng[META_DIR] = str(Path(lowres_exr_path).parent)
    ng[META_EXR] = os.path.normpath(os.path.abspath(os.fspath(lowres_exr_path)))
    ng[META_JPEG] = os.path.normpath(os.path.abspath(os.fspath(jpeg_path)))
    ng[META_ORIGINAL] = (
        os.path.normpath(os.path.abspath(os.fspath(original_path))) if original_path else ""
    )
    ng[META_MODE] = mode
    ng[META_SHARP_REFL] = bool(sharp_reflections)

    # Set group node socket values and connect directly to World Output.
    group_node.inputs["Strength"].default_value = strength
    group_node.inputs["Rotation Z"].default_value = rotation[2]
    group_node.inputs["HDR Excess"].default_value = hdr_excess
    group_node.label = f"HDRI Split ({stem})"
    nt.links.new(group_node.outputs["Surface"], out.inputs["Surface"])
    return group_node


def apply_mode_to_group(group_node: bpy.types.Node, mode: str) -> None:
    ng = getattr(group_node, "node_tree", None)
    if ng is None or not ng.get(MANAGED_FLAG):
        return
    ng[META_MODE] = mode
    mix_jpeg = ng.nodes.get(NODE_NAME_CAM_IS_JPEG)
    mix_exr = ng.nodes.get(NODE_NAME_CAM_IS_EXR)
    if mix_jpeg:
        mix_jpeg.inputs[0].default_value = 1.0 if mode == "JPEG_ONLY" else 0.0
    if mix_exr:
        mix_exr.inputs[0].default_value = 1.0 if mode == "EXR_ONLY" else 0.0


def apply_sharp_reflections_to_group(group_node: bpy.types.Node, enabled: bool) -> None:
    ng = getattr(group_node, "node_tree", None)
    if ng is None or not ng.get(MANAGED_FLAG):
        return
    ng[META_SHARP_REFL] = bool(enabled)
    ray_mix = ng.nodes.get(NODE_NAME_RAY_MIX)
    if ray_mix:
        ray_mix.inputs[0].default_value = 1.0 if enabled else 0.0


def restore_original_world(world: bpy.types.World, original_path: str | Path) -> bpy.types.Node:
    """Wire a single standard Environment Texture node (preserving Strength & Rotation)."""
    nt = ensure_world_nodes(world)
    out = _get_world_output(nt)
    active = get_active_world_hdri(world)

    strength = active.strength if active else 1.0
    rotation = active.rotation if active else (0.0, 0.0, 0.0)
    location = active.location if active else (0.0, 0.0, 0.0)
    scale = active.scale if active else (1.0, 1.0, 1.0)

    is_linear = Path(original_path).suffix.lower() not in core.JPEG_EXTS
    img = load_or_reuse_image(original_path, is_linear=is_linear)

    # Reuse existing plain Environment Texture if already wired cleanly.
    if active and not active.is_managed and active.env_node is not None:
        env = active.env_node
        env.image = img
        if not out.inputs["Surface"].is_linked:
            bg = nt.nodes.new("ShaderNodeBackground")
            bg.inputs["Strength"].default_value = strength
            bg.location = (out.location.x - 200, out.location.y)
            nt.links.new(env.outputs["Color"], bg.inputs["Color"])
            nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
        return env

    if active and active.group_node is not None:
        old_ng = active.group_node.node_tree
        nt.nodes.remove(active.group_node)
        if old_ng is not None and old_ng.users == 0:
            bpy.data.node_groups.remove(old_ng)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (out.location.x - 860, out.location.y)

    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.location = (out.location.x - 680, out.location.y)
    mapping.inputs["Location"].default_value = location
    mapping.inputs["Rotation"].default_value = rotation
    mapping.inputs["Scale"].default_value = scale

    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = img
    env.location = (out.location.x - 460, out.location.y)

    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = strength
    bg.location = (out.location.x - 200, out.location.y)

    nt.links.new(tc.outputs["Generated"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], env.inputs["Vector"])
    nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    return env
