from __future__ import annotations

import gc
import os
import re
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

LOWRES_SUFFIX_RE = re.compile(r"^(.+)_(\d+)px$", re.IGNORECASE)
SUPPORTED_HDRI_EXTS = {".exr", ".hdr"}
JPEG_EXTS = (".jpeg", ".jpg")
HALF_FLOAT_SAFE_MAX = 65500.0


@dataclass
class HDRISplitInfo:
    """Stateless filesystem description of an HDRI and its split siblings."""

    query_path: Path
    directory: Path
    split_dir: Path
    stem: str
    status: str  # "SPLIT_READY", "PARTIAL", "UNPROCESSED"
    original_path: Path | None = None
    lowres_exr_path: Path | None = None
    lowres_width: int | None = None
    jpeg_path: Path | None = None
    all_lowres_exrs: list[tuple[int, Path]] = field(default_factory=list)
    is_blenderkit: bool = False
    is_protected_pack: bool = False

    @property
    def has_split(self) -> bool:
        return self.lowres_exr_path is not None and self.jpeg_path is not None

    @property
    def primary_source(self) -> Path | None:
        return self.original_path or self.lowres_exr_path or self.jpeg_path


def _norm_path(path: str | Path) -> Path:
    return Path(os.path.normpath(os.path.abspath(os.fspath(path))))


def is_blenderkit_path(path: str | Path, blenderkit_dir: str = "") -> bool:
    """Return True if path lives inside a BlenderKit cache directory."""
    p = _norm_path(path)
    parts_lower = [part.lower() for part in p.parts]
    if "blenderkit_data" in parts_lower:
        return True
    if blenderkit_dir:
        try:
            bk_root = _norm_path(blenderkit_dir)
            p.relative_to(bk_root)
            return True
        except ValueError:
            pass
    return False


def is_protected_addon_pack(path: str | Path) -> bool:
    """Return True if path looks like a managed add-on pack (Materialiq / Engon / etc.)."""
    p_lower = str(_norm_path(path)).lower()
    markers = (
        "materialiq",
        "07_engonpacks",
        "botaniq",
        "interniq",
        "traffiq",
    )
    return any(m in p_lower for m in markers)


def extract_stem(path: Path) -> tuple[str, int | None]:
    """Return (base_stem, parsed_lowres_width_or_None)."""
    if path.suffix.lower() == ".exr":
        match = LOWRES_SUFFIX_RE.match(path.stem)
        if match:
            return match.group(1), int(match.group(2))
    return path.stem, None


def inspect_hdri_path(
    path: str | Path,
    blenderkit_dir: str = "",
    preferred_lowres_width: int | None = None,
) -> HDRISplitInfo:
    """Scan disk (zero cache!) to detect split status for an HDRI's base name.

    Standard layout:
      <root>/<stem>.exr (or .hdr)           <- original stays flat
      <root>/<stem>/<stem>_<W>px.exr       <- split low-res EXR
      <root>/<stem>/<stem>.jpeg            <- split sRGB JPEG

    Also recognizes legacy flat splits sitting right beside the original.
    """
    p = _norm_path(path)
    stem, parsed_w = extract_stem(p)
    stem_lower = stem.lower()

    # Determine root folder (where original lives) and split subfolder (<root>/<stem>).
    in_named_subfolder = p.parent.name.lower() == stem_lower and (
        parsed_w is not None or p.suffix.lower() in JPEG_EXTS
    )
    if in_named_subfolder:
        root_dir = p.parent.parent
        split_dir = p.parent
    else:
        root_dir = p.parent
        split_dir = root_dir / stem

    original_path: Path | None = None
    jpeg_path: Path | None = None
    lowres_candidates: list[tuple[int, Path]] = []
    lowres_pattern = re.compile(rf"^{re.escape(stem)}_(\d+)px\.exr$", re.IGNORECASE)

    # Search order: split_dir first (standard), then root_dir (originals + legacy flat splits).
    dirs_to_scan: list[Path] = []
    if split_dir.is_dir():
        dirs_to_scan.append(split_dir)
    if root_dir.is_dir() and root_dir != split_dir:
        dirs_to_scan.append(root_dir)

    seen_lowres: set[str] = set()
    for scan_dir in dirs_to_scan:
        is_split_folder = scan_dir == split_dir
        for entry in scan_dir.iterdir():
            if not entry.is_file():
                continue
            name = entry.name
            suffix_lower = entry.suffix.lower()

            m = lowres_pattern.match(name)
            if m:
                key = str(_norm_path(entry)).lower()
                if key not in seen_lowres:
                    seen_lowres.add(key)
                    lowres_candidates.append((int(m.group(1)), entry))
                continue

            if suffix_lower in SUPPORTED_HDRI_EXTS and entry.stem.lower() == stem_lower:
                # Prefer original at root_dir over anything inside split_dir, and .exr over .hdr.
                if original_path is None:
                    original_path = entry
                elif not is_split_folder and original_path.parent == split_dir:
                    original_path = entry
                elif entry.parent == original_path.parent and suffix_lower == ".exr":
                    original_path = entry
                continue

            if suffix_lower in JPEG_EXTS and entry.stem.lower() == stem_lower:
                # Prefer split_dir over legacy flat, and .jpeg over .jpg.
                if jpeg_path is None:
                    jpeg_path = entry
                elif is_split_folder and jpeg_path.parent != split_dir:
                    jpeg_path = entry
                elif entry.parent == jpeg_path.parent and suffix_lower == ".jpeg":
                    jpeg_path = entry

    lowres_candidates.sort(key=lambda item: (item[0], 1 if item[1].parent == split_dir else 0))

    chosen_exr: Path | None = None
    chosen_width: int | None = None
    if lowres_candidates:
        if p.suffix.lower() == ".exr" and LOWRES_SUFFIX_RE.match(p.stem):
            for w, candidate in lowres_candidates:
                if _norm_path(candidate) == p:
                    chosen_exr, chosen_width = candidate, w
                    break
        if chosen_exr is None and preferred_lowres_width is not None:
            for w, candidate in lowres_candidates:
                if w == preferred_lowres_width:
                    chosen_exr, chosen_width = candidate, w
                    break
        if chosen_exr is None:
            chosen_width, chosen_exr = lowres_candidates[-1]

    if chosen_exr is not None and jpeg_path is not None:
        status = "SPLIT_READY"
    elif chosen_exr is not None or jpeg_path is not None:
        status = "PARTIAL"
    else:
        status = "UNPROCESSED"

    return HDRISplitInfo(
        query_path=p,
        directory=root_dir,
        split_dir=split_dir,
        stem=stem,
        status=status,
        original_path=original_path,
        lowres_exr_path=chosen_exr,
        lowres_width=chosen_width,
        jpeg_path=jpeg_path,
        all_lowres_exrs=lowres_candidates,
        is_blenderkit=is_blenderkit_path(p, blenderkit_dir),
        is_protected_pack=is_protected_addon_pack(p),
    )


def resolve_destination_dir(
    src_path: Path,
    asset_library_dir: str = "",
    blenderkit_dir: str = "",
    preserve_bk_subfolder: bool = True,
) -> tuple[Path, Path, bool]:
    """Return (original_root_dir, split_dir, copied_from_blenderkit).

    Original HDRI stays flat in `original_root_dir`.
    Generated splits live inside `original_root_dir/<stem>/`.
    """
    src = _norm_path(src_path)
    stem, _ = extract_stem(src)
    if is_blenderkit_path(src, blenderkit_dir) and asset_library_dir:
        root_dir = _norm_path(asset_library_dir)
        return root_dir, root_dir / stem, True
    return src.parent, src.parent / stem, False


def linear_to_srgb_uint8(rgb_linear: np.ndarray) -> np.ndarray:
    """Exact IEC 61966-2-1 linear -> sRGB transfer, independent of active OCIO config."""
    clamped = np.clip(rgb_linear, 0.0, 1.0).astype(np.float32, copy=False)
    srgb = np.where(
        clamped <= 0.0031308,
        clamped * 12.92,
        1.055 * np.power(np.maximum(clamped, 1e-12), 1.0 / 2.4) - 0.055,
    )
    return np.clip(np.round(srgb * 255.0), 0.0, 255.0).astype(np.uint8)


def _atomic_write_oiio(target_path: Path, spec, pixels: np.ndarray) -> None:
    import OpenImageIO as oiio

    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.tmp{target_path.suffix}")
    try:
        out = oiio.ImageOutput.create(str(tmp_path))
        if out is None:
            raise RuntimeError(f"OIIO could not create output for {tmp_path}: {oiio.geterror()}")
        ok = out.open(str(tmp_path), spec)
        if not ok:
            raise RuntimeError(f"OIIO failed to open {tmp_path}: {out.geterror()}")
        ok = out.write_image(pixels)
        out.close()
        if not ok:
            raise RuntimeError(f"OIIO failed to write {tmp_path}: {out.geterror()}")
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


_META_CACHE: dict[str, tuple[int, tuple[int, int] | None, int | None]] = {}


def _read_header_meta(path: str | Path) -> tuple[tuple[int, int] | None, int | None]:
    """Read (width, height) and optional hdri_split:jpeg_quality from image header without decoding pixels."""
    try:
        import OpenImageIO as oiio

        inp = oiio.ImageInput.open(str(path))
        if inp is None:
            return None, None
        spec = inp.spec()
        dims = (spec.width, spec.height)
        q_raw = spec.get_int_attribute("hdri_split:jpeg_quality", -1)
        jpeg_q = int(q_raw) if q_raw > 0 else None
        inp.close()
        return dims, jpeg_q
    except Exception:
        return None, None


def _get_header_meta_cached(path: str | Path) -> tuple[tuple[int, int] | None, int | None]:
    key = os.path.normpath(os.path.abspath(os.fspath(path)))
    try:
        mtime_ns = os.stat(key).st_mtime_ns
    except OSError:
        _META_CACHE.pop(key, None)
        return None, None
    cached = _META_CACHE.get(key)
    if cached is not None and cached[0] == mtime_ns:
        return cached[1], cached[2]
    dims, jpeg_q = _read_header_meta(key)
    _META_CACHE[key] = (mtime_ns, dims, jpeg_q)
    return dims, jpeg_q


def get_image_dimensions(path: str | Path) -> tuple[int, int] | None:
    """Read image dimensions from header without decoding pixels."""
    dims, _ = _read_header_meta(path)
    return dims


def get_image_dimensions_cached(path: str | Path) -> tuple[int, int] | None:
    """In-memory (path, mtime_ns) header dimension lookup for responsive UI redraws."""
    dims, _ = _get_header_meta_cached(path)
    return dims


def split_matches_settings(
    info: HDRISplitInfo,
    target_lowres_width: int,
    target_jpeg_max_width: int | None,
    target_jpeg_quality: int | None = None,
    delete_original: bool = False,
) -> bool:
    """Return True if an existing split on disk already matches the selected resolutions and JPEG quality."""
    if not info.has_split or info.lowres_exr_path is None or info.jpeg_path is None:
        return False
    if delete_original and info.original_path is not None:
        return False

    orig_dims = get_image_dimensions_cached(info.original_path) if info.original_path is not None else None
    orig_w = orig_dims[0] if orig_dims is not None else None

    expected_low_w = min(int(target_lowres_width), orig_w) if orig_w is not None else int(target_lowres_width)
    matching_exr = next((p for w, p in info.all_lowres_exrs if w == expected_low_w), None)
    if matching_exr is None:
        return False

    if target_jpeg_quality is not None:
        _, exr_saved_q = _get_header_meta_cached(matching_exr)
        # Splits created before this attribute existed used the default quality (95%).
        effective_q = exr_saved_q if exr_saved_q is not None else 95
        if effective_q != int(target_jpeg_quality):
            return False

    jpg_dims = get_image_dimensions_cached(info.jpeg_path)
    if jpg_dims is None:
        return False
    existing_jpg_w = jpg_dims[0]

    if orig_w is not None:
        expected_jpg_w = orig_w if (target_jpeg_max_width is None or target_jpeg_max_width >= orig_w) else int(target_jpeg_max_width)
        return existing_jpg_w == expected_jpg_w

    if target_jpeg_max_width is None:
        return True
    return existing_jpg_w == int(target_jpeg_max_width)


@dataclass
class SplitResult:
    source_path: Path
    original_path: Path | None
    lowres_exr_path: Path
    jpeg_path: Path
    lowres_size: tuple[int, int]
    jpeg_size: tuple[int, int]
    copied_from_blenderkit: bool = False
    deleted_original: bool = False


def split_hdri(
    source_path: str | Path,
    lowres_width: int = 1024,
    jpeg_max_width: int | None = None,
    jpeg_quality: int = 95,
    delete_original: bool = False,
    asset_library_dir: str = "",
    blenderkit_dir: str = "",
    preserve_bk_subfolder: bool = True,
    progress_cb: Callable[[float, str], None] | None = None,
) -> SplitResult:
    """Split an .exr/.hdr into <stem>_<W>px.exr (16-bit half linear) + <stem>.jpeg (sRGB [0,1]).

    Uses Blender's bundled OpenImageIO + NumPy so it works independently of scene Color Management
    (AgX, Flim OCIO, Saffron/Raw) with zero external dependencies and zero bpy calls (thread-safe).
    """
    import OpenImageIO as oiio

    def _report(frac: float, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(frac, msg)

    src = _norm_path(source_path)
    if not src.is_file():
        raise FileNotFoundError(f"HDRI file not found: {src}")
    if src.suffix.lower() not in SUPPORTED_HDRI_EXTS:
        raise ValueError(f"Unsupported format '{src.suffix}'. Expected .exr or .hdr.")

    stem, parsed_w = extract_stem(src)
    if parsed_w is not None:
        raise ValueError(
            f"'{src.name}' already looks like a low-res split file. Select the original HDRI instead."
        )

    root_dir, split_dir, copied_bk = resolve_destination_dir(
        src,
        asset_library_dir=asset_library_dir,
        blenderkit_dir=blenderkit_dir,
        preserve_bk_subfolder=preserve_bk_subfolder,
    )
    root_dir.mkdir(parents=True, exist_ok=True)
    split_dir.mkdir(parents=True, exist_ok=True)

    # Copy original from BlenderKit cache flat into Asset Library so cache cleanups won't lose it.
    effective_original = src
    if copied_bk:
        _report(0.05, f"Copying {src.name} to Asset Library...")
        dest_original = root_dir / src.name
        if not dest_original.exists() or dest_original.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dest_original)
        effective_original = dest_original

    # Read source image into float32 buffer once.
    _report(0.10, f"Reading {effective_original.name}...")
    src_buf = oiio.ImageBuf(str(effective_original))
    if not src_buf.read(force=True, convert=oiio.FLOAT):
        raise RuntimeError(f"Failed to read '{effective_original}': {src_buf.geterror()}")

    src_spec = src_buf.spec()
    src_w, src_h, nch = src_spec.width, src_spec.height, src_spec.nchannels
    if src_w <= 0 or src_h <= 0:
        raise RuntimeError(f"Invalid image dimensions ({src_w}x{src_h}) for {effective_original}")

    # Normalize to 3 RGB channels (drop alpha / extra AOVs, expand grayscale).
    if nch > 3:
        rgb_buf = oiio.ImageBufAlgo.channels(src_buf, (0, 1, 2), newchannelnames=("R", "G", "B"))
        del src_buf
    elif nch == 1:
        rgb_buf = oiio.ImageBufAlgo.channels(src_buf, (0, 0, 0), newchannelnames=("R", "G", "B"))
        del src_buf
    elif nch == 2:
        rgb_buf = oiio.ImageBufAlgo.channels(src_buf, (0, 1, 0), newchannelnames=("R", "G", "B"))
        del src_buf
    else:
        rgb_buf = src_buf

    # 1) Low-res linear half-float EXR (never upscale; box filter preserves sun energy without ringing).
    actual_low_w = min(int(lowres_width), src_w)
    actual_low_h = max(1, round(src_h * (actual_low_w / src_w)))
    low_roi = oiio.ROI(0, actual_low_w, 0, actual_low_h, 0, 1, 0, 3)
    _report(0.35, f"Resizing EXR to {actual_low_w}x{actual_low_h}...")

    if actual_low_w < src_w:
        low_buf = oiio.ImageBufAlgo.resize(rgb_buf, filtername="box", roi=low_roi)
    else:
        low_buf = rgb_buf

    low_pixels = np.asarray(low_buf.get_pixels(oiio.FLOAT), dtype=np.float32)
    # Replace NaNs/Infs and clamp to valid non-negative HALF range so Cycles never gets NaN/Inf fireflies.
    np.nan_to_num(low_pixels, copy=False, nan=0.0, posinf=HALF_FLOAT_SAFE_MAX, neginf=0.0)
    np.clip(low_pixels, 0.0, HALF_FLOAT_SAFE_MAX, out=low_pixels)

    lowres_exr_path = split_dir / f"{stem}_{actual_low_w}px.exr"
    _report(0.50, f"Writing {lowres_exr_path.name}...")
    exr_spec = oiio.ImageSpec(actual_low_w, actual_low_h, 3, oiio.HALF)
    exr_spec.attribute("compression", "zip")
    exr_spec.attribute("oiio:ColorSpace", "Linear Rec.709")
    clamped_quality = int(np.clip(jpeg_quality, 50, 100))
    exr_spec.attribute("hdri_split:role", "lowres_lighting")
    exr_spec.attribute("hdri_split:source_size", f"{src_w}x{src_h}")
    exr_spec.attribute("hdri_split:jpeg_quality", clamped_quality)
    _atomic_write_oiio(lowres_exr_path, exr_spec, low_pixels)

    del low_pixels
    if low_buf is not rgb_buf:
        del low_buf

    # 2) Un-tonemapped sRGB [0,1] JPEG (never upscale).
    if jpeg_max_width is None or jpeg_max_width >= src_w:
        actual_jpg_w, actual_jpg_h = src_w, src_h
        jpg_buf = rgb_buf
    else:
        actual_jpg_w = int(jpeg_max_width)
        actual_jpg_h = max(1, round(src_h * (actual_jpg_w / src_w)))
        jpg_roi = oiio.ROI(0, actual_jpg_w, 0, actual_jpg_h, 0, 1, 0, 3)
        _report(0.65, f"Resizing JPEG to {actual_jpg_w}x{actual_jpg_h}...")
        jpg_buf = oiio.ImageBufAlgo.resize(rgb_buf, filtername="box", roi=jpg_roi)

    _report(0.75, "Converting linear to sRGB...")
    jpg_float = np.asarray(jpg_buf.get_pixels(oiio.FLOAT), dtype=np.float32)
    np.nan_to_num(jpg_float, copy=False, nan=0.0, posinf=1.0, neginf=0.0)
    jpg_u8 = linear_to_srgb_uint8(jpg_float)

    del jpg_float
    if jpg_buf is not rgb_buf:
        del jpg_buf
    del rgb_buf

    jpeg_path = split_dir / f"{stem}.jpeg"
    _report(0.88, f"Writing {jpeg_path.name}...")
    jpg_spec = oiio.ImageSpec(actual_jpg_w, actual_jpg_h, 3, oiio.UINT8)
    jpg_spec.attribute("Compression", f"jpeg:{int(np.clip(jpeg_quality, 50, 100))}")
    jpg_spec.attribute("jpeg:subsampling", "4:4:4")
    jpg_spec.attribute("oiio:ColorSpace", "sRGB")
    _atomic_write_oiio(jpeg_path, jpg_spec, jpg_u8)

    del jpg_u8
    gc.collect()

    # Safety: only delete original after BOTH outputs exist and are non-empty.
    deleted = False
    final_original: Path | None = effective_original
    if delete_original and lowres_exr_path.is_file() and jpeg_path.is_file():
        if lowres_exr_path.stat().st_size > 0 and jpeg_path.stat().st_size > 0:
            try:
                effective_original.unlink()
                deleted = True
                final_original = None
            except OSError as exc:
                raise RuntimeError(
                    f"Split succeeded, but failed to delete original '{effective_original}': {exc}"
                ) from exc

    _report(1.0, f"Done: {stem}")
    return SplitResult(
        source_path=src,
        original_path=final_original,
        lowres_exr_path=lowres_exr_path,
        jpeg_path=jpeg_path,
        lowres_size=(actual_low_w, actual_low_h),
        jpeg_size=(actual_jpg_w, actual_jpg_h),
        copied_from_blenderkit=copied_bk,
        deleted_original=deleted,
    )
