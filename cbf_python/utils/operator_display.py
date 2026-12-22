"""Fullscreen Operator Cue Display and Printable Sharework Station Markers.

What this module provides
-------------------------
1. Exact PIL renderers matching the colored, white-bordered numbered square
   markers shown in Meshcat (`P1`-`P6` via `STATION_COLORS_HEX`), plus a
   high-contrast black-on-white `"RETREAT"` screen.
2. `generate_printable_station_markers()` to export print-ready 16 cm x 16 cm
   PNG markers (`P1.png`-`P6.png` at 300 DPI with cutting guides) and a 6-page
   A4 PDF (`stations_print_A4.pdf`) for physical placement on the Sharework cell.
3. `OperatorCueDisplay`, a spawn-isolated Tkinter fullscreen display process that
   shows ONLY the operator's current cue (`P1`-`P6` marker or `"RETREAT"`)
   without blocking or jittering the 500 Hz CBF-QP control loop.
"""

from __future__ import annotations

import multiprocessing as mp
import os
from pathlib import Path
from queue import Empty
import sys
from typing import Any, Dict, Iterable, List, Optional

from PIL import Image, ImageDraw, ImageFont

from cbf_python.utils.visualizer import STATION_COLORS_HEX


DEFAULT_STATION_NAMES = ("P1", "P2", "P3", "P4", "P5", "P6")
_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)


def _load_bold_font(font_size: int) -> ImageFont.ImageFont:
    """Load DejaVuSans-Bold at the requested pixel size with safe fallbacks."""
    size = max(10, int(font_size))
    for font_path in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(font_path, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _station_color_and_digit(station_name: str) -> tuple[str, str]:
    """Resolve station hex fill color and short display digit (e.g. 'P1' -> '1')."""
    palette = list(STATION_COLORS_HEX.values())
    if station_name in STATION_COLORS_HEX:
        fill_hex = STATION_COLORS_HEX[station_name]
    else:
        digits_only = "".join(ch for ch in station_name if ch.isdigit())
        idx = (int(digits_only) - 1) if digits_only else 0
        fill_hex = palette[idx % len(palette)]
    digit = station_name.lstrip("Pp") or station_name
    return fill_hex, digit


def render_station_marker_image(
    station_name: str,
    size_px: int = 1200,
    *,
    cut_border: bool = False,
) -> Image.Image:
    """Render a square station marker matching the Meshcat tile style."""
    fill_hex, label = _station_color_and_digit(station_name)
    img = Image.new("RGB", (size_px, size_px), "#FFFFFF")
    draw = ImageDraw.Draw(img)

    border_px = max(8, size_px // 18)
    draw.rectangle(
        [border_px, border_px, size_px - border_px - 1, size_px - border_px - 1],
        fill=fill_hex,
    )

    font = _load_bold_font(int(size_px * 0.56))
    bbox = draw.textbbox((0, 0), label, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    tx = (size_px - tw) / 2.0 - bbox[0]
    ty = (size_px - th) / 2.0 - bbox[1]
    draw.text((tx, ty), label, fill="#FFFFFF", font=font)

    if cut_border:
        # Thin outer cutting guide so the white border remains visible on white paper
        draw.rectangle([0, 0, size_px - 1, size_px - 1], outline="#999999", width=2)

    return img


def render_station_fullscreen_image(station_name: str, width: int, height: int) -> Image.Image:
    """Render a fullscreen operator cue showing the colored station marker centered."""
    canvas = Image.new("RGB", (width, height), "#111111")
    tile_px = max(120, int(min(width, height) * 0.78))
    marker = render_station_marker_image(station_name, size_px=tile_px, cut_border=False)
    x0 = (width - tile_px) // 2
    y0 = (height - tile_px) // 2
    canvas.paste(marker, (x0, y0))
    return canvas


def render_retreat_screen_image(width: int, height: int) -> Image.Image:
    """Render a high-contrast black-on-white 'RETREAT' fullscreen operator cue."""
    canvas = Image.new("RGB", (width, height), "#FFFFFF")
    draw = ImageDraw.Draw(canvas)
    text = "RETREAT"

    # Auto-size bold font so "RETREAT" spans ~78% of screen width without clipping vertically
    target_w = width * 0.78
    target_h = height * 0.60
    font_size = max(24, int(width * 0.20))
    font = _load_bold_font(font_size)
    while font_size > 24:
        font = _load_bold_font(font_size)
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        if tw <= target_w and th <= target_h:
            break
        font_size = max(24, int(font_size * 0.92))

    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    tx = (width - tw) / 2.0 - bbox[0]
    ty = (height - th) / 2.0 - bbox[1]
    draw.text((tx, ty), text, fill="#000000", font=font)
    return canvas


def render_idle_screen_image(width: int, height: int, text: str = "NO STATION") -> Image.Image:
    """Render a neutral dark fullscreen screen when no station is actively reached."""
    canvas = Image.new("RGB", (width, height), "#111111")
    draw = ImageDraw.Draw(canvas)

    target_w = width * 0.65
    target_h = height * 0.25
    font_size = max(20, int(min(width, height) * 0.08))
    font = _load_bold_font(font_size)
    while font_size > 20:
        font = _load_bold_font(font_size)
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        if tw <= target_w and th <= target_h:
            break
        font_size = max(20, int(font_size * 0.90))

    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    tx = (width - tw) / 2.0 - bbox[0]
    ty = (height - th) / 2.0 - bbox[1]
    draw.text((tx, ty), text, fill="#666666", font=font)
    return canvas


def generate_printable_station_markers(
    output_dir: Path,
    station_names: Iterable[str] = DEFAULT_STATION_NAMES,
    size_cm: float = 16.0,
    dpi: int = 300,
) -> List[Path]:
    """Export individual print-ready PNG markers and a combined 6-page A4 PDF."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    size_px = int(round(size_cm / 2.54 * dpi))
    a4_w = int(round(21.0 / 2.54 * dpi))   # 2480 px at 300 DPI
    a4_h = int(round(29.7 / 2.54 * dpi))   # 3508 px at 300 DPI
    caption_font = _load_bold_font(max(24, int(round(dpi * 0.22))))

    written: List[Path] = []
    pdf_pages: List[Image.Image] = []

    for name in station_names:
        marker = render_station_marker_image(name, size_px=size_px, cut_border=True)
        png_path = out_path / f"{name}.png"
        marker.save(png_path, format="PNG", dpi=(dpi, dpi))
        written.append(png_path)

        # Build one centered A4 sheet per station with physical dimension caption
        page = Image.new("RGB", (a4_w, a4_h), "#FFFFFF")
        mx = (a4_w - size_px) // 2
        my = max(int(0.10 * a4_h), (a4_h - size_px) // 2 - int(0.04 * a4_h))
        page.paste(marker, (mx, my))

        draw = ImageDraw.Draw(page)
        caption = f"Station {name} \u2014 Sharework Cell ({size_cm:g} cm x {size_cm:g} cm)"
        cbbox = draw.textbbox((0, 0), caption, font=caption_font)
        cw = cbbox[2] - cbbox[0]
        cx = (a4_w - cw) / 2.0 - cbbox[0]
        cy = my + size_px + int(0.03 * a4_h) - cbbox[1]
        draw.text((cx, cy), caption, fill="#222222", font=caption_font)
        pdf_pages.append(page.convert("RGB"))

    if pdf_pages:
        pdf_path = out_path / "stations_print_A4.pdf"
        pdf_pages[0].save(
            pdf_path,
            format="PDF",
            resolution=float(dpi),
            save_all=True,
            append_images=pdf_pages[1:],
        )
        written.append(pdf_path)

    return written


def _display_worker(
    cmd_queue: Any,
    station_names: tuple[str, ...],
    fullscreen: bool,
    initial_cue: Optional[str] = None,
) -> None:
    """Spawned child process running the Tkinter cue window independently of 500 Hz control."""
    import tkinter as tk
    from PIL import ImageTk

    root = tk.Tk()
    root.title("Sharework Operator Cue")
    if fullscreen:
        root.attributes("-fullscreen", True)
    else:
        root.geometry("960x720")

    root.configure(background="#111111")
    root.update_idletasks()
    root.update()

    init_w = int(root.winfo_width())
    init_h = int(root.winfo_height())
    if init_w <= 1 or init_h <= 1:
        init_w, init_h = (960, 720)

    # Pre-render all station cues plus RETREAT and NONE at actual window/monitor size
    cache: Dict[str, ImageTk.PhotoImage] = {}
    current_size: List[int] = [0, 0]
    default_cue = initial_cue if initial_cue is not None else (station_names[0] if station_names else "RETREAT")
    current_cue: List[str] = [str(default_cue)]

    label = tk.Label(root, borderwidth=0, highlightthickness=0, anchor="center")
    label.pack(fill="both", expand=True)

    def _rebuild_cache(w: int, h: int) -> None:
        if w < 100 or h < 100 or (w, h) == tuple(current_size):
            return
        current_size[0], current_size[1] = w, h
        cache.clear()
        for st_name in station_names:
            cache[st_name] = ImageTk.PhotoImage(
                render_station_fullscreen_image(st_name, w, h)
            )
        cache["RETREAT"] = ImageTk.PhotoImage(render_retreat_screen_image(w, h))
        cache["NONE"] = ImageTk.PhotoImage(render_idle_screen_image(w, h))

    def _apply_cue(cue: str) -> None:
        current_cue[0] = cue
        w, h = current_size[0], current_size[1]
        if cue not in cache:
            if cue == "RETREAT":
                img = render_retreat_screen_image(w, h)
            elif cue == "NONE":
                img = render_idle_screen_image(w, h)
            else:
                img = render_station_fullscreen_image(cue, w, h)
            cache[cue] = ImageTk.PhotoImage(img)
        bg = "#FFFFFF" if cue == "RETREAT" else "#111111"
        root.configure(background=bg)
        label.configure(image=cache[cue], background=bg)

    def _on_configure(event: Any) -> None:
        if event.widget is not root:
            return
        w, h = int(event.width), int(event.height)
        if w >= 100 and h >= 100 and (w, h) != tuple(current_size):
            _rebuild_cache(w, h)
            _apply_cue(current_cue[0])

    _rebuild_cache(init_w, init_h)
    _apply_cue(current_cue[0])

    def _on_close(_event: Any = None) -> None:
        root.destroy()

    root.bind("<Configure>", _on_configure)
    root.bind("<Escape>", _on_close)
    root.bind("q", _on_close)

    def _poll() -> None:
        latest_cue: Optional[str] = None
        should_quit = False
        while True:
            try:
                cmd, payload = cmd_queue.get_nowait()
            except Empty:
                break
            if cmd == "QUIT":
                should_quit = True
            elif cmd == "CUE" and payload is not None:
                latest_cue = str(payload)

        if should_quit:
            root.destroy()
            return
        if latest_cue is not None:
            _apply_cue(latest_cue)
        root.after(30, _poll)

    root.after(30, _poll)
    try:
        root.mainloop()
    except tk.TclError:
        pass


class OperatorCueDisplay:
    """Non-blocking fullscreen cue monitor driven from the 500 Hz experiment runner."""

    def __init__(
        self,
        station_names: Iterable[str] = DEFAULT_STATION_NAMES,
        *,
        enabled: bool = True,
        fullscreen: bool = True,
        initial_cue: Optional[str] = None,
    ) -> None:
        self._station_names = tuple(station_names)
        self._enabled = bool(enabled)
        self._fullscreen = bool(fullscreen)
        self._initial_cue = initial_cue
        self._last_cue: Optional[str] = str(initial_cue) if initial_cue is not None else None
        self._ctx = None
        self._queue = None
        self._proc = None

        if not self._enabled:
            return

        if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
            print("[INFO] OperatorCueDisplay disabled (no DISPLAY environment variable set).")
            self._enabled = False
            return

        self._ctx = mp.get_context("spawn")
        self._queue = self._ctx.Queue()
        self._proc = self._ctx.Process(
            target=_display_worker,
            args=(self._queue, self._station_names, self._fullscreen, self._initial_cue),
            daemon=True,
        )
        self._proc.start()

    def set_cue(self, cue: str) -> None:
        """Display a station marker ('P1'..'P6'), 'RETREAT', or 'NONE'."""
        if not self._enabled or self._queue is None:
            return
        if cue == self._last_cue:
            return
        self._last_cue = cue
        try:
            self._queue.put_nowait(("CUE", str(cue)))
        except Exception:
            pass

    def show_station(self, station_name: str) -> None:
        """Convenience wrapper to display a specific station marker."""
        self.set_cue(station_name)

    def show_retreat(self) -> None:
        """Convenience wrapper to display the black-on-white RETREAT screen."""
        self.set_cue("RETREAT")

    def show_none(self) -> None:
        """Convenience wrapper to display the neutral dark NO STATION screen."""
        self.set_cue("NONE")

    def is_closed(self) -> bool:
        """Return True if the display subprocess was spawned and has exited."""
        return self._proc is not None and self._proc.exitcode is not None

    def close(self) -> None:
        """Terminate the isolated display child process cleanly."""
        if self._proc is None:
            return
        try:
            if self._queue is not None:
                self._queue.put_nowait(("QUIT", None))
        except Exception:
            pass
        self._proc.join(timeout=1.5)
        if self._proc.is_alive():
            self._proc.terminate()
            self._proc.join(timeout=0.5)
        self._proc = None
        self._queue = None
