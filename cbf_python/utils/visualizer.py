"""Visualization tools for 3D simulation, metric diagnostics, and parameter tuning."""

import io
import threading
import time
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
import meshcat.geometry as g
import meshcat.transformations as tf
import meshcat_shapes
import numpy as np
from pinocchio.visualize import MeshcatVisualizer
from plotly.subplots import make_subplots
import plotly.graph_objects as go


STATION_COLORS_HEX: Dict[str, str] = {
    "P1": "#156082",  # Deep teal-blue (matches reference square)
    "P2": "#2E7D32",  # Forest green
    "P3": "#D97706",  # Amber / orange
    "P4": "#7C3AED",  # Violet
    "P5": "#DC2626",  # Crimson red
    "P6": "#0D9488",  # Cyan-teal
}


def _make_station_tile_png(label: str, fill_hex: str, size_px: int = 256) -> Optional[bytes]:
    """Render a square PNG marker with a white border, solid fill, and bold white label."""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return None

    img = Image.new("RGBA", (size_px, size_px), "#FFFFFF")
    draw = ImageDraw.Draw(img)
    border_px = max(8, size_px // 18)
    draw.rectangle(
        [border_px, border_px, size_px - border_px - 1, size_px - border_px - 1],
        fill=fill_hex,
    )

    font = None
    font_size = int(size_px * 0.56)
    for font_path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        try:
            font = ImageFont.truetype(font_path, font_size)
            break
        except Exception:
            continue
    if font is None:
        font = ImageFont.load_default()

    bbox = draw.textbbox((0, 0), label, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    tx = (size_px - tw) / 2.0 - bbox[0]
    ty = (size_px - th) / 2.0 - bbox[1]
    draw.text((tx, ty), label, fill="#FFFFFF", font=font)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class VisualizationDaemon:
    """Runs a Meshcat refresher in an independent daemon thread.

    The control loop calls push_state with the latest data; the background thread
    renders the most recent snapshot without stalling the real-time servo loop.
    """

    def __init__(self, viz: MeshcatVisualizer, refresh_hz: float = 60.0, start_thread: bool = True) -> None:
        self.viz = viz
        self.refresh_hz = refresh_hz
        self._lock = threading.Lock()

        self._q: Optional[np.ndarray] = None
        self._Tgoal: Optional[np.ndarray] = None
        self._obstacles: Optional[List[np.ndarray]] = None
        self._obstacle_velocities: List[np.ndarray] = []
        self._highlight_points: Optional[List[np.ndarray]] = None
        self._viz_string: str = ""
        self._path: List[np.ndarray] = []
        self._pending_stations: Optional[tuple] = None

        self._hud = self.viz.viewer["/overlay/speed_text"]
        self._hud.set_transform(tf.translation_matrix([1.0, -0.5, 1.4]))
        self._pathview = self.viz.viewer["/path"]

        self._created_obstacles: set[str] = set()
        self._created_highlights: set[str] = set()
        self._created_goal: bool = False

        self._thread: Optional[threading.Thread] = None
        if start_thread:
            self._thread = threading.Thread(target=self._thread_main, daemon=True)
            self._thread.start()

    @staticmethod
    def _filter_finite_points(points: List[np.ndarray]) -> List[np.ndarray]:
        filtered: List[np.ndarray] = []
        for p in points:
            p_arr = np.asarray(p, dtype=float).reshape(-1)
            if p_arr.size == 3 and np.all(np.isfinite(p_arr)):
                filtered.append(p_arr.copy())
        return filtered

    def push_state(
        self,
        q: np.ndarray,
        Tgoal: Optional[Any] = None,
        obstacles: Optional[List[np.ndarray]] = None,
        obstacle_velocities: Optional[List[np.ndarray]] = None,
        viz_string: str = "",
        highlight_points: Optional[List[np.ndarray]] = None,
    ) -> None:
        """Update latest simulation state thread-safely in O(1) time."""
        if not self._lock.locked():
            with self._lock:
                self._q = q.copy()
                if Tgoal is None:
                    self._Tgoal = None
                elif hasattr(Tgoal, "homogeneous"):
                    self._Tgoal = Tgoal.homogeneous.copy()
                else:
                    self._Tgoal = np.asarray(Tgoal).copy()
                if obstacles is not None:
                    self._obstacles = self._filter_finite_points(obstacles)
                if obstacle_velocities is not None:
                    self._obstacle_velocities = [v.copy() for v in obstacle_velocities]
                else:
                    self._obstacle_velocities = []
                if highlight_points is not None:
                    self._highlight_points = self._filter_finite_points(highlight_points)
                self._viz_string = str(viz_string)

    def publish_path(self, pts: np.ndarray) -> None:
        """Publish a continuous 3D poly-line connecting path waypoints."""
        with self._lock:
            self._path = pts.copy()

    def publish_stations(
        self,
        stations: Dict[str, Any],
        rail_z: float = 1.022,
        tile_size: float = 0.16,
        target_radius: Optional[float] = None,
        target_box_half_extents: Optional[Any] = None,
    ) -> None:
        """Queue colored, numbered square station markers to be rendered on the Meshcat daemon thread."""
        box_tuple: Optional[tuple[float, float, float]] = None
        if target_box_half_extents is not None:
            arr = np.asarray(target_box_half_extents, dtype=float).reshape(-1)
            if arr.size == 3:
                box_tuple = (float(arr[0]), float(arr[1]), float(arr[2]))
        with self._lock:
            self._pending_stations = (
                dict(stations),
                float(rail_z),
                float(tile_size),
                float(target_radius) if target_radius is not None else None,
                box_tuple,
            )

    def _render_stations(
        self,
        stations: Dict[str, Any],
        rail_z: float,
        tile_size: float,
        target_radius: Optional[float] = None,
        target_box_half_extents: Optional[tuple[float, float, float]] = None,
    ) -> None:
        fallback_palette = list(STATION_COLORS_HEX.values())
        rot_upright = tf.rotation_matrix(np.pi / 2.0, [0.0, 0.0, 1.0])

        for idx, name in enumerate(sorted(stations.keys())):
            st = stations[name]
            xyz = np.asarray(st.xyz if hasattr(st, "xyz") else st["xyz"], dtype=float)
            fill_hex = STATION_COLORS_HEX.get(name, fallback_palette[idx % len(fallback_palette)])
            color_int = int(fill_hex.lstrip("#"), 16)
            digit = name.lstrip("Pp") or name

            png_bytes = _make_station_tile_png(digit, fill_hex)
            if png_bytes is not None:
                mat = g.MeshBasicMaterial(
                    map=g.ImageTexture(image=g.PngImage(png_bytes))
                )
            else:
                mat = g.MeshLambertMaterial(color=color_int)

            tile_node = self.viz.viewer[f"/stations/{name}/tile"]
            tile_node.set_object(g.Box([tile_size, tile_size, 0.006]), mat)
            T_tile = tf.translation_matrix([float(xyz[0]), float(xyz[1]), float(rail_z)]) @ rot_upright
            tile_node.set_transform(T_tile)

            # Vertical indicator stem connecting rail marker up to 3D tool0 target height
            stem_node = self.viz.viewer[f"/stations/{name}/stem"]
            pts = np.array(
                [
                    [float(xyz[0]), float(xyz[1]), float(rail_z)],
                    [float(xyz[0]), float(xyz[1]), float(xyz[2])],
                ],
                dtype=float,
            ).T
            stem_node.set_object(
                g.Line(g.PointsGeometry(pts), g.LineBasicMaterial(color=color_int))
            )

            if target_box_half_extents is not None and all(v > 0.0 for v in target_box_half_extents):
                tx, ty, tz = target_box_half_extents
                T_target = tf.translation_matrix([float(xyz[0]), float(xyz[1]), float(xyz[2])])
                center_node = self.viz.viewer[f"/stations/{name}/target_center"]
                center_node.set_object(
                    g.Sphere(0.025), g.MeshLambertMaterial(color=color_int)
                )
                center_node.set_transform(T_target)

                zone_node = self.viz.viewer[f"/stations/{name}/target_zone"]
                zone_node.set_object(
                    g.Box([2.0 * tx, 2.0 * ty, 2.0 * tz]),
                    g.MeshLambertMaterial(color=color_int, opacity=0.25, transparent=True),
                )
                zone_node.set_transform(T_target)
            elif target_radius is not None and target_radius > 0.0:
                T_target = tf.translation_matrix([float(xyz[0]), float(xyz[1]), float(xyz[2])])
                center_node = self.viz.viewer[f"/stations/{name}/target_center"]
                center_node.set_object(
                    g.Sphere(0.025), g.MeshLambertMaterial(color=color_int)
                )
                center_node.set_transform(T_target)

                zone_node = self.viz.viewer[f"/stations/{name}/target_zone"]
                zone_node.set_object(
                    g.Sphere(float(target_radius)),
                    g.MeshLambertMaterial(color=color_int, opacity=0.25, transparent=True),
                )
                zone_node.set_transform(T_target)

    def _flush(self) -> None:
        if not self._lock.acquire(blocking=False):
            return

        try:
            q_copy = self._q.copy() if self._q is not None else None
            Tgoal_copy = self._Tgoal.copy() if self._Tgoal is not None else None
            obstacles_copy = [p.copy() for p in self._obstacles] if self._obstacles is not None else None
            highlight_copy = [p.copy() for p in self._highlight_points] if self._highlight_points is not None else None
            obs_vel_copy = [v.copy() for v in self._obstacle_velocities] if self._obstacle_velocities else None
            viz_string_copy = str(self._viz_string)

            stations_copy = self._pending_stations
            self._pending_stations = None

            path_src = self._path
            if path_src is None or len(path_src) == 0:
                path_copy = None
            elif isinstance(path_src, np.ndarray):
                path_copy = path_src.copy()
                self._path = path_src[:0].copy()
            else:
                path_copy = list(path_src)
                self._path = []
        finally:
            self._lock.release()

        if stations_copy is not None:
            self._render_stations(*stations_copy)

        if q_copy is not None:
            self.viz.display(q_copy)

        if Tgoal_copy is not None:
            if not self._created_goal:
                side = 0.2
                self.viz.viewer["goal"].set_object(
                    g.Box([side, side, side / 10]), g.MeshLambertMaterial(color=0x00FF00)
                )
                self._created_goal = True
            self.viz.viewer["goal"].set_transform(Tgoal_copy)

        if obstacles_copy is not None:
            active_obs: set[str] = set()
            for i, pos in enumerate(obstacles_copy):
                node_name = f"obstacle_{i}"
                active_obs.add(node_name)
                if node_name not in self._created_obstacles:
                    color = 0x000000 if i == 7 else 0xFF0000
                    self.viz.viewer[node_name].set_object(
                        g.Sphere(0.1), g.MeshLambertMaterial(color=color)
                    )
                    self._created_obstacles.add(node_name)
                self.viz.viewer[node_name].set_transform(tf.translation_matrix(pos))
            for stale_node in list(self._created_obstacles - active_obs):
                self.viz.viewer[stale_node].delete()
                self._created_obstacles.remove(stale_node)

        if highlight_copy is not None:
            active_hl: set[str] = set()
            for i, pos in enumerate(highlight_copy):
                node_name = f"/tracked_hand/kp_{i}"
                active_hl.add(node_name)
                if node_name not in self._created_highlights:
                    self.viz.viewer[node_name].set_object(
                        g.Sphere(0.115), g.MeshLambertMaterial(color=0x00E5FF)
                    )
                    self._created_highlights.add(node_name)
                self.viz.viewer[node_name].set_transform(tf.translation_matrix(pos))
            for stale_node in list(self._created_highlights - active_hl):
                self.viz.viewer[stale_node].delete()
                self._created_highlights.remove(stale_node)

        if viz_string_copy:
            meshcat_shapes.textarea(self._hud, viz_string_copy, width=1.5, height=1.0, font_size=80)

        if path_copy is not None and len(path_copy) > 0:
            vertices = np.asarray(path_copy, dtype=float).T
            line_geom = g.LineLoop(g.PointsGeometry(vertices), g.LineBasicMaterial(color=0xFF0000))
            self._pathview.set_object(line_geom)

    def _thread_main(self) -> None:
        dt = 1.0 / self.refresh_hz
        while True:
            self._flush()
            time.sleep(dt)


class StochasticCBFVisualizer:
    """Collects stochastic safety observations and computes mean vector and covariance matrix."""

    def __init__(self, n: int = 50) -> None:
        self.n = n
        self.h_vec: List[float] = []
        self.d_vec: List[float] = []
        self.v_vec: List[float] = []
        self.time_vec: List[float] = []
        self.cov_matrix: Optional[np.ndarray] = None
        self.h_mean: Optional[float] = None
        self.d_mean: Optional[float] = None
        self.v_mean: Optional[float] = None

    def update_vectors(self, h: float, d: float, v_rel: float, t: float) -> None:
        self.h_vec.append(h)
        self.d_vec.append(d)
        self.v_vec.append(v_rel)
        self.time_vec.append(t)

    def compute_mean_cov(self, print_val: bool = False) -> None:
        if not self.h_vec:
            return
        data_matrix = np.vstack((self.h_vec, self.d_vec, self.v_vec))
        self.cov_matrix = np.cov(data_matrix)
        self.h_mean = float(np.mean(self.h_vec))
        self.d_mean = float(np.mean(self.d_vec))
        self.v_mean = float(np.mean(self.v_vec))

        if print_val:
            print("--- Data Means ---")
            print(f"h: {self.h_mean:.4f}, d: {self.d_mean:.4f}, v: {self.v_mean:.4f}")
            print("--- Covariance Matrix ---")
            print(np.round(self.cov_matrix, 4))


def make_summary_figure(
    computation_times: Any,
    h_log: Any,
    trj_error_log: Any,
    scaling_log: Any,
    nbins: int = 100,
    height: int = 900,
    show: bool = True,
) -> go.Figure:
    """Build and optionally display an interactive 4-panel diagnostic Plotly figure."""
    fig = make_subplots(
        rows=4,
        cols=1,
        subplot_titles=(
            "Computation Time Distribution",
            "Safety Margin h (evolution)",
            "Trajectory Error (evolution)",
            "Time-Scaling Factor (evolution)",
        ),
        row_heights=[0.25, 0.25, 0.25, 0.25],
        vertical_spacing=0.12,
    )

    fig.add_trace(go.Histogram(x=computation_times, name="Total", opacity=0.5, nbinsx=nbins), row=1, col=1)
    fig.add_trace(go.Scatter(y=h_log, mode="lines+markers", name="h"), row=2, col=1)
    fig.add_trace(go.Scatter(y=trj_error_log, mode="lines+markers", name="Trajectory error"), row=3, col=1)
    fig.add_trace(go.Scatter(y=scaling_log, mode="lines+markers", name="Scaling factor"), row=4, col=1)

    fig.update_layout(
        barmode="overlay",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=height,
        margin=dict(l=60, r=20, t=80, b=60),
    )

    fig.update_xaxes(title_text="Computation time [s]", row=1, col=1)
    fig.update_yaxes(title_text="Count", row=1, col=1)
    fig.update_xaxes(title_text="Iteration", row=2, col=1)
    fig.update_yaxes(title_text="h", row=2, col=1)
    fig.update_xaxes(title_text="Iteration", row=3, col=1)
    fig.update_yaxes(title_text="Trajectory error [rad]", row=3, col=1)
    fig.update_xaxes(title_text="Iteration", row=4, col=1)
    fig.update_yaxes(title_text="Scaling", row=4, col=1)

    if show:
        fig.show()
    return fig


def plot_lambdas(
    t_list: List[float],
    gamma_list: List[float],
    lambda_pos_list: List[float],
    lambda_vel_list: List[float],
    lambda_acc_list: List[float],
    lambda_scaling_list: List[float],
) -> None:
    """Plot gamma and lambda multipliers over 5 synchronized subplots."""
    fig, axs = plt.subplots(5, 1, figsize=(10, 12), sharex=True)

    axs[0].plot(t_list, gamma_list, label=r"$\gamma$", color="purple", linewidth=2)
    axs[0].set_ylabel("Gamma")
    axs[0].legend(loc="best")
    axs[0].grid(True, linestyle=":", alpha=0.7)
    axs[0].set_title("Evolution of Gamma and Lambda Multipliers")

    axs[1].plot(t_list, lambda_pos_list, label=r"$\lambda_{pos}$", color="blue", linewidth=2)
    axs[1].set_ylabel("Pos")
    axs[1].legend(loc="best")
    axs[1].grid(True, linestyle=":", alpha=0.7)

    axs[2].plot(t_list, lambda_vel_list, label=r"$\lambda_{vel}$", color="orange", linewidth=2)
    axs[2].set_ylabel("Vel")
    axs[2].legend(loc="best")
    axs[2].grid(True, linestyle=":", alpha=0.7)

    axs[3].plot(t_list, lambda_acc_list, label=r"$\lambda_{acc}$", color="green", linewidth=2)
    axs[3].set_ylabel("Acc")
    axs[3].legend(loc="best")
    axs[3].grid(True, linestyle=":", alpha=0.7)

    axs[4].plot(t_list, lambda_scaling_list, label=r"$\lambda_{scaling}$", color="red", linewidth=2)
    axs[4].set_ylabel("Scaling")
    axs[4].legend(loc="best")
    axs[4].grid(True, linestyle=":", alpha=0.7)
    axs[4].set_xlabel("Time (t)", fontsize=12)

    plt.tight_layout()
    plt.show()


def calculate_polynomial_lambda(
    eta: np.ndarray, r: float, s: float, t: float, l_inf: float, l_sup: float
) -> np.ndarray:
    """Polynomial transition function for normalized parameter eta in [0, 1]."""
    return l_inf + (l_sup - l_inf) * (r * (eta ** s) + (1.0 - r) * (eta ** t))


def launch_interactive_polynomial_viewer() -> None:
    """Launch interactive Matplotlib window with sliders to visualize polynomial adaptation curves."""
    init_r, init_s, init_t = 1.0, 2.0, 4.0
    init_l_inf, init_l_sup = 1.0, 5.0
    eta = np.linspace(0, 1, 500)

    fig, ax = plt.subplots(figsize=(8, 8))
    plt.subplots_adjust(left=0.1, bottom=0.4)

    [line] = ax.plot(
        eta,
        calculate_polynomial_lambda(eta, init_r, init_s, init_t, init_l_inf, init_l_sup),
        linewidth=2,
        color="blue",
        label=r"$\lambda(\eta)$",
    )
    ax.axhline(0, color="red", linestyle="--", linewidth=1.5, label="Non-negativity constraint")
    ax.set_xlim(0, 1)
    ax.set_ylim(-2, 10)
    ax.set_xlabel(r"$\eta$ (Normalized Transition)", fontsize=12)
    ax.set_ylabel(r"$\lambda_i$", fontsize=12)
    ax.set_title("Interactive Weight Adaptation Rule", fontsize=14)
    ax.grid(True, linestyle=":", alpha=0.7)
    ax.legend(loc="upper left")

    axcolor = "lightgoldenrodyellow"
    ax_r = plt.axes([0.15, 0.25, 0.65, 0.03], facecolor=axcolor)
    ax_s = plt.axes([0.15, 0.20, 0.65, 0.03], facecolor=axcolor)
    ax_t = plt.axes([0.15, 0.15, 0.65, 0.03], facecolor=axcolor)
    ax_linf = plt.axes([0.15, 0.10, 0.65, 0.03], facecolor=axcolor)
    ax_lsup = plt.axes([0.15, 0.05, 0.65, 0.03], facecolor=axcolor)

    slider_r = Slider(ax_r, "r (Weight)", -5.0, 5.0, valinit=init_r, valstep=0.1)
    slider_s = Slider(ax_s, "s (Exp 1)", 0.1, 5.0, valinit=init_s, valstep=0.1)
    slider_t = Slider(ax_t, "t (Exp 2)", 0.1, 10.0, valinit=init_t, valstep=0.1)
    slider_linf = Slider(ax_linf, r"$\lambda_{inf}$", 0.0, 10.0, valinit=init_l_inf, valstep=0.5)
    slider_lsup = Slider(ax_lsup, r"$\lambda_{sup}$", 0.0, 10.0, valinit=init_l_sup, valstep=0.5)

    def update(_: Any) -> None:
        r = slider_r.val
        s = slider_s.val
        t = slider_t.val
        l_inf = slider_linf.val
        l_sup = slider_lsup.val

        if t <= s:
            slider_t.set_val(s + 0.1)
            t = slider_t.val

        new_y = calculate_polynomial_lambda(eta, r, s, t, l_inf, l_sup)
        line.set_ydata(new_y)
        min_y = min(-2.0, float(np.min(new_y)) - 1.0)
        max_y = max(10.0, float(np.max(new_y)) + 1.0)
        ax.set_ylim(min_y, max_y)
        fig.canvas.draw_idle()

    slider_r.on_changed(update)
    slider_s.on_changed(update)
    slider_t.on_changed(update)
    slider_linf.on_changed(update)
    slider_lsup.on_changed(update)

    plt.show()
