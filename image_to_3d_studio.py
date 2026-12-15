import os, sys, threading, subprocess, tempfile, traceback
from splash_screen import SplashScreen
import numpy as np
from PIL import Image
from splash_screen import SplashScreen
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(HERE, "TripoSR"), HERE):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

# ---------------------------------------------------------------- viewer mode
if len(sys.argv) == 3 and sys.argv[1] == "--view":
    import trimesh
    trimesh.load(sys.argv[2]).show()
    sys.exit(0)

import trimesh
import customtkinter as ctk
from tkinter import filedialog, messagebox

_cache = {}


def get_device():
    import torch
    if torch.cuda.is_available():
        return "cuda:0"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ---------------------------------------------------------------- preprocessing
def remove_bg(img):
    import rembg
    if "rembg" not in _cache:
        _cache["rembg"] = rembg.new_session()
    return rembg.remove(img.convert("RGBA"), session=_cache["rembg"])


# ---------------------------------------------------------------- engine 1: TripoSR
def run_triposr(img, res, do_bg, log):
    import torch
    from tsr.system import TSR
    from tsr.utils import resize_foreground
    dev = get_device()
    if "tsr" not in _cache:
        log("Loading TripoSR weights (first run downloads ~1.7 GB)...")
        m = TSR.from_pretrained("stabilityai/TripoSR", config_name="config.yaml", weight_name="model.ckpt")
        m.renderer.set_chunk_size(8192)
        _cache["tsr"] = m
    m = _cache["tsr"].to(dev)
    if do_bg:
        log("Removing background...")
        rgba = resize_foreground(remove_bg(img), 0.85)
        a = np.array(rgba).astype(np.float32) / 255.0
        a = a[:, :, :3] * a[:, :, 3:4] + (1 - a[:, :, 3:4]) * 0.5
        image = Image.fromarray((a * 255).astype(np.uint8))
    else:
        image = img.convert("RGB")
    log(f"Running TripoSR on {dev}...")
    with torch.no_grad():
        codes = m([image], device=dev)
    log(f"Extracting mesh (marching cubes {res}^3)...")
    mesh = m.extract_mesh(codes, True, resolution=res)[0]
    return mesh, None


# ---------------------------------------------------------------- engine 2: depth relief
def blur(z, n):
    for _ in range(n):
        p = np.pad(z, 1, mode="edge")
        z = (p[1:-1, 1:-1] * 4 + p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) / 8.0
    return z


def run_relief(img, res, do_bg, strength, thickness, smooth, log):
    from transformers import pipeline
    if "depth" not in _cache:
        log("Loading Depth Anything V2 (first run downloads ~100 MB)...")
        dev = 0 if get_device().startswith("cuda") else -1
        _cache["depth"] = pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf", device=dev)
    rgb = img.convert("RGB")
    mask = None
    if do_bg:
        log("Removing background...")
        mask_img = remove_bg(img).split()[-1]
    log("Estimating depth...")
    d = _cache["depth"](rgb)["depth"]
    W0, H0 = rgb.size
    s = res / max(W0, H0)
    gw, gh = max(8, int(W0 * s)), max(8, int(H0 * s))
    d = np.asarray(d.resize((gw, gh), Image.BICUBIC), np.float32)
    if do_bg:
        mask = np.asarray(mask_img.resize((gw, gh), Image.BILINEAR)) > 127
    sel = d[mask] if mask is not None and mask.any() else d
    lo, hi = np.percentile(sel, 1), np.percentile(sel, 99)
    z = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)       # 1 = near
    z = blur(z, smooth)
    depth_preview = Image.fromarray((z * 255).astype(np.uint8)).resize((W0, H0))

    m = max(gw, gh)
    xs = (np.arange(gw) / (gw - 1) - 0.5) * (gw / m)
    ys = (0.5 - np.arange(gh) / (gh - 1)) * (gh / m)
    X, Y = np.meshgrid(xs, ys)
    Zf = z * strength
    N = gw * gh
    front = np.stack([X, Y, Zf], -1).reshape(-1, 3)
    back = np.stack([X, Y, np.full_like(Zf, -thickness)], -1).reshape(-1, 3)
    verts = np.vstack([front, back])

    idx = np.arange(N).reshape(gh, gw)
    a, b, c, dd = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    if mask is not None:
        keep = mask[:-1, :-1] & mask[:-1, 1:] & mask[1:, :-1] & mask[1:, 1:]
        a, b, c, dd = a[keep], b[keep], c[keep], dd[keep]
    a, b, c, dd = a.ravel(), b.ravel(), c.ravel(), dd.ravel()
    F = np.vstack([np.stack([a, c, dd], 1), np.stack([a, dd, b], 1)])
    # closed solid: back face + walls along boundary edges
    E = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    key = np.sort(E, 1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    B = E[cnt[inv.ravel()] == 1]
    ea, eb = B[:, 0], B[:, 1]
    walls = np.vstack([np.stack([ea, eb + N, eb], 1), np.stack([ea, ea + N, eb + N], 1)])
    faces = np.vstack([F, F[:, ::-1] + N, walls])

    gx, gy = np.meshgrid(np.arange(gw) / (gw - 1), 1 - np.arange(gh) / (gh - 1))
    uvg = np.stack([gx.ravel(), gy.ravel()], 1)
    uv = np.vstack([uvg, uvg])
    mesh = trimesh.Trimesh(verts, faces, process=False)
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=rgb, metallicFactor=0.0, roughnessFactor=1.0)
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, image=rgb, material=mat)
    return mesh, depth_preview


# ---------------------------------------------------------------- post-processing
def postprocess(mesh, size, smooth_it, target_faces, pivot_bottom, log):
    mesh = mesh.copy()
    textured = isinstance(mesh.visual, trimesh.visual.TextureVisuals) and mesh.visual.uv is not None
    if not textured:
        mesh.merge_vertices()
        mesh.remove_unreferenced_vertices()
    if smooth_it > 0 and not textured:
        log(f"Smoothing ({smooth_it} it)...")
        trimesh.smoothing.filter_taubin(mesh, iterations=smooth_it)
    if target_faces and not textured and len(mesh.faces) > target_faces:
        log(f"Decimating {len(mesh.faces):,} -> {target_faces:,} faces...")
        try:
            from scipy.spatial import cKDTree
            old_v, old_c = mesh.vertices.copy(), mesh.visual.vertex_colors.copy()
            new = mesh.simplify_quadric_decimation(face_count=target_faces)
            new.visual.vertex_colors = old_c[cKDTree(old_v).query(new.vertices)[1]]
            mesh = new
        except Exception as e:
            log(f"Decimation skipped ({e}). pip install fast-simplification scipy")
    if not textured:
        trimesh.repair.fix_normals(mesh)
    ext = mesh.extents.max()
    if ext > 0:
        mesh.apply_scale(size / ext)
    off = -mesh.bounds.mean(0)
    if pivot_bottom:
        off[1] = -mesh.bounds[0][1]
    mesh.apply_translation(off)
    return mesh


def export_mesh(mesh, path):
    ext = os.path.splitext(path)[1].lower()
    m = mesh.copy()
    if ext in (".ply", ".stl") and isinstance(m.visual, trimesh.visual.TextureVisuals):
        m.visual = m.visual.to_color() if ext == ".ply" else trimesh.visual.ColorVisuals()
    m.export(path)


# ---------------------------------------------------------------- UI
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# Kianersi 3D Studio - neon blue visual system
C = {
    "bg": "#050A14",
    "panel": "#0A1425",
    "panel2": "#0D1B31",
    "panel3": "#101F38",
    "line": "#123D70",
    "blue": "#08A8FF",
    "blue2": "#1677FF",
    "cyan": "#38D8FF",
    "text": "#F4F8FF",
    "muted": "#9DB5DA",
    "green": "#20D58A",
    "purple": "#6C4DFF",
}

ctk.set_default_color_theme("blue")


ICON_FILES = {
    "home": "3643769-building-home-house-main-menu-start_113416.png",
    "archive": "3643772-archive-archives-document-folder-open_113445.png",
    "about": "4213426-about-description-help-info-information-notification_115427.png",
    "export": "export_icon_143019.png",
    "gallery": "frame_gallery_image_images_photo_picture_pictures_icon_123209.png",
    "histogram": "icons8-histogram-50.png",
    "images": "images_icon-icons.com_50365.png",
    "resize": "resize_120328.png",
    "settings": "settingscog_87317.png",
}


class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Kianersi 3D Studio")
        # Match the supplied 1536x1024 reference layout.
        self.geometry("1536x1024")
        self.minsize(1280, 800)
        self.configure(fg_color=C["bg"])
        self.img = None
        self.mesh = None
        self.preview_image = None
        self.depth_image = None
        self.tmp = os.path.join(tempfile.gettempdir(), "kianersi_3d_preview.glb")
        self._banner_ref = None
        self._logo_ref = None
        self._preview_ref = None
        self._depth_ref = None
        self._info_ref = None
        self._icon_cache = {}

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)
        self.grid_rowconfigure(4, weight=0, minsize=1)
        self._build_header()
        self._build_workspace()
        self._build_footer()
        self.protocol("WM_DELETE_WINDOW", self.destroy)
        # Remove the native Windows title bar while keeping the normal taskbar
        # presence is not guaranteed by frameless mode; the window has no native title bar.
        self.after(120, self._apply_custom_window_frame)

    def _card(self, parent, **kwargs):
        return ctk.CTkFrame(
            parent, fg_color=C["panel"], corner_radius=18,
            border_width=1, border_color=C["line"], **kwargs
        )

    def _icon(self, name, size=(22, 22)):
        """Load a supplied PNG icon, tint it for the dark UI, and retain its reference."""
        key = (name, size)
        if key not in self._icon_cache:
            path = os.path.join(HERE, "assets", ICON_FILES[name])
            if not os.path.isfile(path):
                return None
            with Image.open(path) as source:
                rgba = source.convert("RGBA")
            # The supplied icons are dark monochrome artwork. Keep their alpha
            # edges and recolor them in the studio's cyan accent for visibility.
            alpha = rgba.getchannel("A")
            tinted = Image.new("RGBA", rgba.size, (91, 207, 255, 0))
            tinted.putalpha(alpha)
            self._icon_cache[key] = ctk.CTkImage(
                light_image=tinted, dark_image=tinted, size=size
            )
        return self._icon_cache[key]

    def _section_title(self, parent, text, icon="settings"):
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=16, pady=(14, 8))
        icon_image = self._icon(icon, (22, 22))
        ctk.CTkLabel(
            row, text="" if icon_image else "◆", image=icon_image,
            text_color=C["cyan"], font=("Segoe UI Symbol", 18, "bold")
        ).pack(side="left", padx=(0, 10))
        ctk.CTkLabel(row, text=text, text_color=C["text"],
                     font=("Segoe UI", 16, "bold")).pack(side="left")
        return row

    def _build_header(self):
        # Center the banner and navigation together, with clear spacing.
        header = ctk.CTkFrame(
            self, fg_color="#030914", corner_radius=22,
            border_width=1, border_color="#123D70", height=120
        )
        self.header = header
        header.grid(row=0, column=0, sticky="ew", padx=16, pady=(5, 5))
        header.grid_propagate(False)
        header.grid_columnconfigure(0, weight=1)

        centered = ctk.CTkFrame(header, fg_color="transparent")
        centered.place(relx=0.5, rely=0.5, anchor="center")

        banner_path = os.path.join(HERE, "banner", "Kianersi 3D Studio Banner.png")
        if os.path.isfile(banner_path):
            try:
                banner = Image.open(banner_path).convert("RGBA")
                banner.thumbnail((430, 120), Image.Resampling.LANCZOS)
                self._banner_ref = ctk.CTkImage(
                    light_image=banner, dark_image=banner, size=banner.size
                )
                ctk.CTkLabel(
                    centered, text="", image=self._banner_ref,
                    fg_color="transparent"
                ).pack(side="left", padx=(12, 30), pady=0)
            except Exception:
                ctk.CTkLabel(
                    centered, text="Kianersi 3D Studio", text_color=C["text"],
                    font=("Segoe UI", 22, "bold")
                ).pack(side="left", padx=(12, 30))
        else:
            ctk.CTkLabel(
                centered, text="Kianersi 3D Studio", text_color=C["text"],
                font=("Segoe UI", 22, "bold")
            ).pack(side="left", padx=(12, 30))

        self.home_btn = ctk.CTkButton(
            centered, text="Home", image=self._icon("home", (20, 20)),
            compound="left", width=112, height=42, corner_radius=21,
            fg_color="#08264A", hover_color="#0B3D70", border_width=1,
            border_color=C["blue"], text_color=C["text"],
            font=("Segoe UI", 13, "bold")
        )
        self.home_btn.pack(side="left", padx=14)

        self.about_btn = ctk.CTkButton(
            centered, text="About", image=self._icon("about", (19, 19)),
            compound="left", width=104, height=42, corner_radius=21,
            command=self.show_about,
            fg_color="transparent", hover_color="#10223C",
            text_color=C["muted"], font=("Segoe UI", 13)
        )
        self.about_btn.pack(side="left", padx=(14, 12))

    def show_about(self):
        """Open the branded About page in a separate window."""
        if getattr(self, "_about_window", None) is not None:
            try:
                if self._about_window.winfo_exists():
                    self._about_window.lift()
                    self._about_window.focus_force()
                    return
            except Exception:
                pass

        win = ctk.CTkToplevel(self)
        self._about_window = win
        win.title("About | Kianersi 3D Studio")
        win.geometry("900x760")
        win.minsize(720, 620)
        win.configure(fg_color=C["bg"])
        win.transient(self)
        win.grab_set()

        # Center the About window over the main application.
        win.update_idletasks()
        x = self.winfo_rootx() + max(0, (self.winfo_width() - 900) // 2)
        y = self.winfo_rooty() + max(0, (self.winfo_height() - 760) // 2)
        win.geometry(f"900x760+{x}+{y}")

        shell = ctk.CTkFrame(win, fg_color="transparent")
        shell.pack(fill="both", expand=True, padx=24, pady=22)

        hero = ctk.CTkFrame(
            shell, fg_color="#071A31", corner_radius=24,
            border_width=1, border_color=C["blue"]
        )
        hero.pack(fill="x", pady=(0, 16))

        banner_path = os.path.join(HERE, "banner", "Kianersi 3D Studio Banner.png")
        logo_loaded = False
        if os.path.isfile(banner_path):
            try:
                logo = Image.open(banner_path).convert("RGBA")
                logo.thumbnail((520, 150), Image.Resampling.LANCZOS)
                self._about_logo_ref = ctk.CTkImage(
                    light_image=logo, dark_image=logo, size=logo.size
                )
                ctk.CTkLabel(
                    hero, text="", image=self._about_logo_ref,
                    fg_color="transparent"
                ).pack(pady=(22, 8))
                logo_loaded = True
            except Exception:
                pass
        if not logo_loaded:
            ctk.CTkLabel(
                hero, text="♛  KIANERSI 3D STUDIO", text_color=C["text"],
                font=("Segoe UI", 30, "bold")
            ).pack(pady=(25, 8))

        ctk.CTkLabel(
            hero, text="TURN YOUR IMAGES INTO 3D REALITY",
            text_color=C["cyan"], font=("Segoe UI", 13, "bold")
        ).pack(pady=(0, 5))
        ctk.CTkLabel(
            hero, text="Create. Innovate. Transform.",
            text_color=C["muted"], font=("Segoe UI", 12)
        ).pack(pady=(0, 22))

        about_card = ctk.CTkFrame(
            shell, fg_color=C["panel"], corner_radius=20,
            border_width=1, border_color=C["line"]
        )
        about_card.pack(fill="x", pady=(0, 14))
        ctk.CTkLabel(
            about_card, text="ABOUT THE APPLICATION", text_color=C["cyan"],
            font=("Segoe UI", 14, "bold")
        ).pack(anchor="w", padx=22, pady=(18, 8))
        about_text = (
            "Kianersi 3D Studio is a creative 2D-to-3D application designed to make "
            "3D creation more accessible. Turn a single image into an AI-generated "
            "3D model with TripoSR, or create a depth-based 3D relief using Depth "
            "Anything V2.\n\n"
            "Fine-tune resolution, depth, thickness, smoothing, model scale and pivot "
            "settings, then preview your result and export it in popular formats "
            "including GLB, glTF, OBJ, PLY and STL. Whether you are exploring 3D "
            "design, preparing assets, or bringing an idea to life, this studio "
            "puts powerful tools in one focused workspace."
        )
        ctk.CTkLabel(
            about_card, text=about_text, text_color=C["text"],
            font=("Segoe UI", 12), justify="left", anchor="w",
            wraplength=800
        ).pack(fill="x", padx=22, pady=(0, 20))

        creator_card = ctk.CTkFrame(
            shell, fg_color="#091A30", corner_radius=20,
            border_width=1, border_color="#1769A8"
        )
        creator_card.pack(fill="x", pady=(0, 14))
        ctk.CTkLabel(
            creator_card, text="MEET THE DEVELOPER", text_color=C["cyan"],
            font=("Segoe UI", 14, "bold")
        ).pack(anchor="w", padx=22, pady=(17, 5))
        ctk.CTkLabel(
            creator_card, text="AMIN KIANERSI", text_color=C["text"],
            font=("Segoe UI", 24, "bold")
        ).pack(anchor="w", padx=22, pady=(2, 4))
        bio_text = (
            "Software Developer | Machine Learning Specialist | Data Scientist\n"
            "With 10 years of programming experience, Amin Kianersi works at the "
            "intersection of software engineering, machine learning and data science. "
            "He is passionate about building intelligent, practical tools that turn "
            "complex technology into creative experiences."
        )
        ctk.CTkLabel(
            creator_card, text=bio_text, text_color=C["muted"],
            font=("Segoe UI", 12), justify="left", anchor="w",
            wraplength=800
        ).pack(fill="x", padx=22, pady=(0, 15))

        contact = ctk.CTkFrame(shell, fg_color="transparent")
        contact.pack(fill="x", pady=(2, 8))
        ctk.CTkLabel(
            contact, text="TELEGRAM", text_color=C["muted"],
            font=("Segoe UI", 11, "bold")
        ).pack(side="left", padx=(4, 12))
        ctk.CTkLabel(
            contact, text="@KianersiTach", text_color=C["cyan"],
            font=("Segoe UI", 14, "bold")
        ).pack(side="left")
        ctk.CTkButton(
            contact, text="Copy ID", width=90, height=32, corner_radius=10,
            fg_color="#0B4779", hover_color="#087DDB",
            command=lambda: self._copy_telegram_id(win)
        ).pack(side="left", padx=12)

        ctk.CTkLabel(
            shell, text="CRAFTED BY AMIN KIANERSI  •  KIANERSI TECHNOLOGIES",
            text_color="#6685AE", font=("Segoe UI", 10, "bold")
        ).pack(pady=(2, 8))
        ctk.CTkButton(
            shell, text="Close", width=140, height=40, corner_radius=14,
            fg_color="#0A3763", hover_color="#0B67A8",
            border_width=1, border_color=C["blue"],
            command=win.destroy
        ).pack(pady=(0, 2))

    @staticmethod
    def _copy_telegram_id(parent):
        parent.clipboard_clear()
        parent.clipboard_append("KianersiTach")
        parent.update()

    def _apply_custom_window_frame(self):
        """Keep native Windows title-bar controls and hide only its outer border."""
        if sys.platform != "win32":
            return
        try:
            # Ensure the normal Windows title bar (minimize, maximize, close)
            # remains enabled. Do not use overrideredirect or remove WS_CAPTION.
            self.overrideredirect(False)

            # Windows 11+: ask DWM to suppress only the thin outer border.
            try:
                import ctypes
                from ctypes import wintypes

                hwnd = wintypes.HWND(self.winfo_id())
                DWMWA_BORDER_COLOR = 34
                DWMWA_COLOR_NONE = 0xFFFFFFFE
                border_color = ctypes.c_uint(DWMWA_COLOR_NONE)
                ctypes.windll.dwmapi.DwmSetWindowAttribute(
                    hwnd,
                    DWMWA_BORDER_COLOR,
                    ctypes.byref(border_color),
                    ctypes.sizeof(border_color)
                )
            except Exception:
                # Older Windows versions may not support the DWM border setting.
                pass
        except Exception as exc:
            self.log(f"Window frame setting could not be applied: {exc}")

    def _fallback_header(self, parent):
        ctk.CTkLabel(
            parent, text="♛  Kianersi 3D Studio",
            text_color=C["text"], font=("Segoe UI", 30, "bold")
        ).pack(anchor="w", padx=28, pady=(20, 2))
        ctk.CTkLabel(
            parent, text="Turn Your Images Into 3D Reality",
            text_color=C["muted"], font=("Segoe UI", 13)
        ).pack(anchor="w", padx=88, pady=(0, 18))

    def _build_workspace(self):
        # Three-column composition: compact left controls, full-height center image,
        # and model/export information on the right, matching the reference layout.
        work = ctk.CTkFrame(self, fg_color="transparent")
        work.grid(row=1, column=0, sticky="nsew", padx=16, pady=(0, 10))
        work.grid_columnconfigure(0, weight=0, minsize=330)
        work.grid_columnconfigure(1, weight=1, minsize=470)
        work.grid_columnconfigure(2, weight=0, minsize=300)
        work.grid_rowconfigure(0, weight=1)

        self.side = ctk.CTkScrollableFrame(
            work, width=320, fg_color="#071326", corner_radius=24,
            border_width=1, border_color="#087DDB"
        )
        self.side.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        self._section_title(self.side, "Input Image", "gallery")

        self.drop_zone = ctk.CTkFrame(
            self.side, fg_color="#050E1D", corner_radius=16,
            border_width=1, border_color="#24558B", height=205
        )
        self.drop_zone.pack(fill="x", padx=14, pady=(2, 12))
        self.drop_zone.pack_propagate(False)
        ctk.CTkLabel(
            self.drop_zone, text="", image=self._icon("images", (54, 54)),
            fg_color="transparent"
        ).pack(pady=(14, 0))
        ctk.CTkLabel(self.drop_zone, text="Drop an image here",
                     text_color="#B9D1F5", font=("Segoe UI", 14)).pack(pady=(0, 2))
        ctk.CTkLabel(self.drop_zone, text="or click to browse",
                     text_color=C["muted"], font=("Segoe UI", 11)).pack(pady=(0, 10))
        self.open_btn = ctk.CTkButton(
            self.drop_zone, text="Browse File",
            image=self._icon("archive", (20, 20)), compound="left",
            command=self.open_img, height=40, width=190, corner_radius=12,
            fg_color="#063F75",
            hover_color="#087DDB", border_width=1, border_color=C["cyan"],
            font=("Segoe UI", 13, "bold")
        )
        self.open_btn.pack(pady=(0, 10))

        self._section_title(self.side, "Engine", "settings")
        engine_row = ctk.CTkFrame(self.side, fg_color="transparent")
        engine_row.pack(fill="x", padx=12, pady=(0, 10))
        self.engine = ctk.CTkOptionMenu(
            engine_row, values=["TripoSR (AI full 3D)", "Depth Relief (CPU friendly)"],
            fg_color="#102744", button_color="#087DDB", button_hover_color="#099BFF",
            dropdown_fg_color=C["panel2"], text_color=C["text"], height=38,
            corner_radius=10, font=("Segoe UI", 12)
        )
        self.engine.pack(fill="x")
        self.bg = ctk.CTkCheckBox(
            self.side, text="Remove background", text_color=C["muted"],
            fg_color=C["blue2"], hover_color=C["blue"], border_color="#4A78B2"
        )
        self.bg.select()
        self.bg.pack(anchor="w", padx=18, pady=(0, 8))

        self._section_title(self.side, "Resolution", "resize")
        self.res = self.slider(self.side, "Mesh resolution", 128, 512, 256, 12)
        self.strength = self.slider(self.side, "Relief depth", 0.05, 1.0, 0.35, 0, fl=True)
        self.thick = self.slider(self.side, "Back thickness", 0.01, 0.3, 0.06, 0, fl=True)
        self.smooth = self.slider(self.side, "Depth smoothing", 0, 10, 3, 10)
        self.msmooth = self.slider(self.side, "Mesh smoothing", 0, 30, 5, 30)
        self.faces = self.slider(self.side, "Target faces (0 = keep)", 0, 200000, 50000, 40)
        self.size = self.slider(self.side, "Model size (meters)", 0.1, 10, 1.0, 0, fl=True)
        self.pivot = ctk.CTkCheckBox(
            self.side, text="Pivot at bottom center (Y-up)", text_color=C["muted"],
            fg_color=C["blue2"], hover_color=C["blue"], border_color="#4A78B2"
        )
        self.pivot.select()
        self.pivot.pack(anchor="w", padx=18, pady=(8, 12))

        self.go = ctk.CTkButton(
            self.side, text="▶   Generate 3D Model", command=self.generate,
            height=52, corner_radius=14, font=("Segoe UI", 16, "bold"),
            fg_color="#087DFF", hover_color="#1761E8",
            border_width=1, border_color="#52DFFF"
        )
        self.go.pack(fill="x", padx=14, pady=(10, 7))
        self.view = ctk.CTkButton(
            self.side, text="◉   Open 3D Viewer", command=self.open_view,
            state="disabled", height=38, corner_radius=11,
            fg_color=C["panel3"], hover_color="#173B66", border_width=1, border_color=C["line"]
        )
        self.view.pack(fill="x", padx=14, pady=4)
        self.exp = ctk.CTkButton(
            self.side, text="Export Model",
            image=self._icon("export", (19, 19)), compound="left",
            command=self.export_one, state="disabled", height=38, corner_radius=11,
            fg_color=C["panel3"], hover_color="#173B66", border_width=1, border_color=C["line"]
        )
        self.exp.pack(fill="x", padx=14, pady=4)
        self.expall = ctk.CTkButton(
            self.side, text="Export All Formats",
            image=self._icon("export", (19, 19)), compound="left",
            command=self.export_all, state="disabled", height=38, corner_radius=11,
            fg_color=C["panel3"], hover_color="#173B66", border_width=1, border_color=C["line"]
        )
        self.expall.pack(fill="x", padx=14, pady=(4, 16))

        # Central preview is intentionally unboxed and fills the entire middle column.
        center = ctk.CTkFrame(work, fg_color="#020813", corner_radius=18,
                              border_width=0)
        center.grid(row=0, column=1, sticky="nsew", padx=0)
        center.grid_rowconfigure(0, weight=1)
        center.grid_columnconfigure(0, weight=1)
        self.preview_area = ctk.CTkFrame(center, fg_color="#020813", corner_radius=18)
        self.preview_area.grid(row=0, column=0, sticky="nsew")
        self.preview_area.grid_rowconfigure(0, weight=1)
        self.preview_area.grid_columnconfigure(0, weight=1)
        self.preview_label = ctk.CTkLabel(
            self.preview_area,
            text="▧\n\nYour 3D workspace\n\nUpload an image to preview it here",
            text_color="#7898C7", font=("Segoe UI", 17), justify="center"
        )
        self.preview_label.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        self.preview_area.bind("<Configure>", self._resize_preview)
        self.preview_mode = ctk.CTkLabel(
            center, text="  READY  ", text_color=C["green"],
            fg_color="#071326", corner_radius=9,
            font=("Segoe UI", 10, "bold")
        )
        self.preview_mode.place(relx=0.02, rely=0.025, anchor="nw")
        self.file_label = ctk.CTkLabel(
            center, text="No image selected", text_color=C["muted"],
            fg_color="#071326", corner_radius=9, font=("Segoe UI", 10)
        )
        self.file_label.place(relx=0.5, rely=0.975, anchor="s")
        self.res_label = ctk.CTkLabel(center, text="Output: GLB",
                                      text_color=C["muted"], font=("Segoe UI", 10))
        self.res_label.place(relx=0.98, rely=0.975, anchor="se")

        # Right-side information card.
        self.info = ctk.CTkFrame(
            work, width=290, fg_color="#071326", corner_radius=24,
            border_width=1, border_color="#168EFF"
        )
        self.info.grid(row=0, column=2, sticky="nsew", padx=(10, 0))
        self.info.grid_propagate(False)
        self._section_title(self.info, "Model Info", "histogram")
        self.info_image = ctk.CTkLabel(
            self.info, text="3D\nMODEL", text_color="#7898C7",
            fg_color="#030B17", corner_radius=14, height=205,
            font=("Segoe UI", 20, "bold")
        )
        self.info_image.pack(fill="x", padx=14, pady=(4, 14))
        self.stat_vertices = self._stat_row(self.info, "Vertices", "—")
        self.stat_faces = self._stat_row(self.info, "Faces", "—")
        self.stat_size = self._stat_row(self.info, "File Size", "—")
        self.stat_extent = self._stat_row(self.info, "Dimensions", "—")
        ctk.CTkFrame(self.info, height=1, fg_color=C["line"]).pack(fill="x", padx=16, pady=14)
        self._section_title(self.info, "Export Formats", "export")
        formats = ctk.CTkFrame(self.info, fg_color="transparent")
        formats.pack(fill="x", padx=12, pady=(0, 12))
        for label in ("GLB", "GLTF", "OBJ", "PLY", "STL"):
            ctk.CTkLabel(
                formats, text=f"⬡\n{label}", text_color=C["muted"],
                fg_color=C["panel3"], corner_radius=10,
                font=("Segoe UI", 11, "bold"), width=76, height=58
            ).pack(side="left", padx=2, pady=3, expand=True)

    def _resize_preview(self, event=None):
        if self.img is None or not hasattr(self, "preview_label"):
            return
        try:
            width = max(240, self.preview_area.winfo_width() - 28)
            height = max(240, self.preview_area.winfo_height() - 28)
            self._preview_ref = self.show(self.preview_label, self.img, (width, height))
        except Exception:
            pass

    def _stat_row(self, parent, title, value):
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=18, pady=5)
        ctk.CTkLabel(row, text=title, text_color=C["muted"],
                     font=("Segoe UI", 12)).pack(side="left")
        value_label = ctk.CTkLabel(
            row, text=value, text_color=C["text"],
            font=("Segoe UI", 12, "bold")
        )
        value_label.pack(side="right")
        return value_label

    def _build_footer(self):
        footer = ctk.CTkFrame(
            self, fg_color="#050E1D", corner_radius=20,
            border_width=1, border_color="#123D70", height=62
        )
        footer.grid(row=2, column=0, sticky="ew", padx=16, pady=(0, 9))
        footer.grid_propagate(False)
        line = ctk.CTkFrame(footer, fg_color="transparent")
        line.pack(fill="both", expand=True, padx=18, pady=8)
        ctk.CTkLabel(
            line, text="♛  Kianersi Technologies   •   Create  •  Innovate  •  Transform",
            text_color=C["muted"], font=("Segoe UI", 12)
        ).pack(side="left", pady=4)
        self.status = ctk.CTkLabel(
            line, text="●  Ready to export your 3D model!",
            text_color=C["green"], font=("Segoe UI", 12, "bold")
        )
        self.status.pack(side="right", padx=10, pady=4)
        self.bar = ctk.CTkProgressBar(
            self, mode="indeterminate", height=4,
            progress_color=C["cyan"], fg_color="#10213A"
        )
        self.bar.grid(row=3, column=0, sticky="ew", padx=28, pady=(0, 4))
        self.logbox = ctk.CTkTextbox(
            self, width=1, height=1, fg_color=C["bg"], text_color=C["bg"],
            border_width=0, font=("Consolas", 1)
        )
        # Keep the processing log available to the existing worker callbacks without
        # taking visual space away from the reference-matched footer.
        self.logbox.place(x=-10000, y=-10000)
        self.logbox.insert("end", "Kianersi 3D Studio initialized. Select an image to begin.\n")

    def slider(self, parent, text, lo, hi, val, steps, fl=False):
        ctk.CTkLabel(
            parent, text=text, text_color=C["muted"],
            font=("Segoe UI", 11)
        ).pack(anchor="w", padx=18, pady=(7, 0))
        s = ctk.CTkSlider(
            parent, from_=lo, to=hi, number_of_steps=steps or 100,
            progress_color=C["blue"], button_color=C["cyan"],
            button_hover_color="#8BEAFF"
        )
        s.set(val)
        s.pack(fill="x", padx=18, pady=(0, 1))
        lab = ctk.CTkLabel(parent, text="", text_color=C["cyan"],
                           font=("Segoe UI", 10, "bold"))
        lab.pack(anchor="e", padx=18)
        upd = lambda v: lab.configure(text=f"{v:.2f}" if fl else f"{int(v):,}")
        s.configure(command=upd)
        upd(val)
        return s

    def log(self, t):
        def _write():
            self.logbox.insert("end", t + "\n")
            self.logbox.see("end")
        self.after(0, _write)

    def show(self, label, im, max_size=(1100, 900)):
        im = im.copy()
        im.thumbnail(max_size, Image.Resampling.LANCZOS)
        ci = ctk.CTkImage(light_image=im, dark_image=im, size=im.size)
        label.configure(image=ci, text="")
        label.image = ci
        return ci

    def open_img(self):
        p = filedialog.askopenfilename(
            filetypes=[("Images", "*.png *.jpg *.jpeg *.webp *.bmp")]
        )
        if p:
            try:
                self.img = Image.open(p).convert("RGB")
                # Main preview occupies the complete center column, top to bottom.
                self._resize_preview()
                self._info_ref = self.show(self.info_image, self.img, (260, 205))
                self.file_label.configure(
                    text=f"{os.path.basename(p)}  •  {self.img.width} × {self.img.height}"
                )
                
            except Exception as e:
                messagebox.showerror("Image error", str(e))

    def generate(self):
        if self.img is None:
            return messagebox.showinfo("Image", "Open an image first.")
        self.go.configure(state="disabled", text="⏳  Generating 3D Model...")
        self.preview_mode.configure(text="  PROCESSING  ", text_color=C["cyan"])
        self.status.configure(text="●  Processing image...", text_color=C["cyan"])
        self.bar.start()
        threading.Thread(target=self._work, daemon=True).start()

    def _work(self):
        try:
            ai = self.engine.get().startswith("Tripo")
            res, bg = int(self.res.get()), bool(self.bg.get())
            if ai:
                mesh, prev = run_triposr(self.img, res, bg, self.log)
            else:
                mesh, prev = run_relief(
                    self.img, res, bg, self.strength.get(), self.thick.get(),
                    int(self.smooth.get()), self.log
                )
            mesh = postprocess(
                mesh, self.size.get(), int(self.msmooth.get()),
                int(self.faces.get()), bool(self.pivot.get()), self.log
            )
            self.mesh = mesh
            mesh.export(self.tmp)
            file_size = os.path.getsize(self.tmp) / (1024 * 1024)
            extents = np.round(mesh.extents, 3)
            self.log(
                f"Done: {len(mesh.vertices):,} verts, {len(mesh.faces):,} faces, "
                f"watertight={mesh.is_watertight}, size={extents} m"
            )
            def _success():
                self.stat_vertices.configure(text=f"{len(mesh.vertices):,}")
                self.stat_faces.configure(text=f"{len(mesh.faces):,}")
                self.stat_size.configure(text=f"{file_size:.1f} MB")
                self.stat_extent.configure(text=" × ".join(map(str, extents)))
                if self.img is not None:
                    self._resize_preview()
                    self._info_ref = self.show(self.info_image, self.img, (260, 205))
                for b in (self.view, self.exp, self.expall):
                    b.configure(state="normal")
                self.preview_mode.configure(text="  MODEL READY  ", text_color=C["green"])
                self.status.configure(text="●  Ready to export your 3D model", text_color=C["green"])
            self.after(0, _success)
        except ImportError as e:
            self.log(f"Missing package: {e}\nSee install notes at the top of the file.")
            self.after(0, lambda: self.status.configure(
                text="●  Missing dependency", text_color="#FFB454"
            ))
        except Exception:
            self.log(traceback.format_exc())
            self.after(0, lambda: self.status.configure(
                text="●  Generation failed - see log", text_color="#FF7777"
            ))
        finally:
            self.after(0, self._finish_generation)

    def _finish_generation(self):
        self.bar.stop()
        self.go.configure(state="normal", text="▶   Generate 3D Model")

    def open_view(self):
        if self.mesh is not None and os.path.isfile(self.tmp):
            subprocess.Popen([sys.executable, os.path.abspath(__file__), "--view", self.tmp])

    def export_one(self):
        if self.mesh is None:
            return
        p = filedialog.asksaveasfilename(
            defaultextension=".glb",
            filetypes=[
                ("GLB (recommended)", "*.glb"), ("glTF", "*.gltf"),
                ("OBJ", "*.obj"), ("PLY", "*.ply"), ("STL", "*.stl")
            ]
        )
        if p:
            export_mesh(self.mesh, p)
            self.log(f"Exported {p}")
            self.status.configure(text="●  Model exported successfully", text_color=C["green"])

    def export_all(self):
        if self.mesh is None:
            return
        d = filedialog.askdirectory()
        if d:
            for ext in ("glb", "gltf", "obj", "ply", "stl"):
                export_mesh(self.mesh, os.path.join(d, f"model.{ext}"))
            self.log(f"Exported all formats to {d}")
            self.status.configure(text="●  All formats exported", text_color=C["green"])


if __name__ == "__main__":
    from PySide6.QtWidgets import QApplication

    qt_app = QApplication(sys.argv)

    splash = SplashScreen()

    def open_main_app():
        app = App()
        app.mainloop()
        qt_app.quit()

    splash.finished.connect(open_main_app)
    splash.start()

    qt_app.exec()