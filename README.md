# Kianersi 3D Studio

**Turn Your Images Into 3D Reality** — A desktop 2D-to-3D creation studio built with **CustomTkinter** and **PySide6**, combining AI full-3D reconstruction (**TripoSR**) and depth-based relief generation (**Depth Anything V2**) with interactive previewing and multi-format mesh export.

Developed by **Amin Kianersi** under **Kianersi Technologies**.

---

## Overview

**Kianersi 3D Studio** brings 2D-to-3D asset generation and mesh post-processing into a focused dark-mode desktop workspace. Whether you want full 3D object generation from a single image or a fast CPU-friendly depth relief model, you can fine-tune geometry parameters, inspect your result in a 3D viewer, and export production-ready files in multiple formats.

---

## Key Features

- **Dual 3D Generation Engines**
  - **TripoSR (AI full 3D):** Generates full 3D meshes from a single input image with configurable marching cubes resolution and optional background removal (`rembg`).
  - **Depth Relief (CPU friendly):** Estimates monocular depth using **Depth Anything V2** (`Depth-Anything-V2-Small-hf`) to construct closed solid relief meshes with customizable relief depth, back thickness, and depth smoothing.
- **Mesh Post-Processing & Controls**
  - Adjust mesh resolution, depth smoothing, Taubin mesh smoothing iterations, target face decimation, physical scale (in meters), and bottom-center Y-up pivot alignment.
- **Preview, 3D Viewer & Multi-Format Export**
  - Live image and model metadata inspection (vertices, faces, file size, and dimensions).
  - Launch an external 3D mesh viewer window.
  - Export single files or batch-export all supported formats at once: **GLB**, **glTF**, **OBJ**, **PLY**, and **STL**.
- **Branded Desktop Experience**
  - Animated frameless **Splash Screen** (`splash_screen.py`) and a dedicated **About** window showcasing the application and developer profile.

---

## Project Structure

```text
.
├── image_to_3d_studio.py       # Main CustomTkinter application, 3D engines, post-processing & export
├── splash_screen.py            # PySide6 animated splash screen
├── banner/
│   └── Kianersi 3D Studio Banner.png
└── assets/                     # UI icons used across the studio interface
```

---

## Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/AminKianersi/kianersi-3d-studio.git
cd kianersi-3d-studio
```

### 2. Install Dependencies
Install the required Python packages (such as `customtkinter`, `pyside6`, `pillow`, `numpy`, `trimesh`, `rembg`, `torch`, `transformers`, and `TripoSR` dependencies). For GPU acceleration with TripoSR, make sure a compatible PyTorch CUDA or MPS environment is configured.

### 3. Run the Application
```bash
python image_to_3d_studio.py
```

*(Note: On first run, model weights such as TripoSR or Depth Anything V2 may be downloaded automatically depending on the selected engine.)*

---

## Developer & Brand

- **Creator:** Amin Kianersi
- **Organization:** Kianersi Technologies
- **Tagline:** *Create. Innovate. Transform.*
