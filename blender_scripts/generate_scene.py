"""
Procedural urban scene generator for delivery-drone landing-zone detection.
Runs inside Blender. Produces drone-approach-view images with YOLO-format labels.

Usage (from a terminal, NOT inside Blender's UI):
    blender --background --python blender_scripts/generate_scene.py -- --count 20 --out data/synthetic

Arguments after -- are passed to this script.

What this script does per iteration:
  1. Clears the Blender scene.
  2. Builds a ground plane (street level).
  3. Places procedural buildings (rectangular blocks) with flat rooftops at random positions.
  4. On each rooftop, places rooftop clutter (water tanks, AC units, satellite dishes, laundry racks).
  5. Computes safe landing-zone bounding boxes on rooftops that have enough clear space.
  6. Places street-level clutter (trees, vehicles).
  7. Randomizes drone camera altitude/tilt, sun angle, sun strength.
  8. Renders a PNG.
  9. Writes a .txt label file in YOLO format.

Classes:
  0 = safe_landing_zone (clear rooftop area >= min_clear_radius_m)
  1 = obstacle         (water tank, AC unit, satellite dish, laundry, tree, vehicle)

Author: vvvvvivekkk (drone-map project)
"""

import bpy           # Blender's Python API - only available inside Blender
import mathutils     # Vectors, matrices
import random
import math
import os
import sys
import argparse
import yaml

# -------------------------------------------------------------------
# Argument parsing - Blender passes args after "--" to the script
# -------------------------------------------------------------------
def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="Generate urban drone-view scenes")
    parser.add_argument("--count", type=int, default=10, help="Number of images to generate")
    parser.add_argument("--out", type=str, default="data/synthetic", help="Output directory")
    parser.add_argument("--config", type=str, default="config/scene_config.yaml", help="Scene config YAML")
    parser.add_argument("--start_idx", type=int, default=0, help="Starting index for filenames")
    return parser.parse_args(argv)


def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


# -------------------------------------------------------------------
# Reset the Blender scene - delete everything
# -------------------------------------------------------------------
def clear_scene():
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    for block in bpy.data.meshes:
        if block.users == 0:
            bpy.data.meshes.remove(block)
    for block in bpy.data.materials:
        if block.users == 0:
            bpy.data.materials.remove(block)


# -------------------------------------------------------------------
# Create a simple PBR-like material from an RGB color
# -------------------------------------------------------------------
def make_material(name, rgb, roughness=0.8):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (rgb[0], rgb[1], rgb[2], 1.0)
        bsdf.inputs["Roughness"].default_value = roughness
    return mat


# -------------------------------------------------------------------
# Place a box of given dimensions at (x, y) with base on z=0
# Returns the created object and its roof-top center (x, y, z_top).
# -------------------------------------------------------------------
def place_box(x, y, width_m, depth_m, height_m, material):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(x, y, height_m / 2.0))
    obj = bpy.context.active_object
    obj.scale = (width_m / 2.0, depth_m / 2.0, height_m / 2.0)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    obj.data.materials.append(material)
    return obj, (x, y, height_m)


# -------------------------------------------------------------------
# Try to place N non-overlapping buildings on the ground plane.
# Returns a list of dicts describing each building's footprint and roof.
# -------------------------------------------------------------------
def place_buildings(cfg):
    area_size = cfg["area"]["size_meters"]
    n_target = random.randint(cfg["buildings"]["count_min"], cfg["buildings"]["count_max"])
    gap = cfg["buildings"]["min_gap_m"]

    placed = []
    attempts = 0
    while len(placed) < n_target and attempts < 500:
        attempts += 1
        w = random.uniform(cfg["buildings"]["footprint_m_min"], cfg["buildings"]["footprint_m_max"])
        d = random.uniform(cfg["buildings"]["footprint_m_min"], cfg["buildings"]["footprint_m_max"])
        h = random.uniform(cfg["buildings"]["height_m_min"], cfg["buildings"]["height_m_max"])
        x = random.uniform(-area_size / 2 + w / 2 + 1, area_size / 2 - w / 2 - 1)
        y = random.uniform(-area_size / 2 + d / 2 + 1, area_size / 2 - d / 2 - 1)

        # Check overlap against existing buildings (with minimum gap)
        overlap = False
        for b in placed:
            if (abs(x - b["x"]) < (w + b["w"]) / 2 + gap and
                abs(y - b["y"]) < (d + b["d"]) / 2 + gap):
                overlap = True
                break
        if overlap:
            continue

        wall_color = random.choice(cfg["buildings"]["wall_color_rgb_options"])
        mat = make_material(f"Wall_{len(placed)}", wall_color)
        _, roof_center = place_box(x, y, w, d, h, mat)
        placed.append({
            "x": x, "y": y, "w": w, "d": d, "h": h,
            "roof": roof_center,  # (x, y, z_top)
            "obstacles_world": []  # list of (x, y, z, radius) for obstacles on this roof
        })
    return placed


# -------------------------------------------------------------------
# Place a cylinder-like obstacle (water tank) on a rooftop
# -------------------------------------------------------------------
def place_water_tank(roof_x, roof_y, roof_z, cfg):
    size_m = random.uniform(cfg["rooftop_obstacles"]["water_tank"]["size_cm_min"] / 100.0,
                            cfg["rooftop_obstacles"]["water_tank"]["size_cm_max"] / 100.0)
    bpy.ops.mesh.primitive_cylinder_add(
        radius=size_m / 2.0,
        depth=size_m,
        location=(roof_x, roof_y, roof_z + size_m / 2.0)
    )
    obj = bpy.context.active_object
    mat = make_material("WaterTank", cfg["rooftop_obstacles"]["water_tank"]["color_rgb"])
    obj.data.materials.append(mat)
    return (roof_x, roof_y, roof_z, size_m)


def place_ac_unit(roof_x, roof_y, roof_z, cfg):
    s = cfg["rooftop_obstacles"]["ac_unit"]["size_cm"] / 100.0
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(roof_x, roof_y, roof_z + s / 2.0))
    obj = bpy.context.active_object
    obj.scale = (s / 2.0, s / 2.0, s / 2.0)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    mat = make_material("ACUnit", cfg["rooftop_obstacles"]["ac_unit"]["color_rgb"])
    obj.data.materials.append(mat)
    return (roof_x, roof_y, roof_z, s)


def place_satellite_dish(roof_x, roof_y, roof_z, cfg):
    s = cfg["rooftop_obstacles"]["satellite_dish"]["size_cm"] / 100.0
    bpy.ops.mesh.primitive_uv_sphere_add(radius=s / 2.0, location=(roof_x, roof_y, roof_z + s / 2.0))
    obj = bpy.context.active_object
    mat = make_material("Dish", cfg["rooftop_obstacles"]["satellite_dish"]["color_rgb"])
    obj.data.materials.append(mat)
    return (roof_x, roof_y, roof_z, s)


def place_laundry_rack(roof_x, roof_y, roof_z, cfg):
    s = cfg["rooftop_obstacles"]["laundry_rack"]["size_cm"] / 100.0
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(roof_x, roof_y, roof_z + s / 2.0))
    obj = bpy.context.active_object
    obj.scale = (s / 2.0, s / 4.0, s / 2.0)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    mat = make_material("Laundry", cfg["rooftop_obstacles"]["laundry_rack"]["color_rgb"])
    obj.data.materials.append(mat)
    return (roof_x, roof_y, roof_z, s)


# -------------------------------------------------------------------
# Populate each building rooftop with obstacles. Updates building dict.
# -------------------------------------------------------------------
def populate_rooftops(buildings, cfg):
    for b in buildings:
        rx, ry, rz = b["roof"]
        half_w = b["w"] / 2.0 - 0.3
        half_d = b["d"] / 2.0 - 0.3

        # Water tank
        if random.random() < cfg["rooftop_obstacles"]["water_tank"]["probability_per_roof"]:
            ox = rx + random.uniform(-half_w, half_w)
            oy = ry + random.uniform(-half_d, half_d)
            b["obstacles_world"].append(place_water_tank(ox, oy, rz, cfg))

        # AC units (0-3)
        n_ac = random.randint(cfg["rooftop_obstacles"]["ac_unit"]["count_per_roof_min"],
                              cfg["rooftop_obstacles"]["ac_unit"]["count_per_roof_max"])
        for _ in range(n_ac):
            ox = rx + random.uniform(-half_w, half_w)
            oy = ry + random.uniform(-half_d, half_d)
            b["obstacles_world"].append(place_ac_unit(ox, oy, rz, cfg))

        # Satellite dish
        if random.random() < cfg["rooftop_obstacles"]["satellite_dish"]["probability_per_roof"]:
            ox = rx + random.uniform(-half_w, half_w)
            oy = ry + random.uniform(-half_d, half_d)
            b["obstacles_world"].append(place_satellite_dish(ox, oy, rz, cfg))

        # Laundry rack
        if random.random() < cfg["rooftop_obstacles"]["laundry_rack"]["probability_per_roof"]:
            ox = rx + random.uniform(-half_w, half_w)
            oy = ry + random.uniform(-half_d, half_d)
            b["obstacles_world"].append(place_laundry_rack(ox, oy, rz, cfg))


# -------------------------------------------------------------------
# For each rooftop, compute safe-landing bounding boxes.
# A safe spot = a region of the rooftop whose min-distance to any obstacle
# is at least min_clear_radius_m. We sample candidate centers on a grid.
# Returns a list of (x_world, y_world, z_world, radius_m).
# -------------------------------------------------------------------
def find_safe_landing_zones(buildings, cfg):
    r_min = cfg["landing_zone"]["min_clear_radius_m"]
    zones = []
    for b in buildings:
        rx, ry, rz = b["roof"]
        half_w = b["w"] / 2.0 - 0.3
        half_d = b["d"] / 2.0 - 0.3
        if half_w < r_min or half_d < r_min:
            continue  # Building too small
        step = r_min * 0.8
        x = -half_w + r_min
        while x <= half_w - r_min:
            y = -half_d + r_min
            while y <= half_d - r_min:
                wx = rx + x
                wy = ry + y
                # Check clearance from obstacles
                clear = True
                for ob in b["obstacles_world"]:
                    ox, oy, _, orad = ob
                    if (wx - ox) ** 2 + (wy - oy) ** 2 < (r_min + orad / 2.0) ** 2:
                        clear = False
                        break
                if clear:
                    zones.append((wx, wy, rz, r_min))
                y += step
            x += step
    return zones


# -------------------------------------------------------------------
# Place some street-level trees and vehicles.
# -------------------------------------------------------------------
def place_street_clutter(cfg, buildings):
    area_size = cfg["area"]["size_meters"]
    area_sqm = area_size * area_size
    street_obstacles_world = []

    # Trees
    tree_cfg = cfg["street_obstacles"]["tree"]
    tree_density = random.uniform(tree_cfg["density_per_sqm_min"], tree_cfg["density_per_sqm_max"])
    n_trees = int(tree_density * area_sqm)
    tree_mat = make_material("Tree", tree_cfg["color_rgb"])
    for _ in range(n_trees):
        x = random.uniform(-area_size / 2, area_size / 2)
        y = random.uniform(-area_size / 2, area_size / 2)
        # Skip if inside a building
        if any(abs(x - b["x"]) < b["w"] / 2 and abs(y - b["y"]) < b["d"] / 2 for b in buildings):
            continue
        h = random.uniform(tree_cfg["height_m_min"], tree_cfg["height_m_max"])
        bpy.ops.mesh.primitive_cone_add(radius1=1.5, radius2=0.1, depth=h, location=(x, y, h / 2.0))
        obj = bpy.context.active_object
        obj.data.materials.append(tree_mat)
        street_obstacles_world.append((x, y, 0.0, 2.5))

    # Vehicles
    v_cfg = cfg["street_obstacles"]["vehicle"]
    v_density = random.uniform(v_cfg["density_per_sqm_min"], v_cfg["density_per_sqm_max"])
    n_vehicles = int(v_density * area_sqm)
    for _ in range(n_vehicles):
        x = random.uniform(-area_size / 2, area_size / 2)
        y = random.uniform(-area_size / 2, area_size / 2)
        if any(abs(x - b["x"]) < b["w"] / 2 + 1 and abs(y - b["y"]) < b["d"] / 2 + 1 for b in buildings):
            continue
        color = random.choice(v_cfg["color_rgb_options"])
        mat = make_material("Vehicle", color)
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(x, y, 0.75))
        obj = bpy.context.active_object
        obj.scale = (2.0, 0.9, 0.75)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        obj.data.materials.append(mat)
        street_obstacles_world.append((x, y, 0.0, 1.5))
    return street_obstacles_world


# -------------------------------------------------------------------
# Ground plane
# -------------------------------------------------------------------
def add_ground(cfg):
    size = cfg["area"]["size_meters"]
    bpy.ops.mesh.primitive_plane_add(size=size * 1.2, location=(0, 0, 0))
    obj = bpy.context.active_object
    mat = make_material("Ground", cfg["area"]["ground_rgb"])
    obj.data.materials.append(mat)


# -------------------------------------------------------------------
# Sun light
# -------------------------------------------------------------------
def add_sun(cfg):
    elev = random.uniform(cfg["lighting"]["sun_elevation_deg_min"],
                          cfg["lighting"]["sun_elevation_deg_max"])
    azim = random.uniform(0, 360)
    strength = random.uniform(cfg["lighting"]["sun_strength_min"],
                              cfg["lighting"]["sun_strength_max"])
    bpy.ops.object.light_add(type='SUN', location=(0, 0, 30))
    sun = bpy.context.active_object
    sun.data.energy = strength
    sun.rotation_euler = (math.radians(90 - elev), 0, math.radians(azim))


# -------------------------------------------------------------------
# Drone camera - approach view (near-nadir with small tilt)
# Returns altitude for projection math.
# -------------------------------------------------------------------
def add_camera(cfg):
    altitude = random.uniform(cfg["camera"]["altitude_m_min"],
                              cfg["camera"]["altitude_m_max"])
    tilt_deg = random.uniform(cfg["camera"]["tilt_deg_min"],
                              cfg["camera"]["tilt_deg_max"])
    # Random small horizontal offset so the scene isn't perfectly centered
    off_x = random.uniform(-5, 5)
    off_y = random.uniform(-5, 5)
    bpy.ops.object.camera_add(location=(off_x, off_y, altitude))
    cam = bpy.context.active_object
    # Blender cameras look along -Z by default when rotation is (0,0,0)
    cam.rotation_euler = (math.radians(tilt_deg), 0, 0)
    cam.data.angle = math.radians(cfg["camera"]["fov_degrees"])
    bpy.context.scene.camera = cam
    return altitude, off_x, off_y, tilt_deg


# -------------------------------------------------------------------
# Project a world-space point (wx, wy, wz) into image pixel coords
# using Blender's built-in world_to_camera_view.
# Returns (u_norm, v_norm) in [0,1] or None if outside the frame.
# -------------------------------------------------------------------
def world_to_image(scene, cam, world_point):
    from bpy_extras.object_utils import world_to_camera_view
    co = mathutils.Vector(world_point)
    ndc = world_to_camera_view(scene, cam, co)
    # ndc: (x, y, depth_in_front_of_camera)
    if ndc.z < 0:
        return None  # Behind camera
    if not (0.0 <= ndc.x <= 1.0 and 0.0 <= ndc.y <= 1.0):
        return None  # Outside frame
    # Blender's y is bottom-up; YOLO wants top-down y
    return (ndc.x, 1.0 - ndc.y)


# -------------------------------------------------------------------
# Convert a world-space object (center + radius in meters) into a
# YOLO bounding box by projecting four corners.
# Returns (cls, xc, yc, w, h) in normalized [0,1] or None if offscreen.
# -------------------------------------------------------------------
def world_sphere_to_bbox(scene, cam, cls, world_center, radius_m):
    cx, cy, cz = world_center
    corners_world = [
        (cx - radius_m, cy - radius_m, cz),
        (cx + radius_m, cy - radius_m, cz),
        (cx - radius_m, cy + radius_m, cz),
        (cx + radius_m, cy + radius_m, cz),
        (cx, cy, cz),
    ]
    projected = [world_to_image(scene, cam, c) for c in corners_world]
    valid = [p for p in projected if p is not None]
    if len(valid) < 2:
        return None
    xs = [p[0] for p in valid]
    ys = [p[1] for p in valid]
    x_min, x_max = max(0.0, min(xs)), min(1.0, max(xs))
    y_min, y_max = max(0.0, min(ys)), min(1.0, max(ys))
    xc = (x_min + x_max) / 2.0
    yc = (y_min + y_max) / 2.0
    w = x_max - x_min
    h = y_max - y_min
    if w <= 0.001 or h <= 0.001:
        return None
    return (cls, xc, yc, w, h)


# -------------------------------------------------------------------
# Render settings
# -------------------------------------------------------------------
def setup_render(cfg, out_path):
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = cfg["render"]["samples"]
    scene.render.resolution_x = cfg["camera"]["image_width"]
    scene.render.resolution_y = cfg["camera"]["image_height"]
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.filepath = out_path

    # GPU rendering: OptiX (RT cores on RTX cards) > CUDA > HIP/Metal > CPU.
    backend = _pick_best_compute()
    scene.cycles.device = 'GPU' if backend != 'NONE' else 'CPU'
    print(f"[drone-map] Cycles compute backend: {backend}")
    # Fewer samples + denoiser = same look, much faster on GPU.
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.05
    scene.cycles.use_denoising = True
    if backend == 'OPTIX':
        try:
            scene.cycles.denoiser = 'OPTIX'
        except TypeError:
            pass


def _pick_best_compute() -> str:
    """Enable every GPU of the best available backend; return its name."""
    prefs = bpy.context.preferences.addons['cycles'].preferences
    for backend in ('OPTIX', 'CUDA', 'HIP', 'METAL', 'ONEAPI'):
        try:
            prefs.compute_device_type = backend
        except TypeError:
            continue  # backend not compiled into this Blender build
        try:
            prefs.get_devices()
        except Exception:
            prefs.refresh_devices()
        gpus = [d for d in prefs.devices if d.type == backend]
        if gpus:
            for d in prefs.devices:
                d.use = d.type == backend
            return backend
    return 'NONE'


# -------------------------------------------------------------------
# Main loop
# -------------------------------------------------------------------
def main():
    args = parse_args()
    cfg = load_config(args.config)

    img_dir = os.path.join(args.out, "images")
    lbl_dir = os.path.join(args.out, "labels")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)

    print(f"[drone-map] Generating {args.count} urban scenes -> {args.out}")

    for idx in range(args.start_idx, args.start_idx + args.count):
        clear_scene()
        add_ground(cfg)
        buildings = place_buildings(cfg)
        populate_rooftops(buildings, cfg)
        safe_zones = find_safe_landing_zones(buildings, cfg)
        street_obstacles = place_street_clutter(cfg, buildings)
        add_sun(cfg)
        altitude, off_x, off_y, tilt = add_camera(cfg)

        # Render
        out_name = f"urban_{idx:06d}"
        img_path = os.path.join(img_dir, out_name + ".png")
        setup_render(cfg, img_path)
        bpy.ops.render.render(write_still=True)

        # Write YOLO labels - project all objects to image coords
        scene = bpy.context.scene
        cam = scene.camera
        lines = []

        # Safe landing zones (class 0)
        for sz in safe_zones:
            bbox = world_sphere_to_bbox(scene, cam, 0, (sz[0], sz[1], sz[2]), sz[3])
            if bbox is not None:
                lines.append(bbox)

        # Rooftop obstacles (class 1)
        for b in buildings:
            for ob in b["obstacles_world"]:
                ox, oy, oz, orad = ob
                # Lift center slightly for projection
                bbox = world_sphere_to_bbox(scene, cam, 1, (ox, oy, oz + orad / 2), orad / 2)
                if bbox is not None:
                    lines.append(bbox)

        # Street obstacles (class 1)
        for ob in street_obstacles:
            ox, oy, oz, orad = ob
            bbox = world_sphere_to_bbox(scene, cam, 1, (ox, oy, oz + orad / 2), orad / 2)
            if bbox is not None:
                lines.append(bbox)

        lbl_path = os.path.join(lbl_dir, out_name + ".txt")
        with open(lbl_path, "w") as f:
            for (cls, xc, yc, w, h) in lines:
                f.write(f"{cls} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")

        print(f"[drone-map] {idx + 1}/{args.start_idx + args.count}: {out_name}.png "
              f"(alt={altitude:.1f}m tilt={tilt:.1f}d buildings={len(buildings)} "
              f"safe={len(safe_zones)} street_obs={len(street_obstacles)})")

    print(f"[drone-map] Done. Images in {img_dir}, labels in {lbl_dir}")


if __name__ == "__main__":
    main()
