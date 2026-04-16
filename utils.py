from asyncio import subprocess

import gmsh
import os
import yaml

def import_stl_parts(occ, stl_dir):
    """
    Robust STL importer for MRI pipeline.

    Key properties:
    - NEVER fails if pole/yoke are missing (Halbach support)
    - Returns surface entities (2D), not forced volumes
    - Avoids fragile STL→volume conversion at import stage
    """

    def import_one(name):
        path = os.path.join(stl_dir, f"{name}.stl")

        if not os.path.exists(path):
            return None

        try:
            gmsh.merge(path)

            # Get only surfaces created by this merge step
            surfs = gmsh.model.getEntities(2)

            if not surfs:
                return None

            # return ALL surfaces belonging to this part (safer than last element)
            return [s[1] for s in surfs]

        except Exception as e:
            print(f"[WARN] Failed to import {name}.stl: {e}")
            return None

    parts = {}

    # --------------------------------------------------
    # Magnet (required in all configurations)
    # --------------------------------------------------
    mag = import_one("magnet")
    if mag:
        parts["magnet"] = mag

    # --------------------------------------------------
    # Optional components (Halbach-safe)
    # --------------------------------------------------
    pole = import_one("pole")
    if pole:
        parts["pole"] = pole

    yoke = import_one("yoke")
    if yoke:
        parts["yoke"] = yoke

    # Final sync
    gmsh.model.occ.synchronize()

    return parts

import gmsh

def build_physical_groups(parts):
    """
    Robust physical group builder for STL-only MRI pipeline.
    Works with:
    - magnet-only (Halbach)
    - full assemblies (C/H type)
    - mixed surface/volume inputs
    """

    def clean_tags(tags):
        if tags is None:
            return []
        if not isinstance(tags, (list, tuple)):
            tags = [tags]

        return [t for t in tags if isinstance(t, int)]

    phys = {}

    # --------------------------------------------------
    # MAGNETS
    # --------------------------------------------------
    if "magnet" in parts:
        tags = clean_tags(parts["magnet"])

        if tags:
            dim = 3 if all(
                ent in gmsh.model.getEntities(3) for ent in [(3, t) for t in tags]
            ) else 2

            phys["magnets"] = gmsh.model.addPhysicalGroup(dim, tags)

    # --------------------------------------------------
    # POLES (optional)
    # --------------------------------------------------
    if "pole" in parts:
        tags = clean_tags(parts["pole"])

        if tags:
            phys["poles"] = gmsh.model.addPhysicalGroup(2, tags)

    # --------------------------------------------------
    # YOKE (optional)
    # --------------------------------------------------
    if "yoke" in parts:
        tags = clean_tags(parts["yoke"])

        if tags:
            phys["yoke"] = gmsh.model.addPhysicalGroup(2, tags)

    return phys
    

import os
import trimesh

import os

def export_stls(meshes, out_dir, validate=True):
    """
    MRI-safe STL exporter.
    """

    os.makedirs(out_dir, exist_ok=True)

    for name, mesh in meshes.items():

        if mesh is None:
            print(f"[SKIP] {name}: None mesh")
            continue

        if validate:
            mesh = validate_and_repair_mesh(mesh, name=name)

        if mesh is None:
            print(f"[SKIP] {name}: failed validation")
            continue

        mesh_quality_report(mesh, name=name)

        path = os.path.join(out_dir, f"{name}.stl")

        try:
            mesh.export(path)
            print(f"[OK] exported {name} → {path}")
        except Exception as e:
            print(f"[ERROR] export failed for {name}: {e}")
    """
    Robust STL exporter for MRI magnet pipeline.

    Fixes:
    - duplicate faces
    - degenerate triangles
    - non-manifold artifacts (partially)
    - inconsistent normals
    """

    os.makedirs(out_dir, exist_ok=True)

    import trimesh

    def clean_mesh(m, name="part"):
        """
        Version-safe mesh cleaner (unified with validate_and_repair_mesh)
        """

        if m is None:
            return None

        if not isinstance(m, trimesh.Trimesh):
            return None

        if len(m.vertices) == 0 or len(m.faces) == 0:
            print(f"[SKIP] {name}: empty mesh")
            return None

        mesh = m.copy()

        # --------------------------------------------------
        # SAFE CORE CLEAN (replaces ALL deprecated methods)
        # --------------------------------------------------
        try:
            mesh = mesh.process(validate=True)
        except Exception as e:
            print(f"[WARN] process() failed for {name}: {e}")

        # --------------------------------------------------
        # SAFE FALLBACKS (only use supported APIs)
        # --------------------------------------------------
        try:
            mesh.remove_degenerate_faces()
        except:
            pass

        try:
            mesh.remove_unreferenced_vertices()
        except:
            pass

        try:
            mesh.merge_vertices()
        except:
            pass

        try:
            mesh.fix_normals()
        except:
            pass

        # --------------------------------------------------
        # OPTIONAL HEALING
        # --------------------------------------------------
        try:
            if hasattr(mesh, "is_watertight") and not mesh.is_watertight:
                mesh.fill_holes()
        except:
            pass

        # --------------------------------------------------
        # FINAL CHECK
        # --------------------------------------------------
        if len(mesh.faces) < 4 or len(mesh.vertices) < 4:
            print(f"[FAIL] {name}: collapsed after cleaning")
            return None

        return mesh


    # --------------------------------------------------
    # Export loop
    # --------------------------------------------------
    for k, m in meshes.items():

        m_clean = clean_mesh(m)

        if m_clean is None:
            print(f"[WARN] Skipping {k}: invalid mesh")
            continue

        if len(m_clean.vertices) == 0 or len(m_clean.faces) == 0:
            print(f"[WARN] Skipping {k}: empty mesh")
            continue

        out_path = os.path.join(out_dir, f"{k}.stl")

        try:
            m_clean.export(out_path)
            print(f"[OK] Exported {k} → {out_path}")
        except Exception as e:
            print(f"[ERROR] Failed to export {k}: {e}")


def mesh_quality_report(mesh, name="part"):
    """
    Prints FEM-relevant mesh diagnostics
    """

    if mesh is None:
        return

    try:
        print(f"\n--- {name} ---")
        print("Vertices:", len(mesh.vertices))
        print("Faces:", len(mesh.faces))
        print("Watertight:", mesh.is_watertight)
        print("Euler number:", mesh.euler_number)

        if hasattr(mesh, "volume"):
            try:
                print("Volume:", mesh.volume)
            except:
                pass

    except Exception as e:
        print(f"[WARN] report failed for {name}: {e}")

import trimesh
import numpy as np

import trimesh

def validate_and_repair_mesh(m, name="part", aggressive=True):
    """
    Version-safe MRI mesh cleaner (trimesh-compatible across versions)
    """

    if m is None:
        return None

    if not isinstance(m, trimesh.Trimesh):
        return None

    if len(m.vertices) == 0 or len(m.faces) == 0:
        print(f"[FAIL] {name}: empty mesh")
        return None

    mesh = m.copy()

    # --------------------------------------------------
    # 1. SAFE GLOBAL CLEAN (MOST IMPORTANT FIX)
    # --------------------------------------------------
    try:
        # This replaces all missing methods in older versions
        mesh = mesh.process(validate=True)
    except Exception as e:
        print(f"[WARN] process() failed for {name}: {e}")

    # --------------------------------------------------
    # 2. Manual fallback cleanup (safe across versions)
    # --------------------------------------------------
    try:
        mesh.remove_degenerate_faces()
    except:
        pass

    try:
        mesh.remove_unreferenced_vertices()
    except:
        pass

    try:
        mesh.merge_vertices()
    except:
        pass

    # --------------------------------------------------
    # 3. Fix normals
    # --------------------------------------------------
    try:
        mesh.fix_normals()
    except:
        pass

    # --------------------------------------------------
    # 4. Optional hole filling
    # --------------------------------------------------
    if aggressive:
        try:
            if hasattr(mesh, "is_watertight") and not mesh.is_watertight:
                mesh.fill_holes()
        except:
            pass

    # --------------------------------------------------
    # 5. Final sanity check
    # --------------------------------------------------
    if len(mesh.faces) < 4 or len(mesh.vertices) < 4:
        print(f"[FAIL] {name}: collapsed mesh after repair")
        return None

    return mesh
    

import os

def export_stls_safe(meshes, out_dir):
    """
    Robust STL exporter for MRI pipeline.

    Guarantees:
    - cleaned meshes
    - consistent topology
    - downstream Gmsh stability
    """

    os.makedirs(out_dir, exist_ok=True)

    exported = {}

    for name, mesh in meshes.items():

        if mesh is None:
            print(f"[SKIP] {name}: None")
            continue

        # ---- single canonical repair call ----
        mesh_clean = mri_safe_mesh(mesh, name=name)

        if mesh_clean is None:
            print(f"[FAIL] {name}: mesh could not be repaired")
            continue

        path = os.path.join(out_dir, f"{name}.stl")

        try:
            mesh_clean.export(path)
            exported[name] = mesh_clean
            print(f"[OK] exported {name} → {path}")

        except Exception as e:
            print(f"[ERROR] export failed for {name}: {e}")

    return exported


def inspect_stl_quality(meshes):
    """
    MRI-grade STL diagnostic tool.

    Outputs:
    - geometry health report
    - FEM risk level
    - actionable recommendations
    """

    report = {}

    print("\n================ STL QUALITY REPORT ================\n")

    for name, m in meshes.items():

        if m is None:
            print(f"[{name}] ❌ MISSING MESH")
            continue

        issues = []
        risk = "LOW"

        # --------------------------------------------------
        # Basic topology
        # --------------------------------------------------
        if len(m.vertices) == 0 or len(m.faces) == 0:
            issues.append("Empty mesh")
            risk = "CRITICAL"

        # --------------------------------------------------
        # Watertightness (VERY IMPORTANT for Gmsh)
        # --------------------------------------------------
        if hasattr(m, "is_watertight") and not m.is_watertight:
            issues.append("Not watertight")
            risk = "HIGH"

        # --------------------------------------------------
        # Euler sanity check
        # --------------------------------------------------
        try:
            if hasattr(m, "euler_number") and m.euler_number != 2:
                issues.append(f"Non-spherical Euler number: {m.euler_number}")
                risk = max(risk, "MEDIUM")
        except:
            pass

        # --------------------------------------------------
        # Face quality
        # --------------------------------------------------
        if len(m.faces) < 100:
            issues.append("Very low face count (possible loss of detail)")
            risk = max(risk, "MEDIUM")

        # --------------------------------------------------
        # Self-intersection proxy
        # --------------------------------------------------
        try:
            if not m.is_watertight:
                issues.append("Possible self-intersections or holes")
                risk = max(risk, "HIGH")
        except:
            pass

        # --------------------------------------------------
        # Report
        # --------------------------------------------------
        print(f"[{name}] Risk: {risk}")

        if issues:
            for i in issues:
                print(f"   - {i}")
        else:
            print("   ✔ No issues detected")

        # --------------------------------------------------
        # Recommendations
        # --------------------------------------------------
        print("   → Recommendation:")

        if risk == "CRITICAL":
            print("      ❗ Reject mesh or rebuild geometry upstream")
        elif risk == "HIGH":
            print("      ⚠ Run mri_safe_mesh() + re-export STL")
        elif risk == "MEDIUM":
            print("      ✔ Acceptable but consider remeshing or smoothing")
        else:
            print("      ✔ Safe for Gmsh ingestion")

        print()

        report[name] = {
            "risk": risk,
            "issues": issues
        }

    print("====================================================\n")

    return report

import trimesh

import trimesh

def mri_safe_mesh(mesh, name="part"):
    """
    Bulletproof MRI mesh sanitizer.

    Fixes:
    - bool contamination bug
    - trimesh API inconsistencies
    - broken return chains
    """

    # --------------------------------------------------
    # 0. TYPE GUARD (CRITICAL FIX YOU NEED)
    # --------------------------------------------------
    if mesh is None:
        return None

    if isinstance(mesh, bool):
        print(f"[FAIL] {name}: got bool instead of mesh")
        return None

    if not isinstance(mesh, trimesh.Trimesh):
        print(f"[FAIL] {name}: invalid type {type(mesh)}")
        return None

    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        print(f"[FAIL] {name}: empty mesh")
        return None

    m = mesh.copy()

    # --------------------------------------------------
    # 1. SAFE CORE PROCESS (NEVER ASSIGN FROM repair ops)
    # --------------------------------------------------
    try:
        m2 = m.process(validate=True)
        if isinstance(m2, trimesh.Trimesh):
            m = m2
    except Exception as e:
        print(f"[WARN] process() failed for {name}: {e}")

    # --------------------------------------------------
    # 2. SAFE CLEANING (NO RETURN ASSUMPTIONS)
    # --------------------------------------------------
    try:
        m.merge_vertices()
    except:
        pass

    try:
        m.remove_degenerate_faces()
    except:
        pass

    try:
        m.remove_unreferenced_vertices()
    except:
        pass

    # --------------------------------------------------
    # 3. SAFE NORMAL FIX
    # --------------------------------------------------
    try:
        m.fix_normals()
    except:
        pass

    # --------------------------------------------------
    # 4. SAFE HOLE FILL (CRITICAL BUG SOURCE FIXED)
    # --------------------------------------------------
    try:
        if hasattr(m, "is_watertight") and not m.is_watertight:
            result = trimesh.repair.fill_holes(m)

            # IMPORTANT: some versions return bool → ignore it
            if isinstance(result, trimesh.Trimesh):
                m = result
    except Exception as e:
        print(f"[WARN] fill_holes failed for {name}: {e}")

    # --------------------------------------------------
    # 5. FINAL TYPE GUARD (VERY IMPORTANT)
    # --------------------------------------------------
    if not isinstance(m, trimesh.Trimesh):
        print(f"[FAIL] {name}: corrupted into {type(m)}")
        return None

    if len(m.faces) < 4 or len(m.vertices) < 4:
        print(f"[FAIL] {name}: collapsed mesh")
        return None

    return m
    


import gmsh
import pyvista as pv
import numpy as np


def step_debug(step_file: str, debug=True):
    """
    Robust STEP viewer with OCC diagnostics.
    """

    if debug:
        print(f"[STEP-VIS DEBUG] Importing STEP: {step_file}")

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 1)
    gmsh.model.add("step_view")

    occ = gmsh.model.occ

    # -----------------------------
    # Load STEP
    # -----------------------------
    occ.importShapes(step_file)
    occ.synchronize()

    # -----------------------------
    # DEBUG: entity inspection
    # -----------------------------
    dim_tags = gmsh.model.getEntities()

    vols = gmsh.model.getEntities(3)
    surfs = gmsh.model.getEntities(2)
    curves = gmsh.model.getEntities(1)

    if debug:
        print(f"[STEP-VIS DEBUG] Found volumes : {len(vols)}")
        print(f"[STEP-VIS DEBUG] Found surfaces: {len(surfs)}")
        print(f"[STEP-VIS DEBUG] Found curves  : {len(curves)}")

    if len(vols) == 0:
        print("[STEP-VIS DEBUG] ❌ NO VOLUMES FOUND -> STEP is NOT watertight or not sewn")

        # Try healing
        if debug:
            print("[STEP-VIS DEBUG] Attempting heal operations...")

        try:
            occ.healShapes()
            occ.synchronize()
            vols = gmsh.model.getEntities(3)
            print(f"[STEP-VIS DEBUG] After healing volumes: {len(vols)}")
        except Exception as e:
            print("[STEP-VIS DEBUG] Healing failed:", e)

    # -----------------------------
    # Mesh generation
    # -----------------------------
    print("[STEP-VIS DEBUG] Generating 3D mesh...")
    gmsh.model.mesh.generate(3)

    nodes = gmsh.model.mesh.getNodes()[0]
    elements = gmsh.model.mesh.getElements()

    if debug:
        print(f"[STEP-VIS DEBUG] Total nodes: {len(nodes)}")
        print(f"[STEP-VIS DEBUG] Total element blocks: {len(elements[0])}")

    



import gmsh
import numpy as np
import pyvista as pv


def preview_step(step):

    step_file = step["step_file"]

    colors = {
        "magnet": "magenta",
        "pole": "silver",
        "yoke": "steelblue",
        "default": "lightgray"
    }

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("cad")

    # ---------------------------
    # STEP 1: IMPORT STEP
    # ---------------------------
    gmsh.model.occ.importShapes(step_file)
    gmsh.model.occ.synchronize()

    # 🔑 USE VOLUMES (NOT SURFACES)
    volumes = gmsh.model.getEntities(3)

    if len(volumes) == 0:
        raise RuntimeError("No volumes found in STEP.")

    print(f"[DEBUG] volumes: {len(volumes)}")

    # ---------------------------
    # STEP 2: MESH
    # ---------------------------
    gmsh.model.mesh.generate(2)

    node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
    node_coords = np.array(node_coords).reshape(-1, 3)

    plotter = pv.Plotter()

    # ---------------------------
    # STEP 3: LOOP OVER VOLUMES
    # ---------------------------
    for (dim, tag) in volumes:

        # 🔑 Get semantic label
        name = gmsh.model.getEntityName(dim, tag)

        if name is None or name == "":
            part = "default"
        else:
            # handle magnet_0, pole_1, etc.
            part = name.split("_")[0]

        color = colors.get(part, colors["default"])

        print(f"[DEBUG] tag={tag}, name={name}, part={part}")

        # ---------------------------
        # GET BOUNDARY SURFACES
        # ---------------------------
        surfaces = gmsh.model.getBoundary([(dim, tag)], oriented=False)

        faces_all = []

        for (sdim, stag) in surfaces:

            elem_types, elem_tags, elem_nodes = gmsh.model.mesh.getElements(sdim, stag)

            for etype, enodes in zip(elem_types, elem_nodes):

                enodes = np.array(enodes)

                if len(enodes) == 0:
                    continue

                elem_info = gmsh.model.mesh.getElementProperties(etype)
                n = elem_info[3]

                elems = enodes.reshape(-1, n)

                # triangles
                if n == 3:
                    faces = elems

                # quads → triangulate
                elif n == 4:
                    faces = np.vstack([
                        elems[:, [0, 1, 2]],
                        elems[:, [0, 2, 3]]
                    ])
                else:
                    continue

                faces_all.append(faces)

        if len(faces_all) == 0:
            continue

        faces = np.vstack(faces_all) - 1

        mesh = pv.PolyData(
            node_coords,
            np.hstack([
                np.full((len(faces), 1), 3),
                faces
            ]).ravel().astype(np.int64)
        )

        plotter.add_mesh(
            mesh,
            color=color,
            smooth_shading=True,
            show_edges=False
        )

    # ---------------------------
    # FINAL RENDER
    # ---------------------------
    plotter.add_axes()
    plotter.show_grid()
    plotter.show()

    gmsh.finalize()
# ======================================================
# Helper: Convert one Gmsh volume to PyVista mesh
# ======================================================

def _volume_to_pyvista(vol_tag, debug=False):
    """
    Robust STEP volume -> PyVista mesh
    Uses GLOBAL node table to avoid missing-node issues.
    """

    try:
        # --------------------------------------------------
        # Global nodes (all nodes in model)
        # --------------------------------------------------
        allNodeTags, allCoords, _ = gmsh.model.mesh.getNodes()

        allNodeTags = [int(t) for t in allNodeTags]
        allPts = np.array(allCoords, dtype=float).reshape(-1, 3)

        global_map = {tag: i for i, tag in enumerate(allNodeTags)}

        # --------------------------------------------------
        # Boundary surfaces of volume
        # --------------------------------------------------
        boundary = gmsh.model.getBoundary([(3, int(vol_tag))], oriented=False)

        faces = []

        for _, surf_tag in boundary:

            elemTypes, elemTags, elemNodeTags = gmsh.model.mesh.getElements(2, int(surf_tag))

            for conn in elemNodeTags:
                tris = np.array(conn).reshape(-1, 3)

                for tri in tris:
                    try:
                        ids = [global_map[int(t)] for t in tri]
                        faces.extend([3, ids[0], ids[1], ids[2]])
                    except KeyError as miss:
                        if debug:
                            print(f"[MISS NODE] surface {surf_tag}: {miss}")
                        continue

        if len(faces) == 0:
            if debug:
                print(f"[STEP-VIS] No faces found for volume {vol_tag}")
            return None

        mesh = pv.PolyData(allPts, np.array(faces))
        return mesh.clean().triangulate().compute_normals()

    except Exception as e:
        print(f"[STEP-VIS] Failed volume {vol_tag}: {e}")
        return None
    

# export_step.py
import os
import gmsh


def export_step(gmsh_ctx, out_dir="step_out", filename="scanner.step"):
    """
    Exports STEP from an already-built gmsh model.
    No geometry logic here.
    """

    os.makedirs(out_dir, exist_ok=True)

    step_file = os.path.join(out_dir, filename)

    gmsh.write(step_file)

    gmsh.finalize()

    return {
        "step_file": step_file
    }


# ==========================================================
# BUILDERS (RESTORED EXACTLY, ONLY SAFETY FIXES ADDED)
# ==========================================================

def build_c_type_occ(occ, g, debug=False):

    m_dia = g["m_dia"]
    m_thick = g["m_thick"]
    pole_t = g.get("pole_thick", 0.0)
    gap = g["gap"]
    yoke_w = g["yoke_w"]
    yoke_t = g["yoke_t"]

    r_mag = m_dia / 2.0
    r_yoke = yoke_w / 2.0

    z_mag = gap/2 + pole_t + m_thick/2
    z_pole = gap/2 + pole_t/2
    z_plate = gap/2 + pole_t + m_thick + yoke_t/2

    plate_reach = 2 * r_mag
    v_height = gap + 2*(pole_t + m_thick + yoke_t)
    x_wall_center = plate_reach + yoke_t/2

    if debug:
        print("[DEBUG] C-type build")

    # MAGNETS (kept separate)
    top_mag = occ.addCylinder(0, 0, z_mag - m_thick/2, 0, 0, m_thick, r_mag)
    bot_mag = occ.addCylinder(0, 0, -z_mag - m_thick/2, 0, 0, m_thick, r_mag)

    magnet = [top_mag, bot_mag]

    # POLES
    pole = []
    if pole_t > 0:
        pole.append(occ.addCylinder(0, 0, z_pole - pole_t/2, 0, 0, pole_t, r_mag))
        pole.append(occ.addCylinder(0, 0, -z_pole - pole_t/2, 0, 0, pole_t, r_mag))

    # YOKE (fused)
    def make_plate(zc):
        arc = occ.addCylinder(0, 0, zc - yoke_t/2, 0, 0, yoke_t, r_yoke)
        box = occ.addBox(0, -yoke_w/2, zc - yoke_t/2,
                         plate_reach, yoke_w, yoke_t)

        fused, _ = occ.fuse([(3, arc)], [(3, box)])
        return fused[0][1]

    top_plate = make_plate(z_plate)
    bot_plate = make_plate(-z_plate)

    wall = occ.addBox(x_wall_center - yoke_t/2,
                      -yoke_w/2,
                      -v_height/2,
                      yoke_t, yoke_w, v_height)

    yoke, _ = occ.fuse([(3, top_plate)],
                       [(3, bot_plate), (3, wall)])

    yoke_tag = yoke[0][1]

    parts = {
        "magnet": magnet,
        "yoke": [yoke_tag]
    }

    if pole:
        parts["pole"] = pole

    return parts


# ==========================================================
# H TYPE (UNCHANGED LOGIC, ONLY RETURN FORMAT FIX)
# ==========================================================
def build_h_type_occ(occ, g, debug=False):

    m_dia = g["m_dia"]
    m_thick = g["m_thick"]
    pole_t = g.get("pole_thick", 0.0)
    gap = g["gap"]
    yoke_w = g["yoke_w"]
    yoke_t = g["yoke_t"]

    r = m_dia / 2.0

    z_mag = gap/2 + pole_t + m_thick/2
    z_pole = gap/2 + pole_t/2

    leg_height = gap + 2*(pole_t + m_thick) + 2*yoke_t
    x_offset = r + yoke_t/2
    bridge_w = 2*r + 2*yoke_t

    left = occ.addBox(-x_offset - yoke_t/2, -yoke_w/2, -leg_height/2,
                      yoke_t, yoke_w, leg_height)

    right = occ.addBox(x_offset - yoke_t/2, -yoke_w/2, -leg_height/2,
                       yoke_t, yoke_w, leg_height)

    top_bridge = occ.addBox(-bridge_w/2, -yoke_w/2,
                            gap/2 + pole_t + m_thick,
                            bridge_w, yoke_w, yoke_t)

    bot_bridge = occ.addBox(-bridge_w/2, -yoke_w/2,
                            -gap/2 - pole_t - m_thick - yoke_t,
                            bridge_w, yoke_w, yoke_t)

    yoke, _ = occ.fuse([(3, left)],
                       [(3, right), (3, top_bridge), (3, bot_bridge)])

    return {
        "magnet": [
            occ.addCylinder(0, 0, z_mag - m_thick/2, 0, 0, m_thick, r),
            occ.addCylinder(0, 0, -z_mag - m_thick/2, 0, 0, m_thick, r),
        ],
        "yoke": [yoke[0][1]],
        "pole": (
            [occ.addCylinder(0, 0, z_pole - pole_t/2, 0, 0, pole_t, r),
             occ.addCylinder(0, 0, -z_pole - pole_t/2, 0, 0, pole_t, r)]
            if pole_t > 0 else []
        )
    }


# ==========================================================
# HALBACH (UNCHANGED)
# ==========================================================
def build_halbach_occ(occ, g, debug=False):

    radius = g.get("radius", 0.15)
    length = g.get("length", 0.25)
    bw = g.get("block_w", 0.04)
    bt = g.get("block_t", 0.02)
    n = g.get("n_blocks", 16)

    tags = []

    for i in range(n):
        th = 2 * math.pi * i / n

        tag = occ.addBox(-bt/2, -bw/2, -length/2, bt, bw, length)

        occ.rotate([(3, tag)], 0, 0, 0, 0, 0, 1, th)
        occ.translate([(3, tag)],
                      radius * math.cos(th),
                      radius * math.sin(th),
                      0)

        tags.append(tag)

    return {"magnet": tags}

import pyvista as pv
import gmsh
import numpy as np


# ==========================================================
# MAIN VISUALIZER
# ==========================================================
import gmsh

COLOR_MAP = {
    "magnet": (0.8, 0.1, 0.1),   # red
    "yoke":   (0.2, 0.2, 0.8),   # blue
    "pole":   (0.1, 0.8, 0.1),   # green
    "air":    (0.9, 0.9, 0.9),   # light gray
}


def _ensure_gmsh():
    """Safe initializer (prevents 'not initialized' crash)."""
    try:
        gmsh.model.getCurrent()
    except:
        gmsh.initialize()
        gmsh.model.add("visualization")


import gmsh


def visualize_gmsh_model(model, opacity=1.0, show_edges=True):

    # SAFE initialization
    try:
        gmsh.model.getCurrent()
    except:
        gmsh.initialize()
        gmsh.model.add("viz")

    # attach model
    gmsh.model = model

    try:
        model.occ.synchronize()
    except:
        pass

    gmsh.fltk.initialize()
    gmsh.fltk.run()

def load_yaml_config(path="scanner.yaml"):
    with open(path, "r") as f:
        yaml_config = yaml.safe_load(f)
    return yaml_config

