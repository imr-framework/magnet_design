# simulator.py
# FIXED production-grade drop-in replacement

import os
import shutil
import subprocess
import numpy as np
import gmsh
import re
import os
import math


class Simulator:
    def __init__(self, msh_file, yaml_cfg=None, debug=True):
        self.msh_file = msh_file
        self.yaml_cfg = yaml_cfg or {}
        self.debug = debug

        self.bounds = None
        self.mesh_groups = {}   # ✅ AUTO-INFERRED CORE FIX

    # =====================================================
    # LOGGING
    # =====================================================
    def log(self, *msg):
        if self.debug:
            print(*msg)

    def _to_list(self, entities):
        if entities is None:
            return []
        if hasattr(entities, "tolist"):
            entities = entities.tolist()
        if isinstance(entities, (int, np.integer)):
            return [int(entities)]
        if not isinstance(entities, (list, tuple)):
            return []
        return [int(x) for x in entities]

    # =====================================================
    # LOAD MESH + EXTRACT GROUPS (CRITICAL FIX)
    # =====================================================
    def load_mesh(self):
        gmsh.initialize()
        gmsh.open(self.msh_file)

        _, coords, _ = gmsh.model.mesh.getNodes()
        pts = np.array(coords).reshape(-1, 3)

        self.bounds = dict(
            xmin=float(pts[:, 0].min()),
            xmax=float(pts[:, 0].max()),
            ymin=float(pts[:, 1].min()),
            ymax=float(pts[:, 1].max()),
            zmin=float(pts[:, 2].min()),
            zmax=float(pts[:, 2].max()),
        )

        # =====================================================
        # 🔥 CORE FIX: build mesh_groups from physical groups
        # =====================================================
        self.mesh_groups = self._extract_physical_groups()

        gmsh.finalize()

        self.log("[Simulator] Bounds:", self.bounds)
        self.log("[Simulator] Mesh groups:", self.mesh_groups)

        return self

    # =====================================================
    # EXTRACT PHYSICAL GROUPS FROM GMSH
    # =====================================================
    def _extract_physical_groups(self):
        groups = {}

        dim_tags = gmsh.model.getPhysicalGroups()

        for dim, tag in dim_tags:
            name = gmsh.model.getPhysicalName(dim, tag)

            if not name:
                name = f"Group_{tag}"

            entities = gmsh.model.getEntitiesForPhysicalGroup(dim, tag)

            # Elmer wants volume IDs -> assume 3D physical groups
            groups[name] = list(map(int, entities))

        return groups

    def _resolve_material(self, yaml_cfg, group_name):
        """
        Maps mesh group → material using subsystem magnet default rules.
        """
        subsys = yaml_cfg.get("subsystems", {}).get("magnet", {})

        material_list = subsys.get("materials", [])

        # fallback rule-based mapping (safe default)
        if "magnet" in group_name.lower():
            return "Permanent_Magnet"
        elif "steel" in group_name.lower() or "yoke" in group_name.lower():
            return "Steel_1018"
        else:
            return "Air"

    # =====================================================
    # ELMERGRID
    # =====================================================
    def run_elmergrid(self, mesh_file, out_dir="mesh"):
        if os.path.isdir(out_dir):
            shutil.rmtree(out_dir)

        cmd = ["ElmerGrid", "14", "2", mesh_file, "-autoclean", "-verbose"]
        self.log("[ElmerGrid]", " ".join(cmd))

        subprocess.run(cmd, check=True)

        base = os.path.splitext(os.path.basename(mesh_file))[0]
        if os.path.isdir(base):
            shutil.move(base, out_dir)

        self.log("[Simulator] Elmer mesh folder:", out_dir)
        return out_dir

    # =====================================================
    # FIX mesh.names (minimal safe touch)
    # =====================================================
    def fix_mesh_names(self, mesh_dir):
        path = os.path.join(mesh_dir, "mesh.names")
        if not os.path.exists(path):
            return self

        with open(path, "r") as f:
            txt = f.read()

        txt = txt.replace("undefined", "Body")

        with open(path, "w") as f:
            f.write(txt)

        return self


    def generate_mesh_groups(self, mesh_dir):

        path = os.path.join(mesh_dir, "mesh.names")

        if not os.path.exists(path):
            raise FileNotFoundError(f"mesh.names not found: {path}")

        mesh_groups = {}

        with open(path, "r") as f:
            for line in f:

                line = line.strip()

                # -------------------------
                # 1. skip empty lines
                # -------------------------
                if not line:
                    continue

                # -------------------------
                # 2. skip comments (IMPORTANT FIX)
                # -------------------------
                if line.startswith("!") or line.startswith("#"):
                    continue

                parts = re.split(r"\s+", line)

                # -------------------------
                # 3. sanity check
                # -------------------------
                if len(parts) < 2:
                    continue

                # -------------------------
                # 4. parse safely
                # -------------------------
                try:
                    body_id = int(parts[0])
                except ValueError:
                    # skip anything non-numeric safely
                    continue

                name = parts[1]

                # -------------------------
                # 5. store grouping
                # -------------------------
                if name not in mesh_groups:
                    mesh_groups[name] = []

                mesh_groups[name].append(body_id)

        self.log("[Simulator] mesh_groups:", mesh_groups)

        return mesh_groups
    # =====================================================
    # SIF GENERATION (NOW USES SELF.mesh_groups)
    # =====================================================
    def create_sif(self, mesh_dir, out_dir, yaml_cfg, sif_name="case.sif"):

        mesh_groups = self.generate_mesh_groups(mesh_dir)

        # =========================================================
        # 1. MATERIAL REGISTRY (single source of truth)
        # =========================================================
        mat_cfg = yaml_cfg["subsystems"]["magnet"]["materials"]

        materials = {}
        for i, m in enumerate(mat_cfg, start=1):
            materials[m] = i

        def mat_block(i, name):

            if name == "Air":
                return [
                    f"Material {i}",
                    f"  Name = \"{name}\"",
                    "  Relative Permeability = 1.0",
                    "End"
                ]

            if name == "Permanent_Magnet":
                return [
                    f"Material {i}",
                    f"  Name = \"{name}\"",
                    "  Relative Permeability = 1.05",
                    "End"
                ]

            if name == "Steel_1018":
                return [
                    f"Material {i}",
                    f"  Name = \"{name}\"",
                    "  ! nonlinear steel",
                    "  Relative Permeability = 500.0",
                    "End"
                ]

            return [
                f"Material {i}",
                f"  Name = \"{name}\"",
                "End"
            ]

        # =========================================================
        # 2. BODY → MATERIAL MAPPING (clean rule table)
        # =========================================================
        def resolve_material(group_name):

            g = group_name.lower()

            # explicit rules only (no silent ambiguity)
            if "air" in g:
                return "Air"
            if "magnet" in g:
                return "Permanent_Magnet"
            if any(k in g for k in ["steel", "yoke", "pole"]):
                return "Steel_1018"

            # default safe fallback
            return "Air"

        # =========================================================
        # 3. BUILD SIF
        # =========================================================
        sif = []

        sif += [
            "Header",
            '  Mesh DB "." "mesh"',
            "End",
            ""
        ]

        sif += [
            "Simulation",
            "  Max Output Level = 5",
            "  Coordinate System = Cartesian",
            "  Simulation Type = Steady State",
            "  Steady State Max Iterations = 1",
            "  Output Intervals = 1",
            '  Post File = "case.vtu"',
            "End",
            ""
        ]

        sif += [
            "Constants",
            "  Permeability of Vacuum = 1.25663706e-06",
            "End",
            ""
        ]

        # =========================
        # MATERIALS
        # =========================
        sif += ["!--- Materials ---"]

        for name, i in materials.items():
            sif += mat_block(i, name)
            sif += [""]

        # =========================
        # BODY FORCE
        # =========================
        mag = yaml_cfg["subsystems"]["magnet"]["magnetization"]["magnitude"]

        sif += [
            "Body Force 1",
            "  Name = \"Magnetization\"",
            f"  Magnetization 3 = Real {mag}",
            "End",
            ""
        ]

        # =========================
        # BODIES
        # =========================
        sif += ["!--- Bodies ---"]

        body_id = 1

        for group, ids in mesh_groups.items():

            if not ids:
                continue

            mat_name = resolve_material(group)
            mat_id = materials.get(mat_name, 1)

            sif += [
                f"Body {body_id}",
                f"  Name = \"{group}\"",
                f"  Target Bodies(1) = {ids[0]}",
                "  Equation = 1",
                f"  Material = {mat_id}",
            ]

            if "magnet" in group.lower():
                sif += ["  Body Force = 1"]

            sif += ["End", ""]
            body_id += 1

        # =========================
        # EQUATION
        # =========================
        sif += [
            "Equation 1",
            "  Name = \"MagneticEquations\"",
            "  Active Solvers(2) = 1 2",
            "End",
            ""
        ]

        # =========================
        # SOLVERS (kept stable)
        # =========================
        sif += [
            "Solver 1",
            "  Equation = \"MGDynamics\"",
            "  Procedure = \"MagnetoDynamics\" \"WhitneyAVSolver\"",
            "  Variable = AV",
            "  Nonlinear System Max Iterations = 50",
            "  Nonlinear System Convergence Tolerance = 1e-6",
            "  Newton-Raphson Iteration = Logical True",
            "  Linear System Solver = Iterative",
            "  Linear System Iterative Method = GCR",
            "  Linear System Preconditioning = ILU2",
            "  Linear System Max Iterations = 2000",
            "  Fix Input Current Density = Logical True",
            "  Edge Basis = Logical True",
            "End",
            ""
        ]

        sif += [
            "Solver 2",
            "  Equation = \"MGDynamicsCalc\"",
            "  Procedure = \"MagnetoDynamics\" \"MagnetoDynamicsCalcFields\"",
            "  Potential Variable = AV",
            "  Calculate Magnetic Field Strength = Logical True",
            "  Calculate Magnetic Flux Density = Logical True",
            "End",
            ""
        ]

        # =========================
        # BOUNDARY
        # =========================
        sif += [
            "Boundary Condition 1",
            "  Name = \"FarField\"",
            "  Target Boundaries(1) = 1",
            "  AV = Real 0.0",
            "End",
            ""
        ]

        # =========================
        # WRITE
        # =========================
        sif_text = "\n".join(sif)

        out_path = os.path.join(out_dir, sif_name)

        with open(out_path, "w") as f:
            f.write(sif_text)

        self.log("[Simulator] SIF written:", out_path)

        return out_path
    # =====================================================
    # RUN ELMER
    # =====================================================
    def run_elmer(self, out_dir="mesh", sif_name="case.sif"):
        subprocess.run(["ElmerSolver", sif_name], cwd=out_dir, check=True)
        self.log("[Simulator] Simulation complete")
        return self
    
    def create_sif_from_geo_yaml(
    self,
    mesh_dir,
    out_dir,
    yaml_cfg,
    sif_name="case.sif"
    ):
        """
        Stable, geometry-agnostic Elmer SIF generator.

        Uses:
        - mesh.names : final body IDs from ElmerGrid
        - yaml_cfg   : magnetization / metadata
        - built-in defaults for materials + 1018 steel H-B curve

        Works with:
        - C-type
        - Poleless C
        - H-type
        - Halbach
        - Reordered mesh.names
        - Arbitrary physical volume names
        """
        import os
        import re

        # =====================================================
        # HELPERS
        # =====================================================
        def norm(txt):
            return (
                txt.strip()
                .strip('"')
                .strip("'")
                .replace("_", " ")
                .replace("-", " ")
                .lower()
            )

        def classify(name):
            """
            Infer region type from physical volume name.
            """
            n = norm(name)

            if "air" in n or "vacuum" in n or "domain" in n:
                return "air"

            if (
                "magnet" in n or
                "halbach" in n or
                "pm" in n or
                "ndfeb" in n
            ):
                return "magnet"

            if (
                "steel" in n or
                "yoke" in n or
                "pole" in n or
                "core" in n or
                "iron" in n
            ):
                return "steel"

            return "unknown"

        # =====================================================
        # READ mesh.names (ROBUST)
        # =====================================================
        names_path = os.path.join(mesh_dir, "mesh.names")

        if not os.path.exists(names_path):
            raise FileNotFoundError(f"mesh.names not found: {names_path}")

        groups = {}

        with open(names_path, "r") as f:
            for raw in f:
                line = raw.strip()

                if not line:
                    continue
                if line.startswith("!") or line.startswith("#"):
                    continue

                line = line.lstrip("$").strip()

                if "=" not in line:
                    continue

                left, right = line.split("=", 1)
                left = left.strip()
                right = right.strip()

                # Support BOTH:
                # Magnets = 1
                # 1 = Magnets
                if left.isdigit():
                    body_id = int(left)
                    name = right.strip('"').strip("'")
                else:
                    name = left.strip('"').strip("'")
                    m = re.search(r"\d+", right)
                    if not m:
                        continue
                    body_id = int(m.group())

                groups[name] = body_id

        if not groups:
            raise ValueError("No valid bodies found in mesh.names")

        self.log("[Simulator] Parsed mesh groups:", groups)

        # =====================================================
        # CLASSIFY BODIES
        # =====================================================
        air_ids = []
        mag_ids = []
        mag_groups = []
        steel_ids = []

        for name, bid in groups.items():
            kind = classify(name)

            if kind == "air":
                air_ids.append(bid)
            elif kind == "magnet":
                mag_ids.append(bid)
                mag_groups.append((name, bid))
            elif kind == "steel":
                steel_ids.append(bid)

        if not mag_ids:
            raise ValueError(
                "No magnet bodies found in mesh.names. "
                "Use names containing: Magnet / Magnets / Halbach / PM"
            )

        # If no air explicitly found, use highest ID as fallback
        if not air_ids:
            fallback_air = max(groups.values())
            air_ids = [fallback_air]
            self.log(f"[Simulator] No Air region found. Using body {fallback_air}")

        # =====================================================
        # YAML PHYSICS
        # =====================================================
        mag_cfg = yaml_cfg.get("subsystems", {}).get("magnet", {})
        mag_type = str(mag_cfg.get("type", "")).lower()
        geom_cfg = mag_cfg.get("geometry", {})

        mag_strength = (
            mag_cfg.get("magnetization", {})
            .get("magnitude", 1154000.0)
        )
        mag_direction = (
            mag_cfg.get("magnetization", {})
            .get("direction", [0.0, 0.0, 1.0])
        )

        def unit_vector(vec, fallback):
            try:
                arr = np.array(vec, dtype=float)
            except (TypeError, ValueError):
                arr = np.array(fallback, dtype=float)

            if arr.size != 3:
                arr = np.array(fallback, dtype=float)

            nrm = float(np.linalg.norm(arr))
            if nrm <= 0.0:
                arr = np.array(fallback, dtype=float)
                nrm = float(np.linalg.norm(arr))

            return arr / nrm

        def halbach_index(name, fallback):
            m = re.search(r"(\d+)$", name)
            if m:
                return int(m.group(1))
            return fallback

        def halbach_components(idx, n_segments, phase):
            theta = 2.0 * math.pi * idx / n_segments
            angle = phase - 2.0 * theta
            mx = mag_strength * math.cos(angle)
            my = mag_strength * math.sin(angle)
            return mx, my, 0.0

        def permanent_magnet_material(mat_id, name, mx, my, mz):
            return f"""Material {mat_id}
    Name = "{name}"
    Relative Permeability = 1.05
    Magnetization 1 = Real {mx}
    Magnetization 2 = Real {my}
    Magnetization 3 = Real {mz}
    End"""

        default_dir = unit_vector(mag_direction, [0.0, 0.0, 1.0])
        halbach_inplane = np.array([default_dir[0], default_dir[1]], dtype=float)
        if float(np.linalg.norm(halbach_inplane)) <= 0.0:
            # A Halbach bore field is transverse to the ring axis; keep legacy
            # axial YAML configs useful by defaulting the dipole axis to +X.
            halbach_inplane = np.array([1.0, 0.0], dtype=float)
        halbach_inplane = halbach_inplane / float(np.linalg.norm(halbach_inplane))
        halbach_phase = math.atan2(float(halbach_inplane[1]), float(halbach_inplane[0]))

        # =====================================================
        # HARDCODED 1018 H-B CURVE
        # =====================================================
        hb_curve = r"""H-B Curve(11,2) = Real \
        0.0    0.0 \
        150.0  0.5 \
        300.0  1.0 \
        500.0  1.3 \
        800.0  1.5 \
        1500.0 1.7 \
        3000.0 1.9 \
        5000.0 2.05 \
        8000.0 2.15 \
        15000.0 2.25 \
        30000.0 2.35"""

        halbach_split = mag_type == "halbach" and len(mag_groups) > 1
        ordered_mag_groups = sorted(
            mag_groups,
            key=lambda item: halbach_index(item[0], item[1])
        )

        material_blocks = [
            """Material 1
    Name = "Air"
    Relative Permeability = 1.0
    End"""
        ]
        magnet_material_ids = {}

        if halbach_split:
            n_segments = int(geom_cfg.get("segments", len(ordered_mag_groups)))
            for local_i, (name, bid) in enumerate(ordered_mag_groups, start=1):
                idx = halbach_index(name, local_i - 1)
                mat_id = local_i + 1
                mx, my, mz = halbach_components(idx, n_segments, halbach_phase)
                magnet_material_ids[name] = mat_id
                material_blocks.append(
                    permanent_magnet_material(
                        mat_id,
                        f"Permanent_Magnet_{idx:02d}",
                        mx,
                        my,
                        mz
                    )
                )
            steel_mat_id = len(ordered_mag_groups) + 2
        else:
            mx, my, mz = default_dir * mag_strength
            material_blocks.append(
                permanent_magnet_material(
                    2,
                    "Permanent_Magnet",
                    mx,
                    my,
                    mz
                )
            )
            steel_mat_id = 3

        # =====================================================
        # BUILD BODY BLOCKS
        # =====================================================
        body_blocks = []
        body_counter = 1

        # Air
        body_blocks.append(
            f"""Body {body_counter}
    Name = "Air"
    Target Bodies({len(air_ids)}) = {" ".join(map(str, air_ids))}
    Equation = 1
    Material = 1
    End"""
        )
        body_counter += 1

        # Magnets
        if halbach_split:
            for name, bid in ordered_mag_groups:
                body_blocks.append(
                    f"""Body {body_counter}
    Name = "{name}"
    Target Bodies(1) = {bid}
    Equation = 1
    Material = {magnet_material_ids[name]}
    End"""
                )
                body_counter += 1
        else:
            body_blocks.append(
                f"""Body {body_counter}
    Name = "Magnets"
    Target Bodies({len(mag_ids)}) = {" ".join(map(str, mag_ids))}
    Equation = 1
    Material = 2
    End"""
            )
            body_counter += 1

        # Steel (optional)
        steel_present = len(steel_ids) > 0
        if steel_present:
            body_blocks.append(
                f"""Body {body_counter}
    Name = "Steel_Parts"
    Target Bodies({len(steel_ids)}) = {" ".join(map(str, steel_ids))}
    Equation = 1
    Material = {steel_mat_id}
    End"""
            )

        if steel_present:
            material_blocks.append(
                f"""Material {steel_mat_id}
    Name = "Steel_1018"
    ! Non-linear H-B Curve for 1018 Steel
    {hb_curve}
    End"""
            )

        # =====================================================
        # FINAL SIF TEXT
        # =====================================================
        sif_text = f"""Header
    Mesh DB "." "mesh"
    End

    Simulation
    Max Output Level = 5
    Coordinate System = Cartesian
    Simulation Type = Steady State
    Steady State Max Iterations = 1
    Output Intervals = 1
    Post File = "case.vtu"
    End

    Constants
    Permeability of Vacuum = 1.25663706e-06
    End

    !--- Bodies ---

    {chr(10).join(body_blocks)}

    !--- Solvers ---

    Equation 1
    Name = "MagneticEquations"
    Active Solvers(2) = 1 2
    End

    Solver 1
    Equation = "MGDynamics"
    Procedure = "MagnetoDynamics" "WhitneyAVSolver"
    Variable = AV

    Nonlinear System Max Iterations = 50
    Nonlinear System Convergence Tolerance = 1e-6
    Newton-Raphson Iteration = Logical True

    Linear System Solver = Iterative
    Linear System Iterative Method = GCR
    Linear System GCR Restart = 100
    Linear System Preconditioning = ILU2
    Linear System Convergence Tolerance = 1.0e-7
    Linear System Max Iterations = 2000

    Fix Input Current Density = Logical True
    Edge Basis = Logical True
    End

    Solver 2
    Equation = "MGDynamicsCalc"
    Procedure = "MagnetoDynamics" "MagnetoDynamicsCalcFields"
    Potential Variable = AV

    Calculate Magnetic Field Strength = Logical True
    Calculate Magnetic Flux Density = Logical True

    Linear System Solver = Iterative
    Linear System Iterative Method = CG
    Linear System Preconditioning = ILU0
    Linear System Convergence Tolerance = 1.0e-8
    Linear System Max Iterations = 300
    End

    !--- Body Forces ---

    ! Permanent magnetization is defined in Material blocks.

    !--- Materials ---

    {chr(10).join(material_blocks)}

    !--- Boundary Conditions ---

    Boundary Condition 1
    Name = "FarField"
    Target Boundaries(1) = 1
    AV = Real 0.0
    End
    """

        # =====================================================
        # WRITE FILE
        # =====================================================
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, sif_name)

        with open(out_path, "w") as f:
            f.write(sif_text)

        self.log(f"[Simulator] SIF written: {out_path}")
        return out_path

    # =====================================================
    # PIPELINE
    # =====================================================
    def run_all(self, out_dir="mesh", sif_name="case.sif"):
        self.load_mesh()
        self.run_elmergrid(out_dir)
        self.fix_mesh_names(out_dir)
        self.create_sif(out_dir, sif_name)
        self.run_elmer(out_dir, sif_name)
        return self
