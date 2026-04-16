import os
import math
import yaml
import gmsh
import os
import subprocess
import textwrap
import math
import os


# ======================================================
# VALIDATOR (embedded, no dependency)
# ======================================================
class MagnetValidator:
    """
    Geometry + FEM sanity checks for MRI magnet CAD
    """

    @staticmethod
    def check_parts(parts):
        issues = []

        if not parts:
            return ["[ERROR] parts is empty or None"]

        for k, v in parts.items():
            if v is None:
                issues.append(f"[ERROR] {k}: None geometry")
            elif isinstance(v, list) and len(v) == 0:
                issues.append(f"[ERROR] {k}: empty geometry list")
            elif isinstance(v, list):
                for i, x in enumerate(v):
                    if x is None:
                        issues.append(f"[ERROR] {k}[{i}] is None")

        return issues

    @staticmethod
    def check_duplicate_tags(parts):
        seen = {}
        dupes = []

        for k, v in parts.items():
            for item in (v or []):
                if isinstance(item, tuple):
                    item = item[1]

                if item in seen:
                    dupes.append((item, seen[item], k))
                else:
                    seen[item] = k

        return dupes

    @staticmethod
    def check_gmsh(model):
        issues = []

        vols = model.getEntities(3)
        if len(vols) == 0:
            issues.append("[ERROR] No 3D volumes exist in model")

        return issues


# ======================================================
# MAGNET CLASS
# ======================================================
class Magnet:
    """
    FEM-ready MRI magnet CAD + mesh generator
    (Elmer-safe + validated + material-separated)
    """

    # ======================================================
    # INIT
    # ======================================================
    def __init__(self, yaml_path=None, debug=False):
        self.yaml_path = yaml_path
        self.debug = debug

        self.cfg = None
        self.geom = None
        self.parts = None
        self.type = None
        self.materials = {}
        self._gmsh_initialized = False

        if yaml_path:
            self.from_yaml(yaml_path)

    # ======================================================
    # YAML LOADER
    # ======================================================
    def from_yaml(self, yaml_path):
        with open(yaml_path, "r") as f:
            self.cfg = yaml.safe_load(f)

        mag = self.cfg["subsystems"]["magnet"]
        self.type = mag["type"].lower()
        self.geom = mag["geometry"]
        self._build_material_registry()

        if self.debug:
            print("[Magnet] Loaded YAML:", self.type)

        return self


    def _build_material_registry(self):

        mag = self.cfg["subsystems"]["magnet"]

        self.materials = {
            "magnet": {
                "type": mag.get("magnet_grade", "N52"),
                "Br": mag.get("remanence_T", 1.45),
                "mur": mag.get("mu_r", 1.05)
            },
            "steel": {
                "type": mag.get("steel_grade", "AISI_1018"),
                "mur": mag.get("mu_r_steel", 500),  # linear fallback
                "bh_curve": mag.get("bh_curve", None)
            }
        }
    # ======================================================
    # GMSH INIT
    # ======================================================
    def _ensure_gmsh(self):
        if not self._gmsh_initialized:
            gmsh.initialize()
            gmsh.option.setNumber("General.Terminal", 1)
            gmsh.model.add("MRI_MAGNET")
            self._gmsh_initialized = True

    # ======================================================
    # VALIDATION ENTRYPOINT
    # ======================================================
    def validate(self):
        issues = []

        issues += MagnetValidator.check_parts(self.parts)
        issues += MagnetValidator.check_gmsh(gmsh.model)

        dupes = MagnetValidator.check_duplicate_tags(self.parts)
        for d in dupes:
            issues.append(f"[WARNING] duplicate volume tag {d}")

        if self.debug and issues:
            print("\n[Magnet Validation Report]")
            for i in issues:
                print(i)

        if any("ERROR" in i for i in issues):
            raise RuntimeError("Magnet validation FAILED")

        return True

    # ======================================================
    # GEOMETRY BUILD
    # ======================================================
    def build_geometry(self):
        self._ensure_gmsh()
        occ = gmsh.model.occ

        if self.type == "c_type":
            self.parts = self._build_c_type(occ, self.geom)
        elif self.type == "h_type":
            self.parts = self._build_h_type(occ, self.geom)
        elif self.type == "halbach":
            self.parts = self._build_halbach(occ, self.geom)
        else:
            raise ValueError(self.type)

        occ.synchronize()

        # 🔥 VALIDATE BEFORE ANY PHYSICAL GROUPING
        self.validate()

        self._assign_physical_groups()

        if self.debug:
            print("[Magnet] Geometry + physical groups built")

        return self

    # ======================================================
    # PHYSICAL GROUPS (FIXED: MATERIAL vs GEOMETRY SPLIT)
    # ======================================================
    def _assign_physical_groups(self):

        model = gmsh.model
        pid = 1
        self._all_volumes = []

        used_tags = set()

        for name, tags in self.parts.items():

            if not tags:
                continue

            flat = []
            for t in tags:
                if isinstance(t, (list, tuple)):
                    flat.extend(t)
                else:
                    flat.append(t)

            # REMOVE duplicates (critical fix)
            flat = list(dict.fromkeys(flat))

            # sanity check: prevent overlaps across groups
            overlap = used_tags.intersection(flat)
            if overlap:
                raise ValueError(
                    f"[Magnet ERROR] Overlapping volumes detected in '{name}': {overlap}"
                )

            used_tags.update(flat)
            self._all_volumes.extend(flat)

            pg = model.addPhysicalGroup(3, flat, pid)
            model.setPhysicalName(3, pg, name)

            if self.debug:
                print(f"[Geom Group] {name}: {flat}")

            pid += 1

        # Air MUST be strictly complement set (not union)
        all_entities = set(self._all_volumes)
        all_volumes = gmsh.model.getEntities(3)
        all_tags = {t for (_, t) in all_volumes}

        air = list(all_tags - all_entities)

        if air:
            pg = model.addPhysicalGroup(3, air, 999)
            model.setPhysicalName(3, pg, "Air")

            if self.debug:
                print(f"[Geom Group] Air: {air}")
    # ======================================================
    # STEP EXPORT
    # ======================================================
    def export_step(self, out_dir="step_out", name="scanner.step"):
        self._ensure_gmsh()

        os.makedirs(out_dir, exist_ok=True)

        gmsh.model.occ.synchronize()

        path = os.path.join(out_dir, name)
        gmsh.write(path)

        if self.debug:
            print("[Magnet] STEP exported:", path)

        return path

    # ======================================================
    # MESH GENERATION
    # ======================================================
    def generate_mesh(self, geo_file, out_msh="mesh.msh"):

        subprocess.run(["gmsh", geo_file, "-3", "-o", out_msh])

        if self.debug:
            print("[Magnet] Mesh written:", out_msh)

        return out_msh

    # ======================================================
    # VISUALIZATION
    # ======================================================
    def visualize(self):
        self._ensure_gmsh()
        gmsh.model.occ.synchronize()
        gmsh.fltk.run()

    # ======================================================
    # CLEANUP
    # ======================================================
    def finalize(self):
        if self._gmsh_initialized:
            gmsh.finalize()
            self._gmsh_initialized = False
   
    def preview_geo(self, geo_file="scanner.geo"):

        subprocess.run(["gmsh", geo_file])

    def export_geo(self, filename="scanner.geo", air_padding=0.25):

        mag = self.cfg["subsystems"]["magnet"]
        g = mag["geometry"]
        mtype = mag["type"].lower()

        lines = []
        lines.append('SetFactory("OpenCASCADE");\n')

        # =========================
        # SAFE MESH SETTINGS
        # =========================
        lines.append('Mesh.CharacteristicLengthMin = 0.003;')
        lines.append('Mesh.CharacteristicLengthMax = 0.05;')
        lines.append('Mesh.MeshSizeFromCurvature = 25;')
        lines.append('Mesh.Algorithm3D = 10;')  # good but safe

        magnet_ids = []
        steel_ids = []
        size = 1.0

        # =====================================================
        # C-TYPE (UNCHANGED)
        # =====================================================
        if mtype == "c_type":
            m_dia = g["m_dia"]
            m_thick = g["m_thick"]
            pole_t = g.get("pole_thick", 0.0)
            gap = g["gap"]
            yoke_w = g["yoke_w"]
            yoke_t = g["yoke_t"]

            r_mag = m_dia / 2
            r_yoke = yoke_w / 2

            z_mag = gap / 2 + pole_t
            z_top = z_mag + m_thick
            z_bot = -z_mag - m_thick

            lines.append(f'Cylinder(10) = {{0,0,{z_mag},0,0,{m_thick},{r_mag}}};')
            lines.append(f'Cylinder(11) = {{0,0,{z_bot},0,0,{m_thick},{r_mag}}};')
            magnet_ids = [10, 11]

            tag = 100

            if pole_t > 0:
                lines.append(f'Cylinder({tag}) = {{0,0,{gap/2},0,0,{pole_t},{r_mag}}};')
                steel_ids.append(tag); tag += 1

                lines.append(f'Cylinder({tag}) = {{0,0,{-gap/2-pole_t},0,0,{pole_t},{r_mag}}};')
                steel_ids.append(tag); tag += 1

            lines.append(f'Cylinder({tag}) = {{0,0,{z_top},0,0,{yoke_t},{r_yoke}}};')
            top_arc = tag; tag += 1

            lines.append(f'Box({tag}) = {{0,{-yoke_w/2},{z_top},{2*r_mag},{yoke_w},{yoke_t}}};')
            top_box = tag; tag += 1

            lines.append(
                f'BooleanUnion({tag}) = {{ Volume{{{top_arc}}}; Delete; }}{{ Volume{{{top_box}}}; Delete; }};'
            )
            top_plate = tag; tag += 1

            lines.append(f'Cylinder({tag}) = {{0,0,{-z_top-yoke_t},0,0,{yoke_t},{r_yoke}}};')
            bot_arc = tag; tag += 1

            lines.append(f'Box({tag}) = {{0,{-yoke_w/2},{-z_top-yoke_t},{2*r_mag},{yoke_w},{yoke_t}}};')
            bot_box = tag; tag += 1

            lines.append(
                f'BooleanUnion({tag}) = {{ Volume{{{bot_arc}}}; Delete; }}{{ Volume{{{bot_box}}}; Delete; }};'
            )
            bot_plate = tag; tag += 1

            lines.append(
                f'Box({tag}) = {{{2*r_mag},{-yoke_w/2},{-z_top-yoke_t},{yoke_t},{yoke_w},{2*(z_top+yoke_t)}}};'
            )
            wall = tag; tag += 1

            lines.append(
                f'BooleanUnion({tag}) = {{ Volume{{{top_plate}}}; Delete; }}{{ Volume{{{bot_plate},{wall}}}; Delete; }};'
            )
            steel_ids.append(tag)

            size = yoke_w + gap + m_thick + 0.2

        elif mtype == "h_type":

            m_dia   = g["m_dia"]
            m_thick = g["m_thick"]
            pole_t  = g.get("pole_thick", 0.0)
            gap     = g["gap"]
            yoke_w  = g["yoke_w"]
            yoke_t  = g["yoke_t"]

            r = m_dia / 2.0
            z_gap = gap / 2.0

            eps = 1e-3  # IMPORTANT: larger than before (stability fix)

            magnet_ids = []
            steel_ids  = []

            # -----------------------------
            # Magnets
            # -----------------------------
            z_top_mag = z_gap + pole_t + eps
            z_bot_mag = -z_gap - pole_t - m_thick - eps

            lines.append(f'Cylinder(10) = {{0,0,{z_top_mag},0,0,{m_thick},{r}}};')
            lines.append(f'Cylinder(11) = {{0,0,{z_bot_mag},0,0,{m_thick},{r}}};')
            magnet_ids = [10, 11]

            tag = 100

            # -----------------------------
            # POLES (KEEP AS SEPARATE ENTITIES)
            # -----------------------------
            pole_tags = []
            if pole_t > 0:
                lines.append(f'Cylinder({tag}) = {{0,0,{z_gap+eps},0,0,{pole_t},{r}}};')
                pole_tags.append(tag); tag += 1

                lines.append(f'Cylinder({tag}) = {{0,0,{-z_gap-pole_t-eps},0,0,{pole_t},{r}}};')
                pole_tags.append(tag); tag += 1

            # -----------------------------
            # YOKE (MAKE IT ONE CLOSED FRAME FIRST)
            # -----------------------------
            zmin = z_bot_mag - yoke_t
            zmax = z_top_mag + m_thick + yoke_t
            h = zmax - zmin

            # left
            lines.append(f'Box({tag}) = {{{-r-yoke_t},{-yoke_w/2},{zmin},{yoke_t},{yoke_w},{h}}};')
            steel_ids.append(tag); tag += 1

            # right
            lines.append(f'Box({tag}) = {{{r},{-yoke_w/2},{zmin},{yoke_t},{yoke_w},{h}}};')
            steel_ids.append(tag); tag += 1

            # top bridge
            lines.append(f'Box({tag}) = {{{-r},{-yoke_w/2},{z_top_mag+m_thick},{2*r},{yoke_w},{yoke_t}}};')
            steel_ids.append(tag); tag += 1

            # bottom bridge
            lines.append(f'Box({tag}) = {{{-r},{-yoke_w/2},{z_bot_mag-yoke_t},{2*r},{yoke_w},{yoke_t}}};')
            steel_ids.append(tag); tag += 1

            # -----------------------------
            # CRITICAL FIX: fragment steel ONLY (not full union)
            # -----------------------------
            all_steel = pole_tags + steel_ids
            steel_str = ",".join(map(str, all_steel))

            # lines.append(
                # f'BooleanFragments{{ Volume{{{steel_str}}}; Delete; }}{{ }};'
            # )
            lines.append(
                f'Physical Volume("Steel_Parts") = {{{",".join(map(str, steel_ids))}}};'
            )
            

            # After fragmenting, use NEW ids (important!)
            steel_ids = [tag]  # single fragment group

            size = yoke_w + gap + m_thick + 0.5



        elif mtype == "halbach":

            radius = g.get("radius", 0.15)
            length = g.get("length", 0.25)
            n = g.get("segments", 8)
            bt = g.get("block_t", 0.02)

            bw = 2 * math.pi * radius / n * 0.9

            tag = 10

            for i in range(n):
                theta = 2 * math.pi * i / n

                lines.append(
                    f'Box({tag}) = {{-{bt/2},{-bw/2},{-length/2},{bt},{bw},{length}}};'
                )

                lines.append(
                    f'Rotate {{0,0,0,0,0,1,{theta}}} {{ Volume{{{tag}}}; }};'
                )

                lines.append(
                    f'Translate {{{radius*math.cos(theta)},{radius*math.sin(theta)},0}} {{ Volume{{{tag}}}; }};'
                )

                magnet_ids.append(tag)
                tag += 1

            size = radius * 2 + length

        else:
            raise ValueError(f"Unknown magnet type: {mtype}")

        # =====================================================
        # AIR BOX (UNCHANGED)
        # =====================================================
        a = size + air_padding
        lines.append(f'Box(1000) = {{ {-a},{-a},{-a},{2*a},{2*a},{2*a} }};')

        all_solids = magnet_ids + steel_ids
        if all_solids:
            solids_txt = ",".join(map(str, all_solids))
            lines.append(
                f'BooleanDifference(2000) = {{ Volume{{1000}}; Delete; }}{{ Volume{{{solids_txt}}}; }};'
            )
            air_id = 2000
        else:
            air_id = 1000

        # =====================================================
        # ✅ SAFE DSV REFINEMENT (does NOT break volumes)
        # =====================================================
        lines.append('Field[1] = Ball;')
        lines.append('Field[1].XCenter = 0;')
        lines.append('Field[1].YCenter = 0;')
        lines.append('Field[1].ZCenter = 0;')
        lines.append('Field[1].Radius = 0.05;')
        lines.append('Field[1].VIn = 0.003;')
        lines.append('Field[1].VOut = 0.05;')

        lines.append('Background Field = 1;')

        # =====================================================
        # PHYSICAL GROUPS (UNCHANGED)
        # =====================================================
        lines.append(f'Physical Volume("Air") = {{{air_id}}};')

        if magnet_ids:
            lines.append(f'Physical Volume("Magnets") = {{{",".join(map(str, magnet_ids))}}};')

        if steel_ids:
            lines.append(f'Physical Volume("Steel_Parts") = {{{",".join(map(str, steel_ids))}}};')

        lines.append("Coherence;")

        txt = "\n".join(lines)

        

        # Create folder if it doesn't exist
        
        folder = os.path.dirname(filename)
        if folder and not os.path.exists(folder):
            os.makedirs(folder)

        with open(filename, "w") as f:
            f.write(txt)

        print(f"[Magnet] GEO exported: {filename}")
        return filename

    