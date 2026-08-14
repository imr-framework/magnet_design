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

    @staticmethod
    def _horizontal_yoke_cutout_depth(g):
        pct = g.get("horizontal_yoke_cutout_pct", 0.8)
        pct = pct / 100.0 if pct > 1.0 else pct

        if pct <= 0:
            raise ValueError("horizontal_yoke_cutout_pct must be positive")

        cutout_depth = g["m_thick"] * pct
        yoke_t = g["yoke_t"]

        if cutout_depth >= yoke_t:
            raise ValueError(
                "horizontal_yoke_cutout_pct produces a cutout deeper than the horizontal yoke thickness"
            )

        return cutout_depth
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

    def _build_c_type(self, occ, g):
        m_dia = g["m_dia"]
        m_thick = g["m_thick"]
        pole_t = g.get("pole_thick", 0.0)
        gap = g["gap"]
        yoke_w = g["yoke_w"]
        yoke_t = g["yoke_t"]
        cutout_depth = self._horizontal_yoke_cutout_depth(g)

        r_mag = m_dia / 2.0
        r_yoke = yoke_w / 2.0

        z_mag = gap/2 + pole_t + m_thick/2
        z_pole = gap/2 + pole_t/2
        z_plate = gap/2 + pole_t + m_thick + yoke_t/2

        plate_reach = 2 * r_mag
        v_height = gap + 2*(pole_t + m_thick + yoke_t)
        x_wall_center = plate_reach + yoke_t/2

        top_mag = occ.addCylinder(0, 0, z_mag - m_thick/2, 0, 0, m_thick, r_mag)
        bot_mag = occ.addCylinder(0, 0, -z_mag - m_thick/2, 0, 0, m_thick, r_mag)

        pole = []
        if pole_t > 0:
            pole.append(occ.addCylinder(0, 0, z_pole - pole_t/2, 0, 0, pole_t, r_mag))
            pole.append(occ.addCylinder(0, 0, -z_pole - pole_t/2, 0, 0, pole_t, r_mag))

        def make_plate(zc, top=True):
            arc = occ.addCylinder(0, 0, zc - yoke_t/2, 0, 0, yoke_t, r_yoke)
            box = occ.addBox(0, -yoke_w/2, zc - yoke_t/2,
                             plate_reach, yoke_w, yoke_t)
            fused, _ = occ.fuse([(3, arc)], [(3, box)])
            cut_z = zc - yoke_t/2 if top else zc + yoke_t/2 - cutout_depth
            cut = occ.addCylinder(0, 0, cut_z, 0, 0, cutout_depth, r_mag)
            plate, _ = occ.cut(fused, [(3, cut)])
            return plate[0][1]

        top_plate = make_plate(z_plate, top=True)
        bot_plate = make_plate(-z_plate, top=False)

        wall = occ.addBox(x_wall_center - yoke_t/2,
                          -yoke_w/2,
                          -v_height/2,
                          yoke_t, yoke_w, v_height)

        yoke, _ = occ.fuse([(3, top_plate)],
                           [(3, bot_plate), (3, wall)])

        parts = {
            "magnet": [top_mag, bot_mag],
            "yoke": [yoke[0][1]]
        }

        if pole:
            parts["pole"] = pole

        return parts

    def _build_h_type(self, occ, g):
        m_dia = g["m_dia"]
        m_thick = g["m_thick"]
        pole_t = g.get("pole_thick", 0.0)
        gap = g["gap"]
        yoke_w = g["yoke_w"]
        yoke_t = g["yoke_t"]
        cutout_depth = self._horizontal_yoke_cutout_depth(g)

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

        top_cut = occ.addCylinder(0, 0, gap/2 + pole_t + m_thick,
                                  0, 0, cutout_depth, r)
        bot_cut = occ.addCylinder(0, 0, -gap/2 - pole_t - m_thick - cutout_depth,
                                  0, 0, cutout_depth, r)
        top_bridge = occ.cut([(3, top_bridge)], [(3, top_cut)])[0][0][1]
        bot_bridge = occ.cut([(3, bot_bridge)], [(3, bot_cut)])[0][0][1]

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

    def _build_halbach(self, occ, g):
        ring_radius = g.get("ring_radius", 0.10)
        magnet_width = g.get("magnet_width", 0.0254)
        magnet_depth = g.get("magnet_depth", 0.0254)
        magnet_length = g.get("magnet_length", 0.1016)
        n = int(g.get("segments", 32))

        tags = []

        for i in range(n):
            theta = 2.0 * math.pi * i / n
            tag = occ.addBox(
                -magnet_depth / 2.0,
                -magnet_width / 2.0,
                -magnet_length / 2.0,
                magnet_depth,
                magnet_width,
                magnet_length
            )

            occ.rotate([(3, tag)], 0, 0, 0, 0, 0, 1, theta)
            occ.translate(
                [(3, tag)],
                ring_radius * math.cos(theta),
                ring_radius * math.sin(theta),
                0
            )

            tags.append(tag)

        return {"magnet": tags}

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
        lines.append('Mesh.Algorithm3D = 10;')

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
            cutout_depth = self._horizontal_yoke_cutout_depth(g)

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
            top_plate_raw = tag; tag += 1

            lines.append(f'Cylinder({tag}) = {{0,0,{z_top},0,0,{cutout_depth},{r_mag}}};')
            top_cutout = tag; tag += 1

            lines.append(
                f'BooleanDifference({tag}) = {{ Volume{{{top_plate_raw}}}; Delete; }}{{ Volume{{{top_cutout}}}; Delete; }};'
            )
            top_plate = tag; tag += 1

            lines.append(f'Cylinder({tag}) = {{0,0,{-z_top-yoke_t},0,0,{yoke_t},{r_yoke}}};')
            bot_arc = tag; tag += 1

            lines.append(f'Box({tag}) = {{0,{-yoke_w/2},{-z_top-yoke_t},{2*r_mag},{yoke_w},{yoke_t}}};')
            bot_box = tag; tag += 1

            lines.append(
                f'BooleanUnion({tag}) = {{ Volume{{{bot_arc}}}; Delete; }}{{ Volume{{{bot_box}}}; Delete; }};'
            )
            bot_plate_raw = tag; tag += 1

            lines.append(f'Cylinder({tag}) = {{0,0,{-z_top-cutout_depth},0,0,{cutout_depth},{r_mag}}};')
            bot_cutout = tag; tag += 1

            lines.append(
                f'BooleanDifference({tag}) = {{ Volume{{{bot_plate_raw}}}; Delete; }}{{ Volume{{{bot_cutout}}}; Delete; }};'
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

        # =====================================================
        # H-TYPE (FIXED, NO FRAGMENTS, NO BROKEN IDS)
        # =====================================================
        elif mtype == "h_type":

            m_dia   = g["m_dia"]
            m_thick = g["m_thick"]
            pole_t  = g.get("pole_thick", 0.0)
            gap     = g["gap"]
            yoke_w  = g["yoke_w"]
            yoke_t  = g["yoke_t"]
            cutout_depth = self._horizontal_yoke_cutout_depth(g)

            r = m_dia / 2.0
            z_gap = gap / 2.0
            eps = 1e-3

            magnet_ids = []
            steel_ids  = []

            # -----------------------------
            # MAGNETS (always valid standalone volumes)
            # -----------------------------
            z_top_mag = z_gap + pole_t + eps
            z_bot_mag = -z_gap - pole_t - m_thick - eps

            lines.append(f'Cylinder(10) = {{0,0,{z_top_mag},0,0,{m_thick},{r}}};')
            lines.append(f'Cylinder(11) = {{0,0,{z_bot_mag},0,0,{m_thick},{r}}};')
            magnet_ids = [10, 11]

            tag = 100

            # -----------------------------
            # POLES (NO BOOLEAN OPERATIONS)
            # -----------------------------
            if pole_t > 0:
                lines.append(f'Cylinder({tag}) = {{0,0,{z_gap+eps},0,0,{pole_t},{r}}};')
                steel_ids.append(tag)
                tag += 1

                lines.append(f'Cylinder({tag}) = {{0,0,{-z_gap-pole_t-eps},0,0,{pole_t},{r}}};')
                steel_ids.append(tag)
                tag += 1

            # -----------------------------
            # YOKE (DO NOT UNION OR FRAGMENT)
            # -----------------------------
            zmin = z_bot_mag - yoke_t
            zmax = z_top_mag + m_thick + yoke_t

            # left
            lines.append(f'Box({tag}) = {{{-r-yoke_t},{-yoke_w/2},{zmin},{yoke_t},{yoke_w},{zmax-zmin}}};')
            steel_ids.append(tag)
            tag += 1

            # right
            lines.append(f'Box({tag}) = {{{r},{-yoke_w/2},{zmin},{yoke_t},{yoke_w},{zmax-zmin}}};')
            steel_ids.append(tag)
            tag += 1

            # top
            lines.append(f'Box({tag}) = {{{-r},{-yoke_w/2},{z_top_mag+m_thick},{2*r},{yoke_w},{yoke_t}}};')
            top_bridge_raw = tag
            tag += 1

            lines.append(f'Cylinder({tag}) = {{0,0,{z_top_mag+m_thick},0,0,{cutout_depth},{r}}};')
            top_cutout = tag
            tag += 1

            lines.append(
                f'BooleanDifference({tag}) = {{ Volume{{{top_bridge_raw}}}; Delete; }}{{ Volume{{{top_cutout}}}; Delete; }};'
            )
            steel_ids.append(tag)
            tag += 1

            # bottom
            lines.append(f'Box({tag}) = {{{-r},{-yoke_w/2},{z_bot_mag-yoke_t},{2*r},{yoke_w},{yoke_t}}};')
            bot_bridge_raw = tag
            tag += 1

            lines.append(f'Cylinder({tag}) = {{0,0,{z_bot_mag-cutout_depth},0,0,{cutout_depth},{r}}};')
            bot_cutout = tag
            tag += 1

            lines.append(
                f'BooleanDifference({tag}) = {{ Volume{{{bot_bridge_raw}}}; Delete; }}{{ Volume{{{bot_cutout}}}; Delete; }};'
            )
            steel_ids.append(tag)
            tag += 1

            size = yoke_w + gap + m_thick + 0.5

        # =====================================================
        # HALBACH (UNCHANGED)
        # =====================================================
        elif mtype == "halbach":

            ring_radius   = g.get("ring_radius", 0.10)        # m, bore center to magnet center
            magnet_width  = g.get("magnet_width", 0.0254)     # m, tangential (1 inch default)
            magnet_depth  = g.get("magnet_depth", 0.0254)     # m, radial (1 inch default)
            magnet_length = g.get("magnet_length", 0.1016)    # m, axial (4 inch default)
            n             = int(g.get("segments", 32))

            magnet_ids = []
            tag = 10
            point_tag = 10000
            line_tag = 20000
            surface_tag = 30000
            loop_tag = 40000

            for i in range(n):

                theta = 2.0 * math.pi * i / n

                cx = ring_radius * math.cos(theta)
                cy = ring_radius * math.sin(theta)

                radial = (math.cos(theta), math.sin(theta))
                tangent = (-math.sin(theta), math.cos(theta))
                z0 = -magnet_length / 2.0
                z1 = magnet_length / 2.0

                corners = []
                for z in (z0, z1):
                    for sr, st in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                        x = (
                            cx
                            + sr * magnet_depth * radial[0] / 2.0
                            + st * magnet_width * tangent[0] / 2.0
                        )
                        y = (
                            cy
                            + sr * magnet_depth * radial[1] / 2.0
                            + st * magnet_width * tangent[1] / 2.0
                        )
                        corners.append((x, y, z))

                pts = list(range(point_tag, point_tag + 8))
                point_tag += 8
                for p, (x, y, z) in zip(pts, corners):
                    lines.append(f'Point({p}) = {{{x},{y},{z},0.01}};')

                line_defs = (
                    (pts[0], pts[1]), (pts[1], pts[2]),
                    (pts[2], pts[3]), (pts[3], pts[0]),
                    (pts[4], pts[5]), (pts[5], pts[6]),
                    (pts[6], pts[7]), (pts[7], pts[4]),
                    (pts[0], pts[4]), (pts[1], pts[5]),
                    (pts[2], pts[6]), (pts[3], pts[7]),
                )
                lns = list(range(line_tag, line_tag + 12))
                line_tag += 12
                for ln, (p0, p1) in zip(lns, line_defs):
                    lines.append(f'Line({ln}) = {{{p0},{p1}}};')

                surface_loops = (
                    (lns[0], lns[1], lns[2], lns[3]),
                    (lns[4], lns[5], lns[6], lns[7]),
                    (lns[0], lns[9], -lns[4], -lns[8]),
                    (lns[1], lns[10], -lns[5], -lns[9]),
                    (lns[2], lns[11], -lns[6], -lns[10]),
                    (lns[3], lns[8], -lns[7], -lns[11]),
                )
                surfs = list(range(surface_tag, surface_tag + 6))
                surface_tag += 6
                for surf, loop in zip(surfs, surface_loops):
                    lines.append(f'Curve Loop({loop_tag}) = {{{",".join(map(str, loop))}}};')
                    lines.append(f'Plane Surface({surf}) = {{{loop_tag}}};')
                    loop_tag += 1

                lines.append(f'Surface Loop({loop_tag}) = {{{",".join(map(str, surfs))}}};')
                lines.append(f'Volume({tag}) = {{{loop_tag}}};')
                loop_tag += 1

                magnet_ids.append(tag)
                tag += 1

            outer_r = ring_radius + magnet_depth / 2.0
            size = outer_r + magnet_length + 0.2

        else:
            raise ValueError(f"Unknown magnet type: {mtype}")

        # =====================================================
        # AIR BOX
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
        # FIELD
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
        # PHYSICAL GROUPS (CRITICAL FIX: ALWAYS AFTER GEOMETRY IS FINAL)
        # =====================================================
        lines.append(f'Physical Volume("Air") = {{{air_id}}};')

        if magnet_ids:
            if mtype == "halbach":
                for i, mid in enumerate(magnet_ids):
                    lines.append(f'Physical Volume("Magnet_{i:02d}") = {{{mid}}};')
            else:
                lines.append(f'Physical Volume("Magnets") = {{{",".join(map(str, magnet_ids))}}};')

        if steel_ids:
            lines.append(f'Physical Volume("Steel_Parts") = {{{",".join(map(str, steel_ids))}}};')

        if mtype != "halbach":
            lines.append("Coherence;")


        txt = "\n".join(lines)

        folder = os.path.dirname(filename)
        if folder and not os.path.exists(folder):
            os.makedirs(folder)

        with open(filename, "w") as f:
            f.write(txt)

        print(f"[Magnet] GEO exported: {filename}")
        return filename
