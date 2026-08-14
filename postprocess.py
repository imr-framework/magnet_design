import numpy as np
import pyvista as pv


class PostProcess:
    """
    Robust MRI + Elmer postprocessing layer (debug-stable version)

    Key improvements:
    - explicit DSV center control
    - robust auto-centering (weighted centroid of high-field region)
    - safer field resolution
    - reproducible DSV extraction
    """

    # ======================================================
    def __init__(self, vtu_file, mesh_file, sif_file=None, debug=True):

        self.vtu_file = vtu_file
        self.sif_file = sif_file
        self.mesh_file = mesh_file
        self.debug = debug

        self.mesh = None
        self.sif_text = None

        self.dsv = None
        self.dsv_radius = None
        self.dsv_center = None

        self.intent = {}
        

    # ======================================================
    # LOAD VTU
    # ======================================================
    def load(self):

        self.mesh = pv.read(self.vtu_file)

        if self.debug:
            print("\n[PostProcess] Loaded VTU:", self.vtu_file)
            print("[PostProcess] Point fields:", list(self.mesh.point_data.keys()))
            print("[PostProcess] Cell fields :", list(self.mesh.cell_data.keys()))

        return self

    # ======================================================
    # LOAD SIF
    # ======================================================
    def load_sif(self):

        if not self.sif_file:
            return self

        with open(self.sif_file, "r") as f:
            self.sif_text = f.read().lower()

        self.intent = {
            "B": "magnetic flux density" in self.sif_text,
            "H": "magnetic field strength" in self.sif_text,
        }

        if self.debug:
            print("\n[PostProcess] Loaded SIF:", self.sif_file)
            print("[PostProcess] Intent:", self.intent)

        return self

    # ======================================================
    # FIELD RESOLVER (MORE DETERMINISTIC)
    # ======================================================
    def _resolve_field(self, preferred="magnetic flux density"):

        candidates = []

        if self.intent.get("B"):
            candidates.append("magnetic flux density")
        if self.intent.get("H"):
            candidates.append("magnetic field strength")

        if preferred:
            candidates.append(preferred)

        candidates += [
            "magnetic flux density",
            "magnetic field strength",
            "B",
            "H"
        ]

        # deterministic search: point_data first, then cell_data
        containers = [self.mesh.point_data, self.mesh.cell_data]

        for c in candidates:
            if not c:
                continue

            c_low = c.lower()

            # exact match first
            for container in containers:
                for k in container.keys():
                    if k.lower() == c_low:
                        return k

            # partial match fallback
            for container in containers:
                for k in container.keys():
                    if c_low in k.lower():
                        return k

        raise ValueError(
            f"No usable field found. Available point_data={list(self.mesh.point_data.keys())}, "
            f"cell_data={list(self.mesh.cell_data.keys())}"
        )

    # ======================================================
    # ROBUST AUTO CENTER (FIXED)
    # ======================================================
    def _auto_center(self, top_fraction=0.02):

        field = self._resolve_field()

        B = self.mesh[field]

        if B.ndim == 2 and B.shape[1] == 3:
            Bmag = np.linalg.norm(B, axis=1)
        else:
            Bmag = B

        # take top high-field region
        threshold = np.quantile(Bmag, 1 - top_fraction)
        mask = Bmag >= threshold

        pts = self.mesh.points[mask]
        vals = Bmag[mask]

        if len(pts) == 0:
            raise ValueError("Auto-center failed: empty high-field region")

        weights = vals / (np.sum(vals) + 1e-12)
        center = np.sum(pts * weights[:, None], axis=0)

        if self.debug:
            print("[PostProcess] Auto DSV center (weighted):", center)
            print("[PostProcess] High-field points used:", len(pts))

        return center

    # ======================================================
    # DEFINE DSV (CONTROLLED + STABLE)
    # ======================================================
    def define_dsv(self, radius, center=None, center_mode="auto"):

        if self.mesh is None:
            self.load()

        self.dsv_radius = float(radius)

        # -----------------------------
        # center logic
        # -----------------------------
        if center is not None:
            self.dsv_center = np.array(center, dtype=float)

            if self.debug:
                print("[PostProcess] DSV center (user):", self.dsv_center)

        else:
            if center_mode == "auto":
                self.dsv_center = np.array(self._auto_center(), dtype=float)

            elif center_mode == "none":
                raise ValueError("center is None and center_mode='none'")

            else:
                raise ValueError(f"Unknown center_mode: {center_mode}")

            if self.debug:
                print("[PostProcess] DSV center (auto):", self.dsv_center)

        # -----------------------------
        # DSV extraction
        # -----------------------------
        pts = self.mesh.points
        dist = np.linalg.norm(pts - self.dsv_center, axis=1)

        mask = dist <= self.dsv_radius
        n = np.sum(mask)

        if self.debug:
            print("[PostProcess] DSV radius :", self.dsv_radius)
            print("[PostProcess] Points in DSV:", n)

        if n == 0:
            raise ValueError("DSV is empty. Increase radius or check scaling.")

        self.dsv = self.mesh.extract_points(mask, adjacent_cells=True)

        return self

    # ======================================================
    # ANALYSIS
    # ======================================================
    def analyze(self, field="magnetic flux density"):

        if self.dsv is None:
            raise RuntimeError("Call define_dsv() first")

        field_name = self._resolve_field(field)

        values = self.dsv[field_name]

        if values.ndim == 2 and values.shape[1] == 3:
            values = np.linalg.norm(values, axis=1)

        stats = {
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "ppm": float((np.std(values) / np.mean(values)) * 1e6),
        }

        self._print(stats, field_name)

        return stats

    # ======================================================
    # VISUALIZATION
    # ======================================================
    def visualize(self, field="magnetic flux density", mode="dsv", mean_window=0.05):

        if self.mesh is None:
            self.load()

        field_name = self._resolve_field(field)
        p = pv.Plotter()

        # -----------------------------------------
        # MODE 1: FULL DOMAIN
        # -----------------------------------------
        if mode == "full":

            data = self.mesh[field_name]

            if data.ndim == 2 and data.shape[1] == 3:
                scalar = "|B|"
                self.mesh[scalar] = np.linalg.norm(data, axis=1)
            else:
                scalar = field_name

            values = self.mesh[scalar]
            vmin, vmax = float(np.min(values)), float(np.max(values))

            self.mesh.set_active_scalars(scalar)

            actor = p.add_mesh(
                self.mesh,
                scalars=scalar,
                cmap="jet",
                clim=[vmin, vmax],
                show_scalar_bar=False
            )

            actor.mapper.scalar_range = (vmin, vmax)

        # -----------------------------------------
        # MODE 2: DSV
        # -----------------------------------------
        elif mode in ["dsv", "dsv_with_magnet"]:

            if self.dsv is None:
                raise RuntimeError("Call define_dsv() before DSV visualization")

            data = self.dsv[field_name]

            if data.ndim == 2 and data.shape[1] == 3:
                scalar = "|B|"
                self.dsv[scalar] = np.linalg.norm(data, axis=1)
            else:
                scalar = field_name

            values = self.dsv[scalar]
            mean_val = float(np.mean(values))

            vmin = mean_val * (1.0 - mean_window)
            vmax = mean_val * (1.0 + mean_window)

            # ---------------------------
            # DSV Sphere
            # ---------------------------
            sphere = pv.Sphere(
                radius=self.dsv_radius,
                center=self.dsv_center,
                theta_resolution=120,
                phi_resolution=120
            )

            sampled = sphere.sample(self.dsv)
            sampled.set_active_scalars(scalar)

            actor = p.add_mesh(
                sampled,
                scalars=scalar,
                cmap="jet",
                clim=[vmin, vmax],
                smooth_shading=True,
                show_scalar_bar=False
            )

            actor.mapper.scalar_range = (vmin, vmax)

            # wireframe sphere
            wire = pv.Sphere(
                radius=self.dsv_radius,
                center=self.dsv_center,
                theta_resolution=40,
                phi_resolution=40
            )
            p.add_mesh(wire, style="wireframe", color="black", line_width=1)


            # =====================================================
            # ADD MAGNET GEOMETRY FROM THE RESULT VTU
            # =====================================================
            if mode == "dsv_with_magnet":

                if "GeometryIds" in self.mesh.cell_data:
                    phys = self.mesh.cell_data["GeometryIds"]

                    # Air is physical body 1 in the generated Elmer meshes.
                    structure = self.mesh.extract_cells(phys != 1)
                    structure_phys = structure.cell_data.get("GeometryIds", np.array([]))

                    if structure.n_cells > 0:
                        split_magnet_bodies = np.any(structure_phys > 3)

                        if split_magnet_bodies:
                            p.add_mesh(
                                structure,
                                color="magenta",
                                opacity=0.45,
                                label="magnet segments"
                            )

                        # H/C workflows keep magnets at id 2 and steel at id 3.
                        elif np.any(structure_phys == 2):
                            magnet = structure.extract_cells(structure_phys == 2)
                            if magnet.n_cells > 0:
                                p.add_mesh(
                                    magnet,
                                    color="magenta",
                                    opacity=0.6,
                                    label="magnet"
                                )

                        if not split_magnet_bodies and np.any(structure_phys == 3):
                            steel = structure.extract_cells(structure_phys == 3)
                            if steel.n_cells > 0:
                                p.add_mesh(
                                    steel,
                                    color="gray",
                                    opacity=0.4,
                                    label="steel"
                                )

                        other_structure = (
                            ~np.isin(structure_phys, [2, 3])
                            if not split_magnet_bodies
                            else np.zeros_like(structure_phys, dtype=bool)
                        )
                        if np.any(other_structure):
                            other = structure.extract_cells(other_structure)
                            if other.n_cells > 0:
                                p.add_mesh(
                                    other,
                                    color="magenta",
                                    opacity=0.45,
                                    label="magnet segments"
                                )
                    elif self.debug:
                        print("[PostProcess] No non-air cells found for magnet overlay")

                elif self.debug:
                    print("[PostProcess] Skipping magnet overlay: GeometryIds missing from VTU")

        else:
            raise ValueError("mode must be 'full', 'dsv', or 'dsv_with_magnet'")

        # -----------------------------------------
        # AXES + GRID
        # -----------------------------------------
        # p.add_axes()

        p.show_bounds(
            grid="front",
            location="outer",
            all_edges=True,

            show_xlabels=False,
            show_ylabels=False,
            show_zlabels=False,


            # xlabel="X",
            # ylabel="Y",
            # zlabel="Z"

            xtitle= "",
            ytitle= "",
            ztitle= "",
        )

        # -----------------------------------------
        # SINGLE SCALAR BAR
        # -----------------------------------------
        if scalar == "|B|":
            scalar = "B (T)"
        p.add_scalar_bar(
            title=scalar,
            mapper=actor.mapper,
            vertical=True,
            position_x=0.88,
            position_y=0.15,
            width=0.08,
            height=0.7,
            title_font_size=14,
            label_font_size=12
        )

        p.show()
    # ======================================================
    # PRINT
    # ======================================================
    def _print(self, stats, field):

        print("\n" + "=" * 60)
        print(f"📊 MRI DSV ANALYSIS → {field}")
        print("=" * 60)

        if self.dsv_radius:
            print(f"DSV radius : {self.dsv_radius}")
            print(f"Center     : {self.dsv_center.tolist()}")
            print("-" * 60)

        print(f"Min   : {stats['min']:.6f}")
        print(f"Max   : {stats['max']:.6f}")
        print(f"Mean  : {stats['mean']:.6f}")
        print(f"Std   : {stats['std']:.6f}")
        print(f"PPM   : {stats['ppm']:.2f}")

        print("=" * 60 + "\n")
