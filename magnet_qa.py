import numpy as np
import pyvista as pv


class MagnetQA:
    """
    MRI QA + shim analysis engine for Elmer simulations.

    Inputs:
    - VTU field solution
    - optional SIF metadata

    Outputs:
    - B0 homogeneity metrics (ppm)
    - shim decomposition (linear + quadratic trends)
    - DSV-based field quality assessment
    """

    # ======================================================
    # INIT
    # ======================================================
    def __init__(self, vtu_file, sif_file=None, debug=True):

        self.vtu_file = vtu_file
        self.sif_file = sif_file
        self.debug = debug

        self.mesh = None
        self.points = None
        self.B = None

        self.dsv_radius = None
        self.dsv_center = np.array([0.0, 0.0, 0.0])

    # ======================================================
    # LOAD DATA
    # ======================================================
    def load(self):

        self.mesh = pv.read(self.vtu_file)
        self.points = self.mesh.points

        self.B = self._get_B_field()

        if self.debug:
            print("[MRIQA] Loaded VTU:", self.vtu_file)
            print("[MRIQA] Points:", len(self.points))

        return self

    # ======================================================
    # EXTRACT B FIELD
    # ======================================================
    def _get_B_field(self):

        candidates = [
            "Magnetic Flux Density",
            "magnetic flux density",
            "B",
            "MagneticFieldStrength"
        ]

        for c in candidates:
            if c in self.mesh.array_names:
                B = self.mesh[c]

                if B.ndim == 2 and B.shape[1] == 3:
                    return B

        raise ValueError("No magnetic field found in VTU")

    # ======================================================
    # DEFINE DSV (SPHERE)
    # ======================================================
    def define_dsv(self, radius, center=(0, 0, 0)):

        self.dsv_radius = float(radius)
        self.dsv_center = np.array(center)

        r = np.linalg.norm(self.points - self.dsv_center, axis=1)
        mask = r <= self.dsv_radius

        self.idx = mask
        self.points_dsv = self.points[mask]
        self.B_dsv = self.B[mask]

        if self.debug:
            print("[MRIQA] DSV points:", len(self.points_dsv))

        return self

    # ======================================================
    # BASIC QA METRICS
    # ======================================================
    def qa_metrics(self):

        Bmag = np.linalg.norm(self.B_dsv, axis=1)

        B0 = np.mean(Bmag)
        std = np.std(Bmag)

        ppm = (std / B0) * 1e6

        results = {
            "B0_mean_T": float(B0),
            "B_std_T": float(std),
            "homogeneity_ppm": float(ppm),
            "min_T": float(np.min(Bmag)),
            "max_T": float(np.max(Bmag)),
        }

        self._print_basic(results)

        return results

    # ======================================================
    # SHIM ANALYSIS (LOW ORDER FIELD MODEL)
    # ======================================================
    def shim_analysis(self):

        x, y, z = self.points_dsv.T
        Bz = self.B_dsv[:, 2]  # axial field (MRI-relevant)

        # normalize coordinates
        x = x - np.mean(x)
        y = y - np.mean(y)
        z = z - np.mean(z)

        # design matrix: linear + quadratic terms
        A = np.column_stack([
            np.ones_like(x),
            x, y, z,         # linear shims
            x**2, y**2, z**2 # second order
        ])

        coeffs, *_ = np.linalg.lstsq(A, Bz, rcond=None)

        shim = {
            "B0": coeffs[0],
            "X": coeffs[1],
            "Y": coeffs[2],
            "Z": coeffs[3],
            "X2": coeffs[4],
            "Y2": coeffs[5],
            "Z2": coeffs[6],
        }

        self._print_shim(shim)

        return shim

    # ======================================================
    # REPORTS
    # ======================================================
    def _print_basic(self, r):

        print("\n" + "=" * 60)
        print("📊 MRI QA METRICS")
        print("=" * 60)
        print(f"B0 mean        : {r['B0_mean_T']:.6f} T")
        print(f"Std deviation  : {r['B_std_T']:.6f} T")
        print(f"Homogeneity    : {r['homogeneity_ppm']:.2f} ppm")
        print(f"Min / Max      : {r['min_T']:.6f} / {r['max_T']:.6f}")
        print("=" * 60 + "\n")

    def _print_shim(self, s):

        print("\n" + "=" * 60)
        print("🧲 SHIM DECOMPOSITION (LOW-ORDER)")
        print("=" * 60)

        print(f"B0   : {s['B0']:.6e}")
        print(f"X    : {s['X']:.6e}")
        print(f"Y    : {s['Y']:.6e}")
        print(f"Z    : {s['Z']:.6e}")
        print(f"X2   : {s['X2']:.6e}")
        print(f"Y2   : {s['Y2']:.6e}")
        print(f"Z2   : {s['Z2']:.6e}")

        print("=" * 60 + "\n")