import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import gmsh

from postprocess import PostProcess
from simulator import Simulator
from utils import load_yaml_config


def _quote_geo_path(path):
    return os.path.abspath(path).replace("\\", "\\\\").replace('"', '\\"')


def _run_gmsh(gmsh_bin, *args):
    gmsh_path = shutil.which(gmsh_bin) or gmsh_bin
    cmd = [gmsh_path, *args]

    try:
        with open(gmsh_path, "r", errors="ignore") as f:
            head = f.read(256)
        if "import gmsh" in head and "python" in head.splitlines()[0].lower():
            cmd = [sys.executable, gmsh_path, *args]
    except (OSError, IndexError):
        pass

    subprocess.run(cmd, check=True)


def _as_list(value):
    if value is None:
        return []
    if isinstance(value, (str, os.PathLike)):
        return [str(value)]
    return [str(v) for v in value]


def _step_files_in(step_dir):
    root = Path(step_dir)
    if not root.exists():
        raise FileNotFoundError(f"STEP directory not found: {step_dir}")

    files = []
    for suffix in ("*.step", "*.stp", "*.STEP", "*.STP"):
        files.extend(root.glob(suffix))

    return sorted({p.resolve() for p in files})


def _step_representation_kinds(step_file):
    with open(step_file, "r", errors="ignore") as f:
        text = f.read()

    patterns = [
        "MANIFOLD_SOLID_BREP",
        "ADVANCED_BREP_SHAPE_REPRESENTATION",
        "FACETED_BREP_SHAPE_REPRESENTATION",
        "SHELL_BASED_SURFACE_MODEL",
        "GEOMETRICALLY_BOUNDED_WIREFRAME_SHAPE_REPRESENTATION",
        "GEOMETRIC_CURVE_SET",
    ]

    return [pattern for pattern in patterns if pattern in text]


def _step_cartesian_point_bounds(step_file):
    number = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?"
    point_re = re.compile(
        r"CARTESIAN_POINT\s*\([^()]*\(\s*"
        rf"({number})\s*,\s*({number})\s*,\s*({number})\s*"
        r"\)",
        re.IGNORECASE,
    )

    pts = []
    with open(step_file, "r", errors="ignore") as f:
        for line in f:
            match = point_re.search(line)
            if match:
                pts.append(tuple(float(v) for v in match.groups()))

    if not pts:
        return None

    xs, ys, zs = zip(*pts)
    return min(xs), min(ys), min(zs), max(xs), max(ys), max(zs)


def _classify_step_file(path):
    name = path.stem.lower().replace("_", " ").replace("-", " ")

    if "magnet" in name or "ndfeb" in name or "pm" in name:
        return "magnet"

    if "pole" in name:
        return "pole"

    if "yoke" in name or "toke" in name or "steel" in name or "iron" in name:
        return "yoke"

    return None


def discover_step_parts(step_dir):
    parts = {"yoke": [], "pole": [], "magnet": []}

    for step_file in _step_files_in(step_dir):
        kind = _classify_step_file(step_file)
        if kind is not None:
            parts[kind].append(str(step_file))

    missing = [name for name, files in parts.items() if not files]
    if missing:
        found = "\n  ".join(str(p) for p in _step_files_in(step_dir)) or "(none)"
        raise FileNotFoundError(
            "Could not infer STEP files for: "
            + ", ".join(missing)
            + f"\nFiles found in {step_dir}:\n  {found}\n"
            "Use --yoke-step, --pole-step, and --magnet-step to specify them explicitly."
        )

    return parts


def _describe_step_import_failure(step_files):
    lines = [
        "Gmsh did not find any closed 3D volumes in the STEP files.",
        "",
        "Per-file STEP representation check:",
    ]

    for step_file in step_files:
        kinds = _step_representation_kinds(step_file)
        bounds = _step_cartesian_point_bounds(step_file)
        kind_text = ", ".join(kinds) if kinds else "no known B-Rep/wireframe marker found"
        lines.append(f"  - {step_file}: {kind_text}")
        if bounds is not None:
            xmin, ymin, zmin, xmax, ymax, zmax = bounds
            lines.append(
                "    point bounds: "
                f"X[{xmin:g}, {xmax:g}] "
                f"Y[{ymin:g}, {ymax:g}] "
                f"Z[{zmin:g}, {zmax:g}]"
            )

    if any(
        "GEOMETRICALLY_BOUNDED_WIREFRAME_SHAPE_REPRESENTATION"
        in _step_representation_kinds(step_file)
        for step_file in step_files
    ):
        lines += [
            "",
            "These look like SolidWorks wireframe/curve STEP exports. "
            "They need to be re-exported as solid bodies for this FEM workflow.",
            "In SolidWorks, export the part bodies as STEP AP214/AP242 with solids/surfaces, "
            "not 3D curves or wireframe geometry.",
        ]

    return "\n".join(lines)


def _step_bounds(step_files):
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("step_bounds")

    try:
        for step_file in step_files:
            gmsh.model.occ.importShapes(os.path.abspath(step_file))

        gmsh.model.occ.synchronize()
        volumes = gmsh.model.getEntities(3)

        if not volumes:
            gmsh.model.occ.healShapes(
                [],
                tolerance=1e-6,
                fixDegenerated=True,
                fixSmallEdges=True,
                fixSmallFaces=True,
                sewFaces=True,
                makeSolids=True,
            )
            gmsh.model.occ.synchronize()
            volumes = gmsh.model.getEntities(3)

        if not volumes:
            raise RuntimeError(_describe_step_import_failure(step_files))

        bounds = [gmsh.model.getBoundingBox(dim, tag) for dim, tag in volumes]
        xmin = min(b[0] for b in bounds)
        ymin = min(b[1] for b in bounds)
        zmin = min(b[2] for b in bounds)
        xmax = max(b[3] for b in bounds)
        ymax = max(b[4] for b in bounds)
        zmax = max(b[5] for b in bounds)

        return xmin, ymin, zmin, xmax, ymax, zmax

    finally:
        gmsh.finalize()


def _shape_from_files_array(name, step_files):
    lines = [f"{name}[] = {{}};"]
    for idx, step_file in enumerate(_as_list(step_files)):
        tmp = f"{name}_{idx}"
        lines.append(f'{tmp}[] = ShapeFromFile("{_quote_geo_path(step_file)}");')
        lines.append(f"{name}[] += {{{tmp}[]}};")
    return lines


def write_geo_from_step_parts(
    yoke_step,
    pole_step,
    magnet_step,
    geo_file,
    air_padding=0.25,
    dsv_radius=0.05,
    mesh_min=0.003,
    mesh_max=0.05,
):
    yoke_steps = _as_list(yoke_step)
    pole_steps = _as_list(pole_step)
    magnet_steps = _as_list(magnet_step)

    xmin, ymin, zmin, xmax, ymax, zmax = _step_bounds(
        yoke_steps + pole_steps + magnet_steps
    )

    dx = xmax - xmin
    dy = ymax - ymin
    dz = zmax - zmin
    pad = max(float(air_padding), 0.1 * max(dx, dy, dz), mesh_max)

    ax = xmin - pad
    ay = ymin - pad
    az = zmin - pad
    sx = dx + 2.0 * pad
    sy = dy + 2.0 * pad
    sz = dz + 2.0 * pad

    lines = [
        'SetFactory("OpenCASCADE");',
        "Geometry.OCCImportLabels = 1;",
        f"Mesh.CharacteristicLengthMin = {mesh_min};",
        f"Mesh.CharacteristicLengthMax = {mesh_max};",
        "Mesh.MeshSizeFromCurvature = 25;",
        "Mesh.Algorithm3D = 10;",
        "",
        *_shape_from_files_array("yoke", yoke_steps),
        *_shape_from_files_array("pole", pole_steps),
        *_shape_from_files_array("magnet", magnet_steps),
        "",
        f"Box(1000) = {{{ax},{ay},{az},{sx},{sy},{sz}}};",
        (
            "air[] = BooleanDifference "
            "{ Volume{1000}; Delete; }"
            "{ Volume{yoke[], pole[], magnet[]}; };"
        ),
        "",
        "Field[1] = Ball;",
        f"Field[1].XCenter = {(xmin + xmax) / 2.0};",
        f"Field[1].YCenter = {(ymin + ymax) / 2.0};",
        f"Field[1].ZCenter = {(zmin + zmax) / 2.0};",
        f"Field[1].Radius = {dsv_radius};",
        f"Field[1].VIn = {mesh_min};",
        f"Field[1].VOut = {mesh_max};",
        "Background Field = 1;",
        "",
        'Physical Volume("Air") = {air[]};',
        'Physical Volume("Magnets") = {magnet[]};',
        'Physical Volume("Steel_Parts") = {yoke[], pole[]};',
        "",
    ]

    os.makedirs(os.path.dirname(os.path.abspath(geo_file)), exist_ok=True)
    with open(geo_file, "w") as f:
        f.write("\n".join(lines))

    print(f"[STEP Demo] GEO exported: {geo_file}")
    return geo_file


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Import yoke, pole-piece, and magnet STEP files into a Gmsh .geo, "
            "then run the existing magnet_design Elmer workflow."
        )
    )
    parser.add_argument(
        "--step-dir",
        default="./step_dir",
        help="Directory used for automatic STEP discovery when explicit paths are omitted",
    )
    parser.add_argument(
        "--yoke-step",
        action="append",
        help="STEP file for a yoke/steel part. May be passed multiple times.",
    )
    parser.add_argument(
        "--pole-step",
        action="append",
        help="STEP file for a pole piece. May be passed multiple times.",
    )
    parser.add_argument(
        "--magnet-step",
        action="append",
        help="STEP file for a magnet part. May be passed multiple times.",
    )
    parser.add_argument(
        "--yaml",
        default="./scanner_configs/scanner_c_type.yaml",
        help="YAML config used for magnetization and solver settings",
    )
    parser.add_argument("--out-dir", default="./STEP_magnet")
    parser.add_argument("--geo-file", default="step_import_magnet.geo")
    parser.add_argument("--msh-file", default="mesh.msh")
    parser.add_argument("--sif-file", default="case.sif")
    parser.add_argument("--air-padding", type=float, default=0.25)
    parser.add_argument("--dsv-radius", type=float, default=0.05)
    parser.add_argument("--dsv-center", type=float, nargs=3, default=[0.0, 0.0, 0.0])
    parser.add_argument("--mesh-min", type=float, default=0.003)
    parser.add_argument("--mesh-max", type=float, default=0.05)
    parser.add_argument("--gmsh-bin", default=os.environ.get("GMSH", "gmsh"))
    parser.add_argument("--keep-existing", action="store_true")
    parser.add_argument("--preview-geo", action="store_true")
    parser.add_argument("--geo-only", action="store_true")
    parser.add_argument("--no-visualize", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    yaml_config = load_yaml_config(args.yaml)

    if args.yoke_step or args.pole_step or args.magnet_step:
        if not (args.yoke_step and args.pole_step and args.magnet_step):
            raise ValueError(
                "When specifying STEP files manually, provide all three: "
                "--yoke-step, --pole-step, and --magnet-step."
            )
        step_parts = {
            "yoke": args.yoke_step,
            "pole": args.pole_step,
            "magnet": args.magnet_step,
        }
    else:
        step_parts = discover_step_parts(args.step_dir)

    print("[STEP Demo] Using STEP parts:", flush=True)
    for kind, files in step_parts.items():
        for step_file in files:
            print(f"  {kind:6s}: {step_file}", flush=True)

    if os.path.exists(args.out_dir) and not args.keep_existing:
        shutil.rmtree(args.out_dir)
    os.makedirs(args.out_dir, exist_ok=True)

    mesh_dir = os.path.join(args.out_dir, "mesh")
    geo_path = os.path.join(args.out_dir, args.geo_file)
    msh_path = os.path.join(args.out_dir, args.msh_file)
    sif_path = os.path.join(args.out_dir, args.sif_file)

    write_geo_from_step_parts(
        yoke_step=step_parts["yoke"],
        pole_step=step_parts["pole"],
        magnet_step=step_parts["magnet"],
        geo_file=geo_path,
        air_padding=args.air_padding,
        dsv_radius=args.dsv_radius,
        mesh_min=args.mesh_min,
        mesh_max=args.mesh_max,
    )

    if args.geo_only:
        return

    if args.preview_geo:
        _run_gmsh(args.gmsh_bin, geo_path)

    _run_gmsh(args.gmsh_bin, geo_path, "-3", "-o", msh_path)

    sim = Simulator(msh_path, yaml_cfg=yaml_config, debug=True)
    sim.run_elmergrid(mesh_file=msh_path, out_dir=mesh_dir)
    sim.create_sif_from_geo_yaml(
        mesh_dir=mesh_dir,
        out_dir=args.out_dir,
        yaml_cfg=yaml_config,
        sif_name=args.sif_file,
    )
    sim.run_elmer(out_dir=args.out_dir, sif_name=args.sif_file)

    vtu_path = os.path.join(mesh_dir, "case_t0001.vtu")
    pp = PostProcess(
        vtu_file=vtu_path,
        sif_file=sif_path,
        mesh_file=msh_path,
    ).load().load_sif()

    pp.define_dsv(radius=args.dsv_radius, center=args.dsv_center, center_mode="none")
    pp.analyze("B")

    if not args.no_visualize:
        pp.visualize("B", mode="dsv_with_magnet")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"[STEP Demo] ERROR:\n{exc}", file=sys.stderr)
        sys.exit(1)
