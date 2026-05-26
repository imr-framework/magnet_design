from magnet import Magnet
from postprocess import PostProcess
from simulator import Simulator
from utils import *


# Step 1 - Read the scanner configution and generate STEP files
yaml_path = "./scanner_configs/scanner_halbach.yaml"
yaml_config = load_yaml_config(yaml_path)
out_dir = "./Halbach_magnet"
mesh_dir = "./Halbach_magnet/mesh"
geo_file = "halbach_magnet.geo"
msh_file = "mesh.msh"
sif_file = "case.sif"

#----------------------------------------------------
# STEP 1 - Geometry creation and meshing using Gmsh
#----------------------------------------------------
halbach_magnet = Magnet(yaml_path)
geo = halbach_magnet.export_geo(os.path.join(out_dir, geo_file))
halbach_magnet.preview_geo(geo)
# step = halbach_magnet.export_step()
halbach_magnet.generate_mesh(os.path.join(out_dir, geo_file), os.path.join(out_dir, msh_file))
halbach_magnet.finalize()



#------------------------------------------------
# Step 2 - Simulation using Elmer FEM solver
#------------------------------------------------
sim = Simulator(os.path.join(out_dir, msh_file), yaml_cfg=yaml_config, debug=True)
sim.run_elmergrid(mesh_file = os.path.join(out_dir, msh_file), out_dir=mesh_dir)
sim.create_sif_from_geo_yaml(mesh_dir = mesh_dir, out_dir = out_dir, yaml_cfg=yaml_config,sif_name="case.sif")
sim.run_elmer(out_dir=out_dir, sif_name=sif_file)


# # Step 3 - Visualize, Analyze results and iterate on design if needed
vtu_path = os.path.join(mesh_dir, "case_t0001.vtu")
sif_path = os.path.join(out_dir, sif_file)
pp = PostProcess(
    vtu_file=vtu_path,
    sif_file=sif_path,
    mesh_file = os.path.join(out_dir, msh_file),
).load().load_sif()

pp.define_dsv(radius=0.05, center = [0.0, 0.0, 0.0], center_mode="none") # Adjust radius and center as needed
pp.analyze("B")
pp.visualize("B", mode="dsv_with_magnet")