
import subprocess

def run_sim(sif_file = "case.sif"):
    subprocess.run(["gmsh", "c_magnet.geo", "-3", "-o", "c_magnet.msh"])
    subprocess.run(["ElmerGrid", "14", "2", "c_magnet.msh"])
    subprocess.run(["ElmerSolver", "case.sif"])
    subprocess.run(["paraview", './mesh/' + sif_file[:-4] + "_t0001.vtu"])

if __name__ == "__main__":
    run_sim('case.sif')
