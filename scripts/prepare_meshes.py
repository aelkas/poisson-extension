import sys, numpy as np, trimesh, igl, scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
src, out, target = sys.argv[1], sys.argv[2], int(sys.argv[3])
m = trimesh.load(src, process=True)
parts = m.split(only_watertight=False)
m = max(parts, key=lambda p: len(p.faces))           # largest connected piece
trimesh.repair.fill_holes(m)
V, F = np.asarray(m.vertices, float), np.asarray(m.faces, np.int64)
print("input", V.shape, F.shape, "watertight", m.is_watertight, "euler", m.euler_number)
# manifold-preserving edge-collapse decimation (libigl)
Vd, Fd, J, I = igl.decimate(V, F, 2 * target - 4 + 2 * (2 - m.euler_number))
Vd, Fd = np.asarray(Vd, float), np.asarray(Fd, np.int64)
m2 = trimesh.Trimesh(Vd, Fd, process=True); m2.remove_unreferenced_vertices()
Vd, Fd = np.asarray(m2.vertices, float), np.asarray(m2.faces, np.int64)
Vd = Vd - Vd.mean(0)
Vd *= np.sqrt(4 * np.pi / (0.5 * igl.doublearea(Vd, Fd).sum()))
m2 = trimesh.Trimesh(Vd, Fd, process=False)
ang = np.degrees(igl.internal_angles(Vd, Fd))
C = igl.cotmatrix(Vd, Fd); off = (C - sp.diags(C.diagonal())).tocoo()
print(f"out |V|={len(Vd)} |F|={len(Fd)} watertight={m2.is_watertight} edge_manifold={igl.is_edge_manifold(Fd)[0]} "
      f"euler={m2.euler_number} genus={(2-m2.euler_number)//2} min_angle={ang.min():.2f} angles<5deg={100*(ang<5).mean():.2f}% "
      f"neg_cot_weights={(off.data<0).mean()*100:.1f}% area_min/mean={igl.doublearea(Vd,Fd).min()/igl.doublearea(Vd,Fd).mean():.3g}")
m2.export(out)
