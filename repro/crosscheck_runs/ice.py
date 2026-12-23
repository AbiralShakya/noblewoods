# Made the stored results of repro/simulator_crosscheck.py. Run from the repository root; tools and scratch files are at /tmp/c2t-check.
"""3D-ICE on the slab of data/hotspot/check_spreading.json: a 2 x 2 mm, 10 W source under 10 x 10 x 0.5 mm of silicon."""
import json, os, subprocess
os.makedirs("/tmp/c2t-check/work/ice", exist_ok=True); os.chdir("/tmp/c2t-check/work/ice")
EX = {"centred_2mm": ((4, 4), 29.2313, 34.984), "corner_2mm": ((1, 1), 34.7298, 40.4804)}
HS = {"centred_2mm": (29.345, 35.05), "corner_2mm": (34.87, 40.57)}
out = []
for name, ((x, y), mean, hottest) in EX.items():
    for cell in (200, 100):
        for n in (4, 16):
            open("f.flp", "w").write(f"src :\n  position {x*1000}, {y*1000} ;\n  dimension 2000, 2000 ;\n  power values 10 ;\n")
            layers = "".join(f"   layer {(500 - 2) / n:.4f} SI ;\n" for _ in range(n))
            open("s.stk", "w").write(f"""material SI :
   thermal conductivity 1.19e-4 ;
   volumetric heat capacity 1.628e-12 ;
top heat sink :
   heat transfer coefficient 2.0e-8 ;
   temperature 300 ;
dimensions :
   chip length 10000, width 10000 ;
   cell length {cell}, width {cell} ;
   non-uniform false;
die D :
{layers}   source 2 SI ;
stack:
   die A D floorplan "./f.flp" ;
solver:
   steady ;
   initial temperature 300.0 ;
   numofcores 1 ;
output:
   Tflp ( A, "m.txt", average, final ) ;
   Tflp ( A, "x.txt", maximum, final ) ;
""")
            subprocess.run(["/tmp/c2t-check/src/3d-ice/bin/3D-ICE-Emulator", "s.stk"], check=True, capture_output=True)
            m, t = (float(open(f).read().split()[-1]) - 300 for f in ("m.txt", "x.txt"))
            out.append(dict(source=name, cell_um=cell, sublayers=n, exact_mean_c=mean, exact_max_at_cell_c=hottest, ice_mean_c=m, ice_max_c=t,
                            hotspot_mean_c=HS[name][0], hotspot_max_c=HS[name][1]))
json.dump(out, open("/tmp/c2t-check/work/ice.json", "w"), indent=1)
