# One corner for every block

Write-up: `docs/results/one_corner.md`. Predictions: `predictions.md`. Outputs of these runs: `results/`.

Inputs that are not in this repository, put in one work folder W:

- `typ.lib`, `cells.cdl`: NanGate45, from the `openroad/orfs` image (`flow/platforms/nangate45`). `slow.lib`, `fast.lib`: OpenROAD `test/Nangate45/Nangate45_{slow,fast}.lib`.
- `cells.v`: `python physical/openroad/sim/lib2verilog.py typ.lib cells.v --specify --skip-unsupported`.
- `hf.v` and its `.vi` files: Berkeley HardFloat 1 (`HardFloat_primitives, HardFloat_rawFN, fNToRecFN, recFNToFN, mulAddRecFN, isSigNaNRecFN` and `RISCV/HardFloat_specialize`, joined).
- `lane.v`: `fma_lane.sv` with CVFPU's `fpnew_pkg, cf_math_pkg, lzc, fpnew_classifier, fpnew_rounding, fpnew_fma`, through sv2v. Set `REGS` in the source first.
- `rest.v`: `lane_rest.sv` with CVFPU's `fpnew_cast_multi, fpnew_divsqrt_th_32` through sv2v, its `$display` and `$finish` lines removed, and the Verilog under `vendor/opene906`. `lane_cast_hf.v` needs `HardFloat_consts.vi`, `iNToRecFN` and `recFNToIN` as well.
- CARDS: FreePDK45 1.4 `{N,P}MOS_{VTL,VTG,VTH}_{nom,ss,ff}.inc`. `lpe.spi`: `stdcells-lpe.spi` of mflowgen/freepdk-45nm.
- OpenRAM 1.2.48, `word_size = 16, num_words = 512, words_per_row = 4, netlist_only = True`; its output folder holds `trimmed.sp`.

```bash
export ADDER="-extra-map +/choices/kogge-stone.v" ABCD=1500       # the fast adder; leave out for the first routes. Pass both into docker with -e
docker run --rm -e ADDER -e ABCD -v $PWD:/w openroad/orfs bash /w/mc_route.sh kbf3 bf16_mesh "bf16_mesh.v hf.v" 6.0 "-set STAGES 3"     # 6 to 17 minutes; appends to mc.log
python bf16_vectors.py vec/bf3 3; bash bf16_power.sh kbf3 3      # bit-exact check of the routed netlist, then energy; about 4 minutes
python library_models.py lpe.spi CARDS typ.lib slow.lib fast.lib out.json; python corner_split.py lpe.spi CARDS typ.lib slow.lib fast.lib out.json
python library_leakage.py lpe.spi CARDS typ.lib out.json
python sram_corner.py OPENRAM_FOLDER CARDS out.json nom,1.0,25,1.4 ss,0.9,125,3.2 ss,0.9,125,3.8,300      # 10 to 15 minutes a run
python sram_assist.py CARDS out.json; python cell_leakage.py CARDS out.json; python supplies.py CARDS cells.cdl out.json
```

`mc.log` columns: block, period asked, seconds, then setup and hold slack at the slow, typical and fast library, then area. A block's period is what was asked less its setup slack.
