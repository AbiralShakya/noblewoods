# FreePDK45 VTL characterization

The active FreePDK45 VTL calibration is in
`silicon/presets/45nm_freepdk45_vtl.calibration.yaml`. The simulator is
ngspice 47, Debian build `47+ds-1~bpo13+1` for amd64. The binary SHA-256 is
`eaca52dad06845779fed4f50420a6a0cf4a32776e6a572432275f350002b87b8`.
The package SHA-256 is
`400d2ebaefc1dcaaaf9693ac4731535d910fa2c0544552736970aa9ebaad760b`.

The paired calibration used the same transistor cards, input circuits and
single-thread startup options. The ngspice 42 run reproduced the archived
calibration byte for byte. The 82 VTL circuit checks in
`results/silicon_validation.json` retain per-technology simulator
provenance. The largest analytical delay shortfalls on the VTL cases were
12.67% for full-swing links and 29.95% for StrongARM links, within the
20% and 35% timing guards. The VTL calibration and circuit grid share
measurement inputs.

The ngspice 42 FreePDK45 VTL calibration is preserved in
`archive/45nm_freepdk45_vtl-ngspice42.calibration.yaml` for reproducing
that characterization. Use the installed binary selected by
`NOBLEWOODS_NGSPICE` and one simulator thread to reproduce the fit.
The paired runs disabled executable initialization files with ngspice
`-n`.
