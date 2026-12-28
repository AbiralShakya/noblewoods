# Drawings of slices A, C and D: what the extracted data should show

Written on 27 December 2026 (UTC), before any database was opened for these drawings. Already seen: the tables of [array_layout.md](../results/array_layout.md), [array_layout_d.md](../results/array_layout_d.md), [sum_ports.md](../results/sum_ports.md) and [fixed_area.md](../results/fixed_area.md), and the first lines of the failed router's list of crowded places.

| | Question | Prediction |
|---|---|---|
| F1 | C's failed floorplan, routed globally again from its stored database, overflow allowed | the same 316 tracks over: 8 on metal 2, 206 on metal 4, 102 on metal 6 |
| F2 | The same map for C's routed floorplan | no cell of the router's grid over its capacity; in the 100 um above the top macro, vertical tracks at least 20 points less full than in the failed one |
| F3 | D's loader registers | 70% of their area or more in the upper quarter of the mesh, near the weight pins |
| F4 | A's and D's sum registers and multiplexers | 80% of their area or more within 300 um of the upper macro's top edge |
| F5 | First clock in which one macro is asked to read and write, columns 0 and 1, 16 tokens a tile, written back 66 clocks after the read, bank by the token's lowest bit | clock 82, and then every clock that has both a read and a write |
| F6 | The same with 67 clocks | none |
