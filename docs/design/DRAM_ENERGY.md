# Characterizing DRAM energy

JESD238A provides HBM3 interface and command requirements. The design example
uses that organization and service rate. The logical page width specifies what
a command addresses. Derive the activated mat population and physical switched
loads from the proposed array. The receiver capacitance limit and timing
fixture in JESD238A specify distinct interface conditions. Measure or extract
the installed channel capacitance, coupling and endpoint circuit at the
declared voltage and activity.
[JEDEC HBM3 standard](https://www.jedec.org/document_search?search_api_views_fulltext=JESD238A)

Use `python -m noblewoods.dram_characterize capture.json` to integrate signed
supply current at a fixed voltage. The capture includes `source`, `boundary`,
`reference_state`, `stimulus`, `temperature_c`, `duration_s`, and `rails_v`, a
mapping from rail names to their voltages. Each `reference` or `active` sample
contains `time_s` and `draw_a` on every rail. Positive current draws energy
from the supply. Both windows start at zero and end at the declared duration.
For a differential capture include `active`, `unit`, and a positive integer
`count` of completed operations. A standby capture uses only `reference`.
The receipt records the source capture digest, rail charge, standby current
and power, and differential charge and energy per counted operation.

- Match circuit, supply, temperature, initial state and window duration.
  Resolve current transitions and allow completion before the window closes.
  Use the incremental charge only at the stated circuit boundary. Count
  ACT/PRE pairs separately from column reads and writes and account for any
  auto-precharge in the command sequence.
- Characterize the refresh modes used by the design, including the addressed
  bank population and physically restored rows. Capture standby separately
  at temperatures spanning the operating point with no refresh in that
  window. The energy model adds scheduled refresh and interpolates standby
  between sourced samples.
- For DQ, characterize TX and RX on the installed route in each direction
  with a declared payload and transition pattern. Distinguish endpoint
  switching, channel charging and termination. Account for installed endpoint
  idle at the attachment. Include each rail and load once across the device
  and the attachment.

Use the `memory.<tier>.dram_circuit` assertion to declare the corresponding
loads, standby samples, refresh population and DQ terms with circuit and
measurement provenance. Enter separately measured charge as
`additional_charge_fc` only when the declared capacitive term excludes it.
The receipt preserves signed charge by rail. Attribution to a modeled term
requires correspondence with that term's physical boundary and stimulus.
Design results expose absent characterization in both the console and JSON.
