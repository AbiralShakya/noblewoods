# Optical Ethernet scale-up

## 40GBASE-LR4 over single-mode fiber

The 100 m scale-up decode example uses `scaleup_optical_40g_lr4` with
`fiber_type: single_mode`, `lanes: 4` and `lane_gbps: 10`. The lane rate
declares one fourth of nominal MAC capacity. Each direction uses four NRZ
wavelengths on one strand, for two strands per full-duplex port. The nominal
wavelengths are 1271, 1291, 1311 and 1331 nm. Clause 87 Tables 87-6 through
87-9 specify the 2 m to 10 km single-mode reach, the wavelength bands and the
0 to 6.7 dB channel insertion-loss range. Multimode channels require an
appropriate multimode attachment such as Clause 86 SR4.

Four 10.3125 GBd lanes carry 41.25 Gb/s of encoded traffic per direction.
Clause 82 64B/66B coding yields 40 Gb/s at the MAC with FEC disabled in
Figure 87-1. Sustained untagged 1500-octet frames carry 39.0117 Gb/s of MAC
client data after MAC framing and the average transmit gap. The 100 m
illustrative loss allocation is 2.047 dB using Clause 87.11.2.1.

IEEE 802.3-2015 Table 80-5 budgets 409.6 ns for MAC/RS/MAC Control,
281.6 ns for PCS, 102.4 ns for PMA and 25.6 ns for PMD including a 2 m
reference fiber. The one-way budget replaces that reference flight with
nominal installed flight, yielding about 1299 ns at 100 m. It excludes
serialization and client-side DMA, intake and tail completion. Actual
matched endpoint latency and installed optical conformance are unresolved.

LR4 requires `matched_endpoint_measurement`, `incremental_traffic_energy`
and `complete_phy_idle` bases on the corresponding endpoint records below.
Complete electrical rail accounting covers the optical source and driver,
detector and TIA, and the clock and digital path. The KR4 paired analog
measurement applies to its characterized direct termination. The optical
driver and receiver need their own physical input, loading, activity and
rail evidence.

[IEEE Std 802.3-2015](https://doi.org/10.1109/IEEESTD.2016.7428776) ·
[TIA 40GBASE-LR4 channel summary](https://www.tiafotc.org/ieee-802-3-ethernet-standards-update/singlemode-standards-update/40gbase-lr4/)

## 400GBASE-DR4 over single-mode fiber

Set `hardware.system.between.attachment` to `scaleup_optical` for an integrated
400GBASE-DR4 port. Set `lanes: 4` and `lane_gbps: 100` per port. The lane rate
in this declaration is one fourth of nominal 400GMII capacity. Each point-to-point
hop has a dedicated, full-duplex pair of ports. Each port has four transmit and
four receive single-mode strands. In a fully connected fabric, `links_per_chip`
must be a multiple of the number of remote peers so every peer receives the
same whole-port bundle.

| Quantity | Source and interpretation |
| --- | --- |
| Endpoint stack and reference planes | IEEE Std 802.3bs-2017, Figure 124-1 and §124.2. Each end integrates MAC, reconciliation, PCS, one PMA and PMD. The two PMDs meet the fiber at the MDIs. Optical conformance uses TP2 and TP3. The modeled stack omits optional extenders and attachment units. |
| Optical rate and wavelength | Tables 124-6 and 124-7. Four PAM4 lanes per direction at 53.125 GBd nominal, ±100 ppm, give 425 Gb/s at the optical line. The wavelength chosen is 1310 nm within 1304.5–1317.5 nm. |
| Medium and reach | Table 124-5 requires operation from 2 through 500 m. §§124.10–124.11 and Table 124-12 require 0–3 dB insertion loss and specify additional channel limits. The design adopts the illustrative budget of §§124.7.3 and 124.11.2.1, 0.5 dB/km cable and 2.75 dB allocated to connections and splices. This gives 2.8 dB at 100 m. The installed MDI-to-MDI channel is assumed to meet all Clause 124 limits. |
| MAC and client rate | Clause 119 defines the 400GBASE-R PCS, transcoding and FEC. §117.2 defines the 400 Gb/s 400GMII. IEEE Std 802.3-2015 §3.2 and the 2017 amendment's Table 4-2 give Ethernet framing and transmit gap. The design point serves saturated 1500-octet untagged client frames with 8 octets preamble/SFD, 14 header, 4 FCS and a 12-octet average transmit gap. Its nominal MAC client service is 400 × 1500 / 1538 Gb/s per direction. |
| Sublayer timing limits | §116.4 Table 116-6 and §§117.1.4, 119.5, 120.5.4 and 124.3.1 give transmit-plus-receive limits of 245.76 ns for MAC/RS/MAC Control, 800 ns for PCS, 92.16 ns for PMA and 20.48 ns for PMD with 2 m of fiber. |
| Nominal fiber flight | Corning SMF-28 Ultra, PI-1424-AEN, optical specifications, gives effective group index 1.4676 at the chosen 1310 nm. Flight is route length times group index divided by vacuum light speed. |

For identical endpoint implementations, one transmitting end and the receiving
peer contribute the same sum as the transmit and receive paths at one end. The
model replaces the nominal flight of the 2 m PMD reference fiber with nominal
flight of the installed fiber. It sums the result with the other sublayer limits
to form a one-way MAC service timing budget at this design point.

The collective uses nominal full-frame client service and this sublayer budget.
The client is a direct layer-2 sender and receiver. Client DMA and accelerator
intake, packetization and partial-frame completion, scheduling and protocol
above the MAC service boundary need separate definitions. The sublayer budget
does not specify actual endpoint latency. Optical launch and receive levels do
not specify the electrical rail's active or idle energy or the integrated
endpoint's footprint. The model leaves these quantities unresolved.

[IEEE Std 802.3bs-2017](https://standards.ieee.org/ieee/802.3bs/6748/) ·
[IEEE Std 802.3-2015](https://standards.ieee.org/ieee/802.3/6003/) ·
[Corning SMF-28 Ultra product and specification](https://www.corning.com/media/worldwide/coc/documents/Fiber/product-information-sheets/PI-1424-AEN.pdf)

### Sourced endpoint inputs

A fabric network, serving MAC client link, carrier bond or external memory
tier can supply an `endpoint_characterization` mapping. For memory, put the
mapping on the tier that owns the physical attachment. Each entry has a numeric
`value`, a `source` identifying the measurement or characterized circuit, and a
`scope` describing its physical reference planes and operating conditions.
Include the endpoint implementation, traffic or idle state, and relevant
channel and operating conditions. A catalog attachment by itself supplies none
of these measurements.

| Field | Reference plane and unit |
|---|---|
| `actual_endpoint_latency_ns` | Combined transmitting and receiving MAC/RS, PCS, PMA and PMD path delay in ns, excluding medium flight and client stages. The model adds the installed flight to this measurement. |
| `client_dma_latency_ns` | Fixed client DMA and intake latency across both endpoints in ns, excluding bandwidth-limited transfer time. |
| `client_tail_latency_ns` | Remaining client packetization and partial-frame completion latency across both endpoints in ns, excluding standard MAC padding and wire time. |
| `endpoint_bytes_per_s` | Sustained MAC client service of the slower endpoint in each direction, in bytes/s. |
| `energy_pj_per_bit` | Incremental active energy across both endpoints per MAC client payload bit, in pJ/bit, excluding standby. |
| `activity` | Bit-toggle fraction in [0, 1] at which the active energy was characterized. Supply it together with `energy_pj_per_bit`. |
| `leakage_w_per_lane` | Idle electrical power in watts for one full-duplex lane at one installed endpoint, excluding separately modeled circuits. |
| `endpoint_area_mm2` | Additional footprint in mm² per fabric port, outside the existing port landing and route allocations. |
| `endpoint_path_latency_ns` | Complete otherwise-uncharacterized physical attachment endpoint path delay in ns, including installed flight and excluding clock handoff. |
| `clock_handoff_latency_ns` | Additional incremental clock boundary delay in ns on a link with an unresolved handoff, outside the signal path. |

The KR4 allocation uses IEEE Std 802.3ck-2022 Clause 163.5 and Table 163-4
for PMD, auto-negotiation and one-way medium flight, with the 400 Gb/s
sublayer timing limits above. DR4 uses its Clause 124 allocation and the
reference-fiber adjustment above. The endpoint records leave actual channel
compliance unresolved. KR4 channel compliance still requires installed-channel
COM, ERL and insertion-loss evidence. DR4 compliance requires evidence for the
installed optical channel limits.

[IEEE Std 802.3ck-2022](https://standards.ieee.org/ieee/802.3ck/7322/)
