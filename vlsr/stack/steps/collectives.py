"""Chips and collectives: the engine's collective terms and network parts, the published GB200 times, and link numbers.

Everything the engine owns is read from it (vlsr.rack, vlsr.arch_scale), never retyped, so the page's arithmetic
(ui/src/stack/scenes/scale.ts) cannot drift from it. ``published`` lists real products, each read in the source named.
"""


def data():
    import json

    from vlsr import accuracy, arch_scale, rack
    from vlsr.backends import astrasim

    comps, fit = rack.components(), rack.measured_terms()
    so, media = comps["scale_out"], comps["media"]
    leaf, nic = comps["switches"][so["switch"]], comps["nics"][so["nic"]]
    domains = {}
    for name, dom in comps["domains"].items():
        if dom["kind"] == "direct_measured":
            domains[name] = {"kind": "direct", "gpus": dom["max_gpus"], "pair_bytes_per_s": fit["pair_bytes_per_s"]}
        else:
            domains[name] = {"kind": "switched", "gpus": dom["gpus"], "switches": dom.get("switches"),
                             "per_gpu_full_duplex_bytes_per_s": dom["per_gpu_full_duplex_bytes_per_s"]}
    def under(options, read):
        with accuracy.scope(options):
            return read()

    newer, switches = comps["switches"]["nvswitch_nvlink5"], comps["domains"]["nvl72"]["published_switches"]["switches"]
    first, each = rack.nvlink5_terms()
    # what accuracy: changes in the network, so that the page prices the chip file on screen (ui/src/stack/scenes/scale.ts networkOf)
    options = {
        "switch_chips": {"nvswitch": {k: newer[k] for k in ("radix", "lanes", "lane_gbps", "full_duplex_bytes_per_s")}, "nvswitch_w": rack.switch_power_w("nvswitch_nvlink5")[0], "switches": switches},
        "copper_loss": {str(g): under({"copper_loss": "by_length"}, lambda g=g: {"pj": rack.copper_pj_per_bit(g), "db": rack.copper_loss_db(g)}) for g in (100, 200)},
        "copper_metres": media["in_rack_copper"]["metres"], "copper_db": float(media["copper_channel_loss_db"]["value"]),
        "optics": {name: under({"optics": name}, rack.optical_pj_per_bit) for name in accuracy.OPTIONS["optics"][0]},
        "nvlink5_latency": {"latency_us": first, "latency_per_peer_us": each}}
    paper = arch_scale.published()
    points = json.loads((astrasim.DATA_DIR / "collectives_sweep.json").read_text())["param_points"]
    return {
        "terms": {k: {f: v[f] for f in ("latency_us", "latency_per_peer_us", "bandwidth_efficiency")} for k, v in fit["terms"].items()},
        "options": options, "measured_peers": rack.measured_peers(), "domains": domains,
        "nvswitch": {k: comps["switches"]["nvswitch_nvlink4"][k] for k in ("radix", "lanes", "lane_gbps", "full_duplex_bytes_per_s")},
        "nvswitch_w": rack.switch_power_w("nvswitch_nvlink4")[0], "copper_pj": rack.copper_pj_per_bit(), "optical_pj": rack.optical_pj_per_bit(),
        "reach_m": rack.copper_reach_m()[0], "lane_idle_fraction": float(media["lane_idle_fraction"]["value"]),
        "scale_out": {"radix": leaf["radix"], "switch_w": float(leaf["typical_power_w"]), "nic_gbps": nic["gbps"], "nic_w": float(nic["typical_power_w"]),
                      "nics_per_gpu": so["nics_per_gpu"], "oversubscription": float(so["oversubscription"]),
                      "gpu_to_leaf_m": media["scale_out_link_length_m"]["gpu_to_leaf"], "leaf_to_spine_m": media["scale_out_link_length_m"]["leaf_to_spine"]},
        "gb200": {"bytes": paper["bytes"], "all_reduce_us": paper["all_reduce_us"], "in_switch": list(arch_scale.IN_SWITCH), "unicast": list(arch_scale.UNICAST),
                  "one_way_us": arch_scale.ONE_WAY_US, "port_bytes_per_s": arch_scale.PORT_MEASURED},
        # One link, one direction, and one hop: the port of an NVLink 5 GPU split over the links a shape needs, and a TPU v5e link.
        "links": {"port": {"port_bytes_per_s": arch_scale.PORT_MEASURED, "hop_s": points["h100_nvlink4_nvswitch"]["latency_s"]},
                  "tpu": {"link_bytes_per_s": points["tpu_v5e_ici"]["bandwidth_bytes_per_s"], "hop_s": points["tpu_v5e_ici"]["latency_s"]}},
        "published": PUBLISHED,
    }


# what: the name shown. value: what the source says. quote: the words it says it in. Read 2026-12-22.
PUBLISHED = [
    {"what": "NVIDIA GB200 NVL72, switch, 2024", "value": "72 chips, 900 GB/s each way",
     "quote": "Each B200 GPU features 18 NVL5 links and has one dedicated NVL5 link connectivity to each one of the 18 switch chips, delivering a total bandwidth of 1.8 TB/s",
     "source": "NVIDIA, DGX SuperPOD Reference Architecture Featuring DGX GB200, Network Fabrics, 2025",
     "url": "https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/network-fabrics.html"},
    {"what": "Google Ironwood, 3D torus, 2025", "value": "9,216 chips, 1.2 TB/s of links each",
     "quote": "1.2 TBps I/O to gluelessly scale-up to 9216 chips",
     "source": "N. Jouppi and S. Lakshmanamurthy, Ironwood, Hot Chips 2025, slide 14",
     "url": "https://hc2025.hotchips.org/assets/program/conference/day2/61_Google_Ironwood-Final.pdf"},
    {"what": "Google TPU v4, 3D torus, 2020", "value": "4,096 chips, 6 links at 50 GB/s",
     "quote": "Inter Chip Interconnect 6 links @ 50 GB/s ... Largest scale configuration 4096 chips",
     "source": "N. Jouppi et al., TPU v4, ISCA 2023, comparison table",
     "url": "https://arxiv.org/abs/2304.01433"},
    {"what": "NVIDIA GB200, 4 chips, small all-reduce, 2026", "value": "11.0 µs ring, 2.37 µs best",
     "quote": "reduces average latency for small messages from 11.0 µs for NCCL ring to 2.37 µs",
     "source": "S. Shen et al., Every µs Matters: Achieving Near Speed-of-Light Latency in GPU Collectives, ETH Zürich and NVIDIA, arXiv 2607.16100, 2026, Sec. I and Fig. 11",
     "url": "http://spcl.inf.ethz.ch/Publications/.pdf/shen-low-latency-nccl.pdf"},
]
