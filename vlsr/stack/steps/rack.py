"""Rack: the outline and tray counts of a 72-GPU rack, each read in the source named, and the published figures beside ours."""

NORTON = "J. Norton, Case Study: NVIDIA GB200/300, Hot Chips 2025 rack tutorial, rack overview and system view"
NORTON_URL = "https://hc2025.hotchips.org/assets/program/tutorials/HC2025.T1DCRacks.S5.Norton.pdf"
SUPERPOD = "NVIDIA, DGX SuperPOD Reference Architecture Featuring DGX GB200, Network Fabrics, 2025"
SUPERPOD_URL = "https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/network-fabrics.html"


def data():
    return {
        "outline_mm": {"width": 600, "height": 2236, "depth": 1068, "source": NORTON, "url": NORTON_URL},
        "tray_mm": {"width": 438, "height": 43.6, "depth": 766, "source": "Pegatron, RA4401-72N1 datasheet, 2025: 1U MGX chassis",
                    "url": "https://svr.pegatroncorp.com/specFile/RA4401-72N1/PEGATRON_RA4401-72N1_DS_2025v1.pdf"},
        "unit_mm": 44.45,
        # Top to bottom, as the system view names them. The shelf split (3 above, 3 below) is the Pegatron datasheet's.
        "order": [["management", 2], ["power", 3], ["compute", 10], ["switch", 9], ["compute", 8], ["power", 3]],
        "chips_per_tray": 4, "published_switch_chips": 18, "published_switch_bytes_per_s": 7.2e12, "published_rack_kw": 142,
        "superpod": {"gpus": 1152, "leaf": 64, "spine": 48, "core": 18},
        "published": PUBLISHED,
    }


PUBLISHED = [
    {"what": "NVIDIA GB200 NVL72 trays, 2024", "value": "18 compute, 9 switch",
     "quote": "18x 1RU compute trays, each with 2 Grace CPUs and 4 Blackwell GPUs. 9x 1RU NVLink switch trays.",
     "source": "NVIDIA, DGX GB Rack Scale Systems User Guide, Hardware", "url": "https://docs.nvidia.com/dgx/dgxgb200-user-guide/hardware.html"},
    {"what": "Its switch chips", "value": "18 at 7.2 TB/s",
     "quote": "Each NVLink switch tray is equipped with 2 NVLink switch chips", "source": SUPERPOD + "; 14.4 TB/s per tray: Lenovo, GB300 NVL72 System Configuration Guide, April 2026",
     "url": SUPERPOD_URL},
    {"what": "NVIDIA GB300 NVL72 power, 2025", "value": "up to 142 kW",
     "quote": "Full rack requiring up to 142 kW", "source": "NVIDIA, NVL72 AI Factory Enterprise Reference Architecture, System Hardware and Components",
     "url": "https://docs.nvidia.com/reference-architectures/nvl72-ai-factory/components.md"},
    {"what": "NVIDIA GB200 NVL72 bus bar and cables, 2024", "value": "1,400 A, over 5,000 copper cables",
     "quote": "a high capacity bus bar supporting 1,400 amp current flow, four NVLink cartridges with over 5,000 copper cables",
     "source": "A. Elmeleegy, NVIDIA Contributes NVIDIA GB200 NVL72 Designs to Open Compute Project, October 2024 (72 chips x 18 links x 4 pairs = 5,184)",
     "url": "https://developer.nvidia.com/blog/nvidia-contributes-nvidia-gb200-nvl72-designs-to-open-compute-project/"},
    {"what": "Power shelf for the same rack", "value": "33 kW at 50 V DC in one unit",
     "quote": "33kW, 50 VDC power system for NVIDIA GB200 and NVIDIA GB300 NVL72 platforms ... six hot-swappable 5.5kW power supply units",
     "source": "Vertiv, PowerDirect 3000 datasheet", "url": "https://www.vertiv.com/4a9058/globalassets/shared/vertiv-powerdirect-3000-33kw-nvidia-gb200-gb300-nvl72_datasheet_global_english.pdf"},
    {"what": "Google Ironwood rack, 2025", "value": "64 chips, 80 copper, 96 fibre links",
     "quote": "4x4x4 building block over ICI that fits in a single Google TPU rack ... ICI connections: 96 Optical fiber, 80 Copper cables & 64 pcb traces",
     "source": "P. Makhija, TPU Rack Overview, Hot Chips 2025 rack tutorial", "url": "https://hc2025.hotchips.org/assets/program/tutorials/HC2025.T1DCRacks.S7.Pankaj.pdf"},
    {"what": "NVIDIA Vera Rubin NVL72, announced", "value": "72 chips, 3.0 to 3.6 TB/s each",
     "quote": "3.6 TB/s per GPU of bidirectional bandwidth and 260 TB/s of rack-level bandwidth (blog, July 2026); NVLink 6 Switch 3,000 GB/s, 216 TB/s, preliminary (product page)",
     "source": "NVIDIA, NVLink: The Scale-Up Network for AI Factories, July 2026, and the NVLink product page, read December 2026",
     "url": "https://developer.nvidia.com/blog/nvidia-nvlink-the-scale-up-network-for-ai-factories/"},
]
