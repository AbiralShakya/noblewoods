"""Memory hierarchy: what each level is called elsewhere, and published capacities and bandwidths beside ours."""

TPU4 = "Jouppi et al. (Google), TPU v4: An Optically Reconfigurable Supercomputer for Machine Learning, ISCA 2023, arXiv:2304.01433"
H100 = "Choquette (NVIDIA), NVIDIA Hopper GPU: Scaling Performance, Hot Chips 34, 2022"

# Every entry was opened and read. bandwidth is null where the source gives none.
PUBLISHED = [
    {"maker": "Google", "part": "TPU v4 VMEM", "year": 2020, "level": "local", "bytes": 32 * 2**20, "bandwidth": None, "source": TPU4, "where": "Table 4: 32 MiB (VMEM), two cores of 16 MiB"},
    {"maker": "Google", "part": "TPU v4 CMEM", "year": 2020, "level": "sram", "bytes": 128 * 2**20, "bandwidth": None, "source": TPU4, "where": "Table 4: 128 MiB (CMEM), called a scratchpad"},
    {"maker": "Google", "part": "TPU v4 HBM2", "year": 2020, "level": "hbm", "bytes": 32 * 2**30, "bandwidth": 1.2e12, "source": TPU4, "where": "Table 4: 32 GiB, 1200 GB/s"},
    {"maker": "NVIDIA", "part": "A100 HBM2", "year": 2020, "level": "hbm", "bytes": 80 * 2**30, "bandwidth": 2.039e12, "source": TPU4, "where": "Table 5: 80 GiB, 2039 GB/s"},
    {"maker": "NVIDIA", "part": "H100 L1 and shared memory", "year": 2022, "level": "local", "bytes": 132 * 256 * 2**10, "bandwidth": None, "source": H100, "where": "256 KB in each of 132 streaming multiprocessors"},
    {"maker": "NVIDIA", "part": "H100 L2 cache", "year": 2022, "level": "sram", "bytes": 50e6, "bandwidth": None, "source": H100, "where": "50 MB L2"},
    {"maker": "NVIDIA", "part": "H100 HBM3", "year": 2022, "level": "hbm", "bytes": 80e9, "bandwidth": 3e12, "source": H100, "where": "80 GB, 3 TB/s; the talk says rates were not final"},
    {"maker": "AMD", "part": "3D V-Cache", "year": 2022, "level": "stacked", "bytes": 64e6, "bandwidth": 2e12,
     "source": "Wuu et al. (AMD), 3D V-Cache: the Implementation of a Hybrid-Bonded 64MB Stacked Cache, ISSCC 2022, doi.org/10.1109/isscc42614.2022.9731565", "where": "abstract: 64 MB added, up to 2 TB/s; 7 nm"},
    {"maker": "Google", "part": "Ironwood HBM", "year": 2025, "level": "hbm", "bytes": 192 * 2**30, "bandwidth": 7.38e12, "source": "Google Cloud documentation, TPU7x (Ironwood), docs.cloud.google.com/tpu/docs/tpu7x",
     "where": "specification table: 192 GiB, 7380 GB/s"},
]


def data():
    from vlsr.stack.steps.cells import data as cells
    c = cells()
    return {"published": PUBLISHED, "array_shape": [64, 64], "cacti": c["cacti"], "hbm_outline_mm": c["stack"]["outline_mm"], "hbm_dies": c["stack"]["dies"],
            "hbm_published": c["published"]["dram"], "expert": c["ramulator"]["expert"]["engine"],
            "shape_source": "the 45 nm base design's INT8 mesh, 64 rows by 64 columns"}
