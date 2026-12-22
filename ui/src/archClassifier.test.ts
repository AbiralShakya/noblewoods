import { describe, it, expect } from "vitest";
import { detectArch, archClassFromName, memoryName, pickCalloutTiers } from "./archClassifier";
import type { EvaluateResponse } from "./types";

function makeResult(overrides: {
  memory?: Record<string, Record<string, unknown>>;
  dies?: Array<Record<string, unknown>>;
  network_topology?: string;
  chips?: number;
  resolved_yaml?: string;
  die_area_mm2?: number;
}): EvaluateResponse {
  return {
    ok: true,
    resolved_yaml: overrides.resolved_yaml ?? "",
    headline: { die_area_mm2: overrides.die_area_mm2 ?? null },
    raw_summary: {
      memory: overrides.memory ?? {},
      dies: overrides.dies ?? [],
      chips: overrides.chips ?? 1,
      network_topology: overrides.network_topology ?? "",
      thermal: {},
    },
  } as EvaluateResponse;
}

describe("detectArch", () => {
  it("classifies Tenstorrent Blackhole p150 as gddr_board", () => {
    const r = makeResult({
      memory: {
        l1: { technology: "sram", attachment: "on_die" },
        gddr6: { technology: "gddr6", attachment: "off_package", instances: 12 },
      },
    });
    const d = detectArch(r);
    expect(d.arch).toBe("gddr_board");
    expect(d.archLabel).toContain("GDDR6");
    expect(d.archLabel).not.toContain("HBM");
    expect(d.archLabel).not.toContain("COWOS");
  });

  it("classifies Tenstorrent Wormhole n150 as gddr_board", () => {
    const r = makeResult({
      memory: {
        l1: { technology: "sram", attachment: "on_die" },
        gddr6: { technology: "gddr6", attachment: "off_package", instances: 12 },
      },
    });
    const d = detectArch(r);
    expect(d.arch).toBe("gddr_board");
    expect(d.archLabel).toContain("GDDR6");
  });

  it("classifies Intel Gaudi 3 as hbm25d with HBM2E label", () => {
    const r = makeResult({
      memory: {
        sram_l2: { technology: "sram", attachment: "on_die" },
        hbm: { technology: "hbm2e", attachment: "package_25d", instances: 8 },
      },
    });
    const d = detectArch(r);
    expect(d.arch).toBe("hbm25d");
    expect(d.archLabel).toContain("HBM2E");
    expect(d.archLabel).not.toContain("HBM3");
    expect(d.archLabel).not.toContain("COWOS");
  });

  it("classifies NVIDIA A100 SXM4 80GB as hbm25d with HBM2E label", () => {
    const r = makeResult({
      memory: {
        smem: { technology: "sram", attachment: "on_die" },
        hbm: { technology: "hbm2e", attachment: "package_25d", instances: 5 },
      },
    });
    const d = detectArch(r);
    expect(d.arch).toBe("hbm25d");
    expect(d.archLabel).toContain("HBM2E");
    expect(d.archLabel).not.toContain("COWOS");
  });

  it("classifies NVIDIA B200 as hbm25d with HBM3E label", () => {
    const r = makeResult({
      memory: {
        smem: { technology: "sram", attachment: "on_die" },
        hbm: { technology: "hbm3e", attachment: "package_25d", instances: 8 },
      },
    });
    const d = detectArch(r);
    expect(d.arch).toBe("hbm25d");
    expect(d.archLabel).toContain("HBM3E");
    expect(d.archLabel).not.toContain("COWOS");
  });

  it("classifies AMD MI300X as chiplets (not dram3d)", () => {
    const r = makeResult({
      memory: {
        lds: { technology: "sram", attachment: "on_die" },
        l2: { technology: "sram", attachment: "on_die" },
        infinity_cache: { technology: "sram", attachment: "stacked_3d" },
        hbm3: { technology: "hbm3", attachment: "package_25d", instances: 8 },
      },
      dies: [
        { name: "xcd", role: "logic", count: 8 },
        { name: "iod", role: "io", count: 4 },
      ],
    });
    const d = detectArch(r);
    expect(d.arch).toBe("chiplets");
    expect(d.arch).not.toBe("dram3d");
    expect(d.archLabel).toContain("HBM3");
    expect(d.archLabel).toContain("3D SRAM CACHE");
  });

  it("classifies fabric_hbm_hybrid_cache as hbm25d (not dram3d)", () => {
    const r = makeResult({
      memory: {
        local: { technology: "sram", attachment: "on_die" },
        sram: { technology: "sram", attachment: "on_die" },
        hbm: { technology: "hbm3_12high", attachment: "hbm_interposer", instances: 4 },
        hybrid_cache: { technology: "sram", attachment: "hybrid_sram_short" },
      },
    });
    const d = detectArch(r);
    expect(d.arch).not.toBe("dram3d");
    expect(d.arch).toBe("hbm25d");
    expect(d.archLabel).toContain("HBM3");
    expect(d.archLabel).not.toContain("STACKED DRAM");
  });

  it("classifies fabric_direct_dram as dram3d", () => {
    const r = makeResult({
      memory: {
        local: { technology: "sram", attachment: "on_die" },
        sram: { technology: "sram", attachment: "on_die" },
        dram: { technology: "bonded_dram", attachment: "hybrid_sedram", instances: 1 },
      },
    });
    const d = detectArch(r);
    expect(d.arch).toBe("dram3d");
    expect(d.archLabel).toContain("3D HYBRID BOND");
  });

  it("classifies fabric_sram_mesh as sram_die (not hbm25d)", () => {
    const r = makeResult({
      memory: {
        local: { technology: "sram", attachment: "on_die" },
        sram: { technology: "sram", attachment: "on_die" },
      },
      chips: 1,
    });
    const d = detectArch(r);
    expect(d.arch).toBe("sram_die");
    expect(d.arch).not.toBe("hbm25d");
    expect(d.archLabel).toContain("SRAM");
    expect(d.archLabel).not.toContain("HBM");
  });

  it("classifies wafer-scale (Cerebras WSE)", () => {
    const r = makeResult({
      resolved_yaml: "hardware:\n  extends: cerebras_wse3\n",
      die_area_mm2: 46225,
    });
    const d = detectArch(r);
    expect(d.arch).toBe("wafer");
    expect(d.archLabel).toContain("WAFER");
  });

  it("classifies edge LPDDR fabric", () => {
    const r = makeResult({
      memory: {
        local: { technology: "sram", attachment: "on_die" },
        lpddr: { technology: "lpddr5x", attachment: "board_bga", instances: 4 },
      },
    });
    const d = detectArch(r);
    expect(d.arch).toBe("lpddr_board");
    expect(d.archLabel).toContain("LPDDR");
  });
});

describe("archClassFromName", () => {
  it("maps Blackhole p150 to gddr_board", () => {
    expect(archClassFromName("tenstorrent_blackhole_p150", "Tenstorrent Blackhole p150")).toBe("gddr_board");
  });

  it("maps Wormhole n150 to gddr_board", () => {
    expect(archClassFromName("tenstorrent_wormhole_n150", "Tenstorrent Wormhole n150")).toBe("gddr_board");
  });

  it("maps SRAM mesh to sram_die", () => {
    expect(archClassFromName("fabric_sram_mesh", "SRAM Mesh Fabric (45 nm)")).toBe("sram_die");
  });

  it("maps MI300X to chiplets", () => {
    expect(archClassFromName("amd_mi300x", "AMD Instinct MI300X")).toBe("chiplets");
  });

  it("maps B200 to chiplets", () => {
    expect(archClassFromName("nvidia_b200", "NVIDIA B200")).toBe("chiplets");
  });

  it("maps Gaudi 3 to hbm25d", () => {
    expect(archClassFromName("intel_gaudi3", "Intel Gaudi 3")).toBe("hbm25d");
  });

  it("maps A100 to hbm25d (not via 3d match)", () => {
    expect(archClassFromName("nvidia_a100_sxm4_80gb", "NVIDIA A100 SXM4 80GB")).toBe("hbm25d");
  });

  it("maps Direct-Bonded DRAM to dram3d", () => {
    expect(archClassFromName("fabric_direct_dram", "Direct-Bonded DRAM Fabric")).toBe("dram3d");
  });

  it("maps Wafer-Scale to wafer", () => {
    expect(archClassFromName("cerebras_wse3", "Cerebras WSE-3")).toBe("wafer");
  });

  it("maps Edge to lpddr_board", () => {
    expect(archClassFromName("fabric_edge", "Edge Fabric (45 nm)")).toBe("lpddr_board");
  });

  it("maps HBM fabric to hbm25d", () => {
    expect(archClassFromName("fabric_hbm", "HBM3 Fabric (45 nm)")).toBe("hbm25d");
  });
});

it.each([
  ["hbm3_12high", "HBM3 12-high"], ["hbm3_24gib_8high", "HBM3 8-high"], ["hbm4_declared", "HBM4"], ["hbm4_36gb", "HBM4"], ["hbm3e", "HBM3e"], ["hbm3_jedec", "HBM3"],
  ["gddr6", "GDDR6"], ["lpddr5x", "LPDDR5X"], ["lpddr5_6400_x16", "LPDDR5-6400"], ["ddr5_6400_subchannel", "DDR5-6400"], ["bonded_dram", "bonded DRAM"], ["sram", "SRAM"],
])("writes %s as %s", (tech, name) => {
  expect(memoryName(tech)).toBe(name);
});

describe("pickCalloutTiers", () => {
  // MI300X table order: LDS (on-die, ~20 MB) came first and used to be labeled on the HBM stacks.
  const mi300x = [
    { tier: "registers", class: "registers", location: "on_die", capacity_gb: 0.05 },
    { tier: "lds", location: "on_die", capacity_gb: 0.0199, bandwidth_gb_s: 81700 },
    { tier: "l2", location: "on_die", capacity_gb: 0.0042 },
    { tier: "infinity_cache", location: "stacked_3d", capacity_gb: 0.268 },
    { tier: "hbm3", technology: "HBM3", location: "package_25d", capacity_gb: 206, bandwidth_gb_s: 5300 },
  ];

  it("labels the HBM stacks with the HBM tier, not an on-die tier", () => {
    expect(pickCalloutTiers(mi300x).offDie?.tier).toBe("hbm3");
  });

  it("uses the largest on-die tier for the SRAM callout when none is named sram", () => {
    expect(pickCalloutTiers(mi300x).onDie?.tier).toBe("lds");
  });

  it("falls back to tier names when no placement is reported", () => {
    const rows = [{ tier: "lds", capacity_gb: 0.02 }, { tier: "l2", capacity_gb: 0.004 }, { tier: "hbm", capacity_gb: 80 }];
    expect(pickCalloutTiers(rows).offDie?.tier).toBe("hbm");
    expect(pickCalloutTiers([{ tier: "sram", capacity_gb: 0.1 }, { tier: "hbm", capacity_gb: 24 }]).onDie?.tier).toBe("sram");
  });

  it("ignores unavailable tables", () => {
    expect(pickCalloutTiers([{ tier: "unavailable" }])).toEqual({ offDie: undefined, onDie: undefined });
    expect(pickCalloutTiers(undefined)).toEqual({ offDie: undefined, onDie: undefined });
  });
});
