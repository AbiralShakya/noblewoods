import { expect, it } from "vitest";
import { attachedKind } from "./attached";

it("tells a circuit and a model from a datasheet", () => {
  expect(attachedKind("my_bf16_mac.v", "")).toBe("verilog");
  expect(attachedKind("pasted.txt", "// mine\nmodule mac(input a);\n assign y = a;\nendmodule\n")).toBe("verilog");
  expect(attachedKind("config.json", '{"model_type": "granite", "hidden_size": 4096}')).toBe("model");
  expect(attachedKind("sheet.md", "The module package has 80 GB of HBM.")).toBe("document");
  expect([attachedKind("a.json", '{"tiers": 3}'), attachedKind("a.json", "{broken")]).toEqual(["document", "document"]);
});
