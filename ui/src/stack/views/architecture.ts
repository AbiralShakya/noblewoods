import { createElement } from "react";
import { ArchitectureSheet } from "../sheets/architecture";
import type { StackView } from "../types";

export const view: StackView = {
  id: "architecture", order: 5, title: "Model, layer by layer", about: "Read from the model's own config file. Choose a layer, then an operation, and follow it down to the circuits.",
  options: { layer: 1, op: "", back: false },
  sheet: (ctx, o, set) => createElement(ArchitectureSheet, { ctx, o, set }),
};
