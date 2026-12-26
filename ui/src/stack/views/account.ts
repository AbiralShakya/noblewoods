import { createElement } from "react";
import type { StackView } from "../types";
import { AccountSheet } from "../sheets/account";

export const view: StackView = {
  id: "account", order: -10, title: "Where a token goes", about: "Every part of the chip: how often a token uses it, what one use costs, and what that adds up to.", chip: true,
  options: {},
  sheet: (ctx) => createElement(AccountSheet, { ctx }),
};
