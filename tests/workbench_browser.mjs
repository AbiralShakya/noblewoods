// Drives a real Chrome over its own protocol, with nothing to install: node tests/workbench_browser.mjs CHROME URL [FOLDER FOR PICTURES]
// Prints one JSON object: what was read at each step.
import { spawn } from "node:child_process";
import { mkdtempSync, writeFileSync, mkdirSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [chrome, url, pictures] = process.argv.slice(2), home = mkdtempSync(join(tmpdir(), "vlsr-chrome-"));
const child = spawn(chrome, ["--headless=new", "--no-sandbox", "--disable-gpu", "--no-first-run", "--remote-debugging-port=0", `--user-data-dir=${home}`, "--window-size=1440,900", "about:blank"], { stdio: ["ignore", "ignore", "pipe"] });
const endpoint = await new Promise((ok, no) => { let all = ""; child.stderr.on("data", (d) => { all += d; const m = all.match(/ws:\/\/\S+/); if (m) ok(m[0]); }); child.on("exit", () => no(new Error(all))); });
const page = (await (await fetch(`http://${new URL(endpoint).host}/json/list`)).json()).find((t) => t.type === "page");
const ws = new WebSocket(page.webSocketDebuggerUrl); await new Promise((ok) => { ws.onopen = ok; });
let id = 0; const waiting = new Map(), errors = [];
ws.onmessage = ({ data }) => { const m = JSON.parse(data); if (m.id) { waiting.get(m.id)?.(m); waiting.delete(m.id); } else if (m.method === "Runtime.exceptionThrown") errors.push(m.params.exceptionDetails.exception?.description ?? m.params.exceptionDetails.text); };
const send = (method, params = {}) => new Promise((ok, no) => { waiting.set(++id, (m) => (m.error ? no(new Error(`${method}: ${m.error.message}`)) : ok(m.result))); ws.send(JSON.stringify({ id, method, params })); });
const run = async (expression) => { const r = await send("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true }); if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text); return r.result.value; };
const until = async (what, limit = Number(process.env.WAIT_MS ?? 90000)) => { const from = Date.now(); while (Date.now() - from < limit) { if (await run(`!!(${what})`).catch(() => false)) return; await new Promise((ok) => setTimeout(ok, 60)); } throw new Error(`waited for ${what}; the page says: ${await run("document.body.innerText.slice(0, 1500)")}`); };
await send("Page.enable"); await send("Runtime.enable");

const DONE = `document.querySelector('[data-testid=status]')?.textContent === 'Simulated' && document.querySelector('[data-row]')`;
const read = () => run(`({address: location.search + location.hash, rows: Object.fromEntries([...document.querySelectorAll('[data-row]')].map(r => [r.dataset.row, ['before','after','ratio'].map(c => r.querySelector('[data-cell=' + c + ']')?.textContent.trim()).filter(x => x !== undefined)])), die: document.querySelector('[data-testid=die]')?.textContent, lost: document.querySelector('[data-testid=lost]')?.textContent})`);
// The address changes at once and the numbers after the engine: wait for the first, then for the second.
const settled = async (has) => { if (has) await until(has); await until(`!document.querySelector('[data-running]') && ${DONE}`); return read(); };
const press = (text) => run(`[...document.querySelectorAll('button')].find(b => b.textContent.trim() === '${text}' && !b.disabled).click()`);
const type = async (label, text, enter) => { await run(`(() => { const i = document.querySelector('input[aria-label="${label}"]'); i.focus(); i.select(); })()`); await send("Input.insertText", { text }); if (enter) for (const t of ["keyDown", "keyUp"]) await send("Input.dispatchKeyEvent", { type: t, key: "Enter", code: "Enter", windowsVirtualKeyCode: 13, ...(t === "keyDown" ? { text: "\r" } : {}) }); };
const picture = async (name, w, h, dark) => {
  if (!pictures) return; mkdirSync(pictures, { recursive: true });
  await send("Emulation.setDeviceMetricsOverride", { width: w, height: h, deviceScaleFactor: 1, mobile: false });
  if (dark !== (await run("document.documentElement.dataset.theme")) ) { await run(`document.querySelector('button[aria-label*="${dark}" i], button[title*="${dark}" i]')?.click() ?? [...document.querySelectorAll('button')].find(b => b.textContent.trim().toLowerCase() === '${dark}')?.click()`); await until(`document.documentElement.dataset.theme === '${dark}'`, 5000); }
  await new Promise((ok) => setTimeout(ok, 400)); writeFileSync(join(pictures, `${name}.png`), Buffer.from((await send("Page.captureScreenshot")).data, "base64"));
};
const shoot = async (name) => { for (const w of [1440, 1100]) for (const theme of ["dark", "light"]) await picture(`${name}_${w}_${theme}`, w, 900, theme); await send("Emulation.clearDeviceMetricsOverride"); };

const out = {};
try {
  await send("Page.navigate", { url: `${url}/?chip=nw45_vlsr_realistic&model=qwen4_35b_a3b&users=16&context=4096&phase=decode&chips=64&split=ep#circuits` });
  out.plain = await settled("document.querySelector('[data-row]')");
  await type("Sum ports", "512", true);
  out.changed = await settled("location.search.includes('local.ports:512')"); await shoot("ports");
  await send("Page.reload"); await until("document.readyState === 'complete'");
  out.reloaded = await settled("document.querySelector('[data-row]')");
  await run("history.back()"); out.back = await settled("!location.search.includes('local.ports')");
  await run("history.forward()"); out.forward = await settled("location.search.includes('local.ports:512')");
  await press("Undo"); out.undone = await settled("!location.search.includes('local.ports')");
  await press("Redo"); out.redone = await settled("location.search.includes('local.ports:512')");
  // With the app open, a page's address opens that page, about this design.
  await run("location.hash = '#stack-array'"); await until("document.querySelector('.stack-stage h2')?.textContent === 'Systolic array'");
  await until("document.querySelector('.stack-stage svg') && !/Running/.test(document.querySelector('aside')?.textContent ?? 'Running')");
  out.page = await settled(); out.page.title = await run("document.querySelector('.stack-stage h2').textContent"); await shoot("array_page");
  await run("document.querySelector('[data-row=\"chip.tokens_per_s\"] button').click()"); await until("location.hash === '#stack-token'");
  out.about = await run("document.querySelector('[data-testid=about]').textContent"); out.row = await run("document.querySelector('.stack-stage h2')?.textContent"); await run("history.back()"); await until("location.hash === '#stack-array'");
  // A die that is too full says so, and its own way out works. Then the design as it is becomes what later changes are compared with.
  await run("location.hash = '#circuits'");
  await type("Sum ports", "4096"); out.typed = await run("document.querySelector('[data-knob=\"local.ports\"] [role=alert]').textContent"); await type("Sum ports", "512", true);
  await type("Arrays", "16", true); await until("document.querySelector('[data-testid=refusal]')"); await until("!document.querySelector('[data-running]')");
  out.refused = await run("({said: document.querySelector('[data-testid=refusal] p').textContent, die: document.querySelector('[data-testid=die]').textContent})"); await shoot("refused");
  await run("[...document.querySelectorAll('[data-testid=refusal] button')].find(b => b.textContent.startsWith('Arrays as it was')).click()"); out.fixed = await settled("!document.querySelector('[data-testid=refusal]')");
  if (await run(`!!document.querySelector('[aria-label="Compare with"]')`)) {
    await run(`document.querySelector('[aria-label="Compare with"]').click()`); await until("document.querySelector('[data-radix-popper-content-wrapper] button')");
    await run("[...document.querySelectorAll('[data-radix-popper-content-wrapper] button')].find(b => b.textContent.startsWith('The design as it is now')).click()");
    await until("location.search.includes('compare=')"); out.compared = await run("document.querySelectorAll('[data-changed]').length");
  }
  // The first visit: a table at once, one change already made, and one button that clears it. Then a block of somebody's own.
  await run("localStorage.clear()"); await send("Page.navigate", { url: "about:blank" }); await send("Page.navigate", { url: `${url}/#circuits` }); await until("document.querySelector('[data-row]')");
  out.first = await run("({ms: Math.round(performance.now()), status: document.querySelector('[data-testid=status]').textContent, said: [...document.querySelectorAll('p')].find(p => /^(Example|Changed|Nothing)/.test(p.textContent))?.textContent})");
  await until("document.querySelector('[data-knob=\"local.ports\"][data-changed]')"); await type("Arrays", "7", true); await until("location.search.includes('array.count:7')"); out.mine = await run("new URLSearchParams(location.search).get('set')");
  await press("Start from this chip"); out.cleared = await settled("!location.search.includes('set=') && !document.querySelector('[data-changed]')");
  // Reloaded, the example does not come back over what the person did, and is offered.
  await send("Page.reload"); await settled("document.querySelector('[data-row]')"); out.again = await run("[...document.querySelectorAll('p')].find(p => /^(Example|Changed|Nothing)/.test(p.textContent))?.textContent");
  await press("Files and your own"); await until("document.querySelector('[aria-label=\"Faster by, percent\"]')"); await type("Faster by, percent", "20", true); await until("location.search.includes('mac_bf16.period:0.83333')"); out.own = await run("!document.querySelector('[role=dialog]')");
  await send("Page.navigate", { url: `${url}/?chip=nw45_vlsr_realistic&set=no.such:3#circuits` }); await until("document.querySelector('[role=alert]')?.textContent.includes('no.such')");
  out.unknown = await run("document.querySelector('[role=alert]').textContent");
} catch (e) { out.failed = String(e.stack ?? e); }
out.errors = errors;
console.log(JSON.stringify(out));
ws.close(); child.kill(); await new Promise((ok) => child.on("exit", ok)); rmSync(home, { recursive: true, force: true, maxRetries: 5 });
