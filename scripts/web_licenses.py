"""Writes licenses/web/THIRD-PARTY.txt: the licence of every package whose code or font is in vlsr/ui_static. Run in the repository after `npm ci` in ui/."""
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD_ONLY = ("tailwindcss", "@tailwindcss/", "lightningcss", "vite", "esbuild", "rollup", "@rollup/", "jiti", "enhanced-resolve", "graceful-fs", "tapable", "magic-string", "source-map-js",
              "@jridgewell/", "detect-libc", "@types/", "postcss", "picocolors", "nanoid", "fdir", "picomatch", "tinyglobby", "@oxc-project/", "rolldown", "@rolldown/", "@napi-rs/", "@emnapi/")


def walk(tree, found):
    for name, node in (tree.get("dependencies") or {}).items():
        if node.get("version") and not name.startswith(BUILD_ONLY):
            found[name] = node["version"]
        walk(node, found)
    return found


def main():
    ui = ROOT / "ui"
    tree = json.loads(subprocess.run(["npm", "ls", "--omit=dev", "--all", "--json"], cwd=ui, capture_output=True, text=True).stdout)
    out, missing = [], []
    for name, version in sorted(walk(tree, {}).items()):
        folder = ui / "node_modules" / name
        if not (folder / "package.json").is_file():          # another platform's
            continue
        text = next((p.read_text(errors="replace").strip() for p in sorted(folder.glob("*")) if p.name.lower().startswith(("licen", "copying")) and p.is_file()), None)
        kind = json.loads((folder / "package.json").read_text()).get("license", "")
        if text is None:
            missing.append(f"{name} {version} ({kind})")
        out.append(f"{'=' * 100}\n{name} {version}   {kind}\n{'=' * 100}\n{text or 'No licence file in the package. Its package.json states: ' + str(kind)}\n")
    target = ROOT / "licenses" / "web" / "THIRD-PARTY.txt"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("Packages and fonts bundled in vlsr/ui_static, with their licences.\n\n" + "\n".join(out))
    print(len(out), "packages;", "without a licence file:", missing)


if __name__ == "__main__":
    main()
