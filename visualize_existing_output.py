import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def load_render_image(path):
    img = Image.open(path).convert("RGB")
    return img


def load_snippets(prov_path):
    with open(prov_path, "r", encoding="utf-8") as f:
        prov = json.load(f)

    snippets = prov.get("snippets", [])
    objects = prov.get("objects", [])
    return snippets, objects, prov


def pick_patch_matrix(npz, grid):
    candidates = [
        f"patch_to_snippet_{grid}",
        f"patch_to_code_{grid}",
    ]
    for k in candidates:
        if k in npz:
            return npz[k], k
    raise KeyError(
        f"Cannot find patch-to-snippet matrix for grid={grid}. "
        f"Available keys: {list(npz.keys())}"
    )


def patch_index(row, col, grid):
    return row * grid + col


def normalize_map(x):
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0:
        return x
    mn = x.min()
    mx = x.max()
    if mx - mn < 1e-8:
        return np.zeros_like(x)
    return (x - mn) / (mx - mn)


def draw_grid_overlay(img, grid, out_path, show_labels=True):
    # Upscale for readable patch labels.
    scale = max(1, int(np.ceil(grid * 40 / min(img.size))))
    img = img.resize(
        (img.width * scale, img.height * scale),
        Image.Resampling.BILINEAR,
    ).convert("RGB")

    draw = ImageDraw.Draw(img)
    w, h = img.size
    pw, ph = w / grid, h / grid

    font_size = max(8, int(min(pw, ph) * 0.32))

    try:
        font = ImageFont.truetype("DejaVuSans.ttf", font_size)
    except OSError:
        font = ImageFont.load_default()

    # Draw thin yellow grid lines.
    for i in range(grid + 1):
        x = min(w - 1, int(round(i * pw)))
        draw.line([(x, 0), (x, h - 1)],
                  fill=(255, 255, 0), width=1)

    for j in range(grid + 1):
        y = min(h - 1, int(round(j * ph)))
        draw.line([(0, y), (w - 1, y)],
                  fill=(255, 255, 0), width=1)

    # Draw patch indices without opaque backgrounds.
    if show_labels:
        for r in range(grid):
            for c in range(grid):
                idx = r * grid + c

                x = (c + 0.5) * pw
                y = (r + 0.5) * ph

                draw.text(
                    (x, y),
                    text="{},{}".format(r,c),
                    fill=(255, 255, 255),
                    font=font,
                    anchor="mm",
                    stroke_width=1,
                    stroke_fill=(0, 0, 0),
                )

    img.save(out_path)
    print(f"Saved grid overlay to: {out_path}")

def save_patch_heatmap_overlay(img, values, grid, out_path, alpha=0.50):
    img_np = np.array(img).astype(np.float32)
    h, w = img_np.shape[:2]

    values = np.asarray(values, dtype=np.float32).reshape(grid, grid)
    values = normalize_map(values)

    heat = np.zeros((h, w, 3), dtype=np.float32)

    for r in range(grid):
        for c in range(grid):
            y0 = int(round(r * h / grid))
            y1 = int(round((r + 1) * h / grid))
            x0 = int(round(c * w / grid))
            x1 = int(round((c + 1) * w / grid))
            v = values[r, c]

            # simple red-yellow heat
            color = np.array([255 * v, 255 * v * 0.7, 0], dtype=np.float32)
            heat[y0:y1, x0:x1] = color

    out = img_np * (1 - alpha) + heat * alpha
    out = np.clip(out, 0, 255).astype(np.uint8)

    out_img = Image.fromarray(out)
    draw = ImageDraw.Draw(out_img)

    # draw grid lines
    for i in range(grid + 1):
        x = int(round(i * w / grid))
        draw.line([(x, 0), (x, h)], fill=(255, 255, 255), width=1)
    for j in range(grid + 1):
        y = int(round(j * h / grid))
        draw.line([(0, y), (w, y)], fill=(255, 255, 255), width=1)

    out_img.save(out_path)
    print(f"Saved heatmap overlay to: {out_path}")


def print_top_snippets_for_patch(mat, snippets, grid, row, col, topk=10):
    idx = patch_index(row, col, grid)
    if idx >= mat.shape[0]:
        raise IndexError(f"Patch index {idx} out of range for matrix shape {mat.shape}")

    weights = mat[idx]
    order = np.argsort(weights)[::-1]

    print(f"\nTop {topk} snippets for patch ({row}, {col}) [flat index {idx}]")
    print("=" * 80)

    shown = 0
    for sidx in order:
        w = float(weights[sidx])
        if w <= 0:
            continue

        info = snippets[sidx] if sidx < len(snippets) else {}
        src = info.get("source", "<unknown source>").strip()
        start_line = info.get("start_line", "?")
        end_line = info.get("end_line", "?")

        print(f"[snippet {sidx}] weight={w:.4f} lines={start_line}-{end_line}")
        print(src)
        print("-" * 80)

        shown += 1
        if shown >= topk:
            break

    if shown == 0:
        print("No snippet has positive attribution for this patch.")


def visualize_snippet(mat, snippets, img, grid, snippet_id, out_path):
    if snippet_id >= mat.shape[1]:
        raise IndexError(
            f"snippet_id {snippet_id} out of range for matrix shape {mat.shape}"
        )

    values = mat[:, snippet_id]
    save_patch_heatmap_overlay(img, values, grid, out_path)

    info = snippets[snippet_id] if snippet_id < len(snippets) else {}
    src = info.get("source", "<unknown source>").strip()
    start_line = info.get("start_line", "?")
    end_line = info.get("end_line", "?")

    print(f"\nSnippet {snippet_id}  lines={start_line}-{end_line}")
    print("=" * 80)
    print(src)
    print("=" * 80)

def visualize_patch_code(
    mat,
    snippets,
    folder,
    grid,
    row,
    col,
):
    import html

    folder = Path(folder)

    if not (0 <= row < grid and 0 <= col < grid):
        raise ValueError(f"Invalid patch ({row}, {col})")

    patch_idx = row * grid + col

    # [num_snippets]
    weights = np.asarray(mat[patch_idx], dtype=np.float32)

    source = (folder / "scene.py").read_text(
        encoding="utf-8"
    )
    lines = source.splitlines()

    # Attribution for every source code line.
    line_weights = np.zeros(len(lines), dtype=np.float32)

    # Propagate snippet attribution to source lines.
    for snippet, weight in zip(snippets, weights):
        if weight <= 0:
            continue

        start = int(snippet["start_line"]) - 1
        end = int(snippet["end_line"])

        start = max(0, start)
        end = min(len(lines), end)

        if start >= end:
            continue

        # Max avoids counting overlapping AST snippets twice.
        line_weights[start:end] = np.maximum(
            line_weights[start:end],
            weight,
        )

    max_weight = max(float(line_weights.max()), 1e-8) \
        if len(lines) else 1.0

    def heat_color(weight):
        if weight <= 0:
            return "transparent"

        # Yellow -> orange -> red.
        v = min(float(weight) / max_weight, 1.0)
        hue = 55 * (1 - v)
        alpha = 0.15 + 0.65 * v

        return f"hsla({hue}, 100%, 50%, {alpha})"

    html_lines = []

    for line_idx, (line, weight) in enumerate(
        zip(lines, line_weights),
        start=1,
    ):
        bg = heat_color(weight)
        escaped = html.escape(line)

        css_class = "active" if weight > 0 else "inactive"

        html_lines.append(
            f'<div class="line {css_class}" '
            f'style="background:{bg}">'
            f'<span class="lineno">{line_idx:5d}</span>'
            f'<span class="weight">{weight:.3f}</span>'
            f'<span class="code">{escaped}</span>'
            f'</div>'
        )

    document = f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Patch ({row}, {col}) Code Attribution</title>
<style>
    body {{
        background: #161616;
        color: #eeeeee;
        font-family: Arial, sans-serif;
        margin: 24px;
    }}

    .line {{
        display: flex;
        font-family: monospace;
        font-size: 14px;
        line-height: 1.65;
        white-space: pre;
        min-height: 23px;
    }}

    .lineno {{
        width: 65px;
        flex-shrink: 0;
        color: #999999;
        text-align: right;
        padding-right: 15px;
    }}

    .weight {{
        width: 65px;
        flex-shrink: 0;
        color: #dddddd;
    }}

    .code {{
        white-space: pre;
        tab-size: 4;
    }}

    .line:hover {{
        outline: 1px solid #eeeeee;
    }}

    .legend {{
        width: 320px;
        height: 16px;
        background: linear-gradient(
            to right,
            #161616,
            #eab308,
            #f97316,
            #ef4444
        );
        border-radius: 4px;
    }}

    .controls {{
        position: sticky;
        top: 0;
        background: #161616;
        padding: 12px 0;
        z-index: 10;
    }}

    .hide-inactive .inactive {{
        display: none;
    }}
</style>
</head>

<body>

<div class="controls">
    <h2>Patch ({row}, {col}) → Code Attribution</h2>

    <p>
        Grid: {grid} × {grid} |
        Patch index: {patch_idx} |
        Active lines: {int((line_weights > 0).sum())}
        / {len(lines)}
    </p>

    <div class="legend"></div>

    <p>0.0 — {max_weight:.4f}</p>

    <label>
        <input type="checkbox"
            onchange="document.getElementById('source')
            .classList.toggle('hide-inactive', this.checked)">
        Show only attributed lines
    </label>
</div>

<div id="source">
    {''.join(html_lines)}
</div>

</body>
</html>
"""

    out_path = folder / (
        f"patch_{row}_{col}_code_heatmap_{grid}.html"
    )

    out_path.write_text(document, encoding="utf-8")

    np.save(
        folder / f"patch_{row}_{col}_line_weights_{grid}.npy",
        line_weights,
    )

    print(f"Saved code heatmap to: {out_path}")

    return line_weights

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=str, help="Existing output folder")
    parser.add_argument("--grid", type=int, default=16, help="Patch grid size")
    parser.add_argument("--patch", nargs=2, type=int, metavar=("ROW", "COL"))
    parser.add_argument("--snippet", type=int, default=None)
    parser.add_argument("--topk", type=int, default=10)
    args = parser.parse_args()

    folder = Path(args.folder)
    render_path = folder / "render.png"
    prov_path = folder / "provenance.json"
    npz_path = folder / "patch_attribution.npz"

    img = load_render_image(render_path)
    snippets, objects, prov = load_snippets(prov_path)
    npz = np.load(npz_path)

    mat, key = pick_patch_matrix(npz, args.grid)
    print(f"Loaded matrix key: {key}, shape={mat.shape}")

    grid_overlay_path = folder / f"grid_overlay_{args.grid}.png"
    draw_grid_overlay(img, args.grid, grid_overlay_path)

    if args.patch is not None:
        row, col = args.patch

        print_top_snippets_for_patch(
            mat,
            snippets,
            args.grid,
            row,
            col,
            topk=args.topk,
        )

        visualize_patch_code(
            mat=mat,
            snippets=snippets,
            folder=folder,
            grid=args.grid,
            row=row,
            col=col,
        )
    if args.snippet is not None:
        out_path = folder / f"snippet_{args.snippet}_heatmap_{args.grid}.png"
        visualize_snippet(mat, snippets, img, args.grid, args.snippet, out_path)


if __name__ == "__main__":
    main()