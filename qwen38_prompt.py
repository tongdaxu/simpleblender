"""Local Qwen3.8-27B reconstruction with a bundled Blender prelude."""
from pathlib import Path


def uses_helpers(llm):
    return (llm.backend == "vllm" and llm.model == "Qwen/Qwen3.8-27B"
            and not llm.vllm_thinking)


def prelude(width, height):
    scale = max(width, height)
    source = Path(__file__).with_name('qwen38_geometry.py').read_text()
    return f'_frame_scale = ({width/scale}, {height/scale})\n' + source + '\n'


def scene_prompt(base, llm, width, height):
    if not uses_helpers(llm):
        return base
    # The shared grounding list frequently produces prose outside Python comments.
    start = base.find("Annotate the reconstruction")
    end = base.find("Allowed features", start)
    if 0 <= start < end:
        base = base[:start] + base[end:]
    return base + """

The renderer prepends a tested Python library and an active orthographic
camera (ortho_scale=256) to your output. Return ONLY the Python scene body:
color variables, loops and calls to these existing functions.
Do not define the library, import bpy, or create a camera. Use these exact calls:

box(name, x0, y0, x1, y1, layer, color)  # opposite corners
panel(name, points, layer, color)  # solid, points = clockwise list of (x,y)
oval(name, x, y, rx, ry, layer, color, tilt=0)  # center, radii, clockwise degrees
loft(name, rows, layer, color)  # tapered body; rows = list of (center_x,y,half_width) from top down
tube(name, path, radius, layer, color)  # bent solid through list of (x,y)
rod(name, a, b, radius, layer, color)  # endpoints a,b are (x,y) tuples

Use a 256x256 grid from top left (0,0) to bottom right (256,256) for all
geometry, regardless of actual resolution.\x20
Use quoted names and '#RRGGBB' colors. HIGHER layers are closer. Build from
back to front: fill the frame with observed background surfaces at layers 0-3,
surroundings 4-9, main shapes 10-19, details 20-39. Increment layer for
overlapping parts. Example syntax:
box('base', 20,70,230,190, 8, '#784125')
panel('inset', [(25,75),(222,82),(217,180),(26,185)], 9, '#AA7240')
oval('knob',185,119,6,8, 10, '#321814')
tube('edge', [(26,91),(70,88),(210,89)], 1.5, 11, '#DBB987')

Spend your output on accurate visible geometry. Trace silhouettes with
panels of 8-20 vertices. Use lofts for bodies, tilted ovals for organic parts,
tubes for bent limbs, contours, seams, trim and fine linear features. Preserve
perspective by matching slant and convergence. Match crops and poses. Include
distinctive facial features, hair sections, fingers, clothing folds, object
edges, structural details and local color variation where visible. Use loops
for patterns and repeated parts. Aim for 60-100 pieces on rich scenes.
First line MUST be a Python color assignment, e.g. bg = '#DFDAD2'.
Immediately build the scene. No preamble, no bullet lists, no grounding
section. If adding comments, use only short inline Python # comments after
calls. End with the last geometry call. Keep the code compact.
"""
