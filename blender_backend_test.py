from blender_backend import render_scene

script = """
import bpy
from mathutils import Vector

bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete()


def material(name, color):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1.0)
    return mat


red = material("Red", (0.8, 0.05, 0.05))
blue = material("Blue", (0.05, 0.1, 0.8))
gray = material("Gray", (0.6, 0.6, 0.6))

# Cube
bpy.ops.mesh.primitive_cube_add(
    size=2,
    location=(-1.5, 0, 1),
)
bpy.context.object.data.materials.append(red)

# Sphere
bpy.ops.mesh.primitive_uv_sphere_add(
    radius=1,
    location=(1.5, 0, 1),
)
bpy.context.object.data.materials.append(blue)

# Ground
bpy.ops.mesh.primitive_plane_add(size=200)
bpy.context.object.data.materials.append(gray)

# Camera
bpy.ops.object.camera_add(location=(6, -10, 5))
camera = bpy.context.object

target = Vector((0, 0, 1))
direction = target - camera.location

camera.rotation_euler = direction.to_track_quat(
    '-Z', 'Y'
).to_euler()

camera.data.lens = 45
bpy.context.scene.camera = camera
"""

outputs = render_scene(
    script=script,
    output_dir="./outputs/test",
    resolution=(768, 512),
)

print(outputs)