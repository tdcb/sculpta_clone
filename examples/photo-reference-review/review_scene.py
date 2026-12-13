import json
import sys
from pathlib import Path

import bpy
from mathutils import Vector


prefix = Path(sys.argv[sys.argv.index("--") + 1])
config = json.loads(Path(sys.argv[-1]).read_text(encoding="utf-8"))
collections = {}


def aim(obj, point):
    obj.rotation_euler = (Vector(point) - obj.location).to_track_quat("-Z", "Y").to_euler()


def collection_for(path):
    parent = scene.collection
    labels = []
    for label in path.split("/"):
        labels.append(label)
        key = "/".join(labels)
        if key not in collections:
            collections[key] = bpy.data.collections.new(label)
            parent.children.link(collections[key])
        parent = collections[key]
    return parent


def relink(obj, target):
    target.objects.link(obj)
    for old in list(obj.users_collection):
        if old != target:
            old.objects.unlink(obj)


bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(prefix) + ".glb")
scene = bpy.context.scene
meshes = [obj for obj in scene.objects if obj.type == "MESH"]
triangles = 0
points = []
groups = {}
for obj in meshes:
    path = config["collections"].get(obj.name, "Model")
    relink(obj, collection_for(path))
    groups[path] = groups.get(path, 0) + 1
    obj.data.calc_loop_triangles()
    triangles += len(obj.data.loop_triangles)
    points.extend(obj.matrix_world @ Vector(corner) for corner in obj.bound_box)

if not points:
    raise ValueError("No mesh geometry to review")
for collection in list(bpy.data.collections):
    if not collection.all_objects:
        bpy.data.collections.remove(collection)

for material in bpy.data.materials:
    settings = config.get("materials", {}).get(material.name)
    if not settings or not material.use_nodes:
        continue
    nodes = material.node_tree.nodes
    shader = next(node for node in nodes if node.type == "BSDF_PRINCIPLED")
    if "color" in settings:
        shader.inputs["Base Color"].default_value = (*settings["color"], 1)
        material.diffuse_color = (*settings["color"], 1)
    shader.inputs["Roughness"].default_value = settings["roughness"]
    if settings.get("grain"):
        coords = nodes.new("ShaderNodeTexCoord")
        noise = nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 4200
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = settings["grain"]
        bump.inputs["Distance"].default_value = 0.00007
        links = material.node_tree.links
        links.new(coords.outputs["Object"], noise.inputs["Vector"])
        links.new(noise.outputs["Fac"], bump.inputs["Height"])
        links.new(bump.outputs["Normal"], shader.inputs["Normal"])

center = Vector([(min(p[i] for p in points) + max(p[i] for p in points)) / 2 for i in range(3)])
diameter = max((point - center).length for point in points) * 2
studio = collection_for("Studio")

world = bpy.data.worlds.new("Review lighting")
world.use_nodes = True
nodes, links = world.node_tree.nodes, world.node_tree.links
ambient = nodes["Background"]
ambient.inputs[0].default_value = (0.9, 0.94, 1, 1)
ambient.inputs[1].default_value = 0.4
backdrop = nodes.new("ShaderNodeBackground")
backdrop.inputs["Color"].default_value = (0.92, 0.92, 0.92, 1)
mix = nodes.new("ShaderNodeMixShader")
links.new(nodes.new("ShaderNodeLightPath").outputs["Is Camera Ray"], mix.inputs[0])
links.new(ambient.outputs[0], mix.inputs[1])
links.new(backdrop.outputs[0], mix.inputs[2])
links.new(mix.outputs[0], nodes["World Output"].inputs["Surface"])
scene.world = world

for label, direction, power, size in [
    ("Key", (-0.7, -0.75, 1.15), 58, 1.15),
    ("Fill", (0.9, -0.6, 0.65), 31, 0.95),
    ("Rim", (0.1, 0.8, 0.95), 40, 0.8),
]:
    light = bpy.data.lights.new(label, "AREA")
    light.energy, light.shape, light.size = power * diameter**2, "DISK", size * diameter
    obj = bpy.data.objects.new(label, light)
    studio.objects.link(obj)
    obj.location = center + Vector(direction) * diameter
    aim(obj, center)

scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = 16
scene.cycles.use_denoising = True
scene.view_settings.view_transform = "Standard"
scene.render.resolution_x = 800
scene.render.resolution_y = 600
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"

for name, direction in {
    "front": (0, -1, 0), "right": (1, 0, 0), "top": (0, 0, 1), "iso": (1, -0.8, 0.76)
}.items():
    camera = bpy.data.cameras.new(name)
    camera.type = "ORTHO"
    camera.clip_start = diameter / 1000
    camera.clip_end = diameter * 10
    obj = bpy.data.objects.new(name, camera)
    studio.objects.link(obj)
    obj.location = center + Vector(direction).normalized() * diameter * 2
    aim(obj, center)
    rotation = obj.rotation_euler.to_matrix()
    local = [rotation.transposed() @ (point - center) for point in points]
    limits = [(min(p[i] for p in local), max(p[i] for p in local)) for i in (0, 1)]
    offset = Vector([sum(bounds) / 2 for bounds in limits] + [0])
    obj.location += rotation @ offset
    width, height = (hi - lo for lo, hi in limits)
    camera.ortho_scale = max(width, height * 4 / 3) * 1.19
    scene.camera = obj
    scene.render.filepath = str(prefix) + f"-{name}.png"
    bpy.ops.render.render(write_still=True)

scene.render.filepath = "//review.png"
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=str(prefix) + ".blend")
Path(str(prefix) + "-blender.json").write_text(json.dumps({
    "objects": len(meshes), "triangles": triangles, "collections": groups,
}, indent=2), encoding="utf-8")
