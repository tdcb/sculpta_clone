# Render a Sculta model in Jolteon

Use Sculta to build and export geometry, then use [Jolteon](https://github.com/wrong-nebula/jolteon) to set the camera and lights and render a PNG. This example uses the CPU renderer; it does not need Blender or a GPU.

You need Node.js/npm and a `jolteon` executable on your PATH. Build the CPU CLI using the [Jolteon setup instructions](https://github.com/wrong-nebula/jolteon#quickstart). The commands below were tested with `sculta-3d@0.4.6` and [Jolteon commit `211fdc4`](https://github.com/wrong-nebula/jolteon/tree/211fdc43be42782a6597f5432a77b14f6e5b5b29).

## Export both parts

In an empty directory, create a blue base and an orange cap:

```bash
cat > model.sculta <<'SCULTA'
base = box(2.4, 1.6, 0.25, z0=0) | mat("base_blue", color=(0.12, 0.32, 0.72), roughness=0.35)
cap = cyl(0.50, 0.65, z0=0.25) | mat("cap_orange", color=(0.90, 0.37, 0.12), roughness=0.4)
SCULTA

npx -y sculta-3d@0.4.6 eval --strict --scene --out model.glb model.sculta
```

Expect `parts=2` and `WT=ok` for both parts. The `--scene` flag keeps the two named parts in the same GLB without a boolean union.

## Set up and render the shot

Keep `shot.jolt` beside `model.glb`: the import path is relative to the script. The GLB carries the meshes and their materials. The camera and light rig live in the Jolteon script, not in Sculta's export.

```bash
cat > shot.jolt <<'JOLT'
model = import("model.glb")
rig = env("studio_3point", ev=0.0)
  + area_light("key", size=(2.5, 1.8), ev=3.0, temp=5500) | aim(model, az=35, el=45, dist=4.0)
cam = camera(fov=38) | frame(model, fill=0.70, az=32, el=25)
render(engine="fast", res=(512, 512), strict=true)
JOLT

jolteon eval shot.jolt --backend cpu --out shot.png
```

Open `shot.png`. Both colored parts should be visible. The render summary should report `strict=PASS`, two objects (`base` and `cap`), and a key light and environment light. To try a different angle, edit `az` in `frame(...)` and rerun only the Jolteon command; there is no need to rebuild the GLB.
