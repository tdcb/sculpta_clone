# Export a smaller GLB for the web

Sculta writes plain float GLBs by default. Pass `--quantize` to store vertex attributes as small integers instead: positions as normalized `UNSIGNED_SHORT`, normals and tangents as normalized `BYTE`. The file declares `KHR_mesh_quantization`, which needs no decoder on the page, and the dequantization transform is folded into each mesh node so the model loads at the same size and place.

```sh
sculta eval --strict --scene --quantize --out desk.glb desk.sculta
```

The same option is available on every command that writes a GLB (`eval`, and `--scene` exports). It is off by default, so existing files stay byte-for-byte core glTF 2.0.

## What gets smaller

| Attribute | Plain | Quantized | Bytes per vertex |
| --- | --- | --- | ---: |
| `POSITION` | `FLOAT` VEC3 | `UNSIGNED_SHORT` normalized VEC3, stride 8 | 12 → 8 |
| `NORMAL` | `FLOAT` VEC3 | `BYTE` normalized VEC3, stride 4 | 12 → 4 |
| `TANGENT` | `FLOAT` VEC4 | `BYTE` normalized VEC4 | 16 → 4 |
| `TEXCOORD_0` | `FLOAT` VEC2 | unchanged | 8 → 8 |

A static mesh with UVs and tangents goes from 48 to 24 bytes per vertex. Texture coordinates stay float on purpose: dequantizing them needs a `KHR_texture_transform` on every material that samples them, so that is left for a later change.

The loss is bounded by the quantization grid: a position error of at most the mesh extent divided by 65535, and a normal or tangent error of at most 1/127. `load_scene()` reads the file back, including the node transform, so a round trip keeps the same bounds and volume to within that grid.

## Compress the file further

Quantization is geometry-only. The GLB is still a normal binary glTF, so a web server can compress it in transit:

```sh
brotli -q 11 desk.glb -o desk.glb.br
```

For more, [`@gltf-transform/cli`](https://gltf-transform.dev/) can quantize, optimize and compress an existing file:

```sh
npx @gltf-transform/cli quantize desk.glb desk-quantized.glb
npx @gltf-transform/cli meshopt desk-quantized.glb desk-meshopt.glb
npx @gltf-transform/cli draco desk-quantized.glb desk-draco.glb
```

`gltfpack` from [meshoptimizer](https://github.com/zeux/meshoptimizer) is another option:

```sh
gltfpack -i desk.glb -o desk-pack.glb -cc
```

`EXT_meshopt_compression` and `KHR_draco_mesh_compression` are decoders, not just codecs: the page must load the matching decoder before the GLB. `KHR_mesh_quantization`, which `--quantize` writes, has no decoder at all.

## Loading a compressed GLB back

A GLB that lists Draco or meshopt in `extensionsRequired` keeps its geometry only in compressed form, so Sculta stops before reading buffers and names the extension it cannot decode:

```text
ERR: line 1: load_scene(): GLB requires glTF extension 'KHR_draco_mesh_compression', which this importer cannot decode. Write an uncompressed copy first with `gltf-transform copy in.glb out.glb`.
```

Write an uncompressed copy and load that:

```sh
gltf-transform copy desk-draco.glb desk-copied.glb
```

For `KHR_meshopt_compression`, use `gltfpack -i in.glb -o out.glb -noq`. An extension listed only in `extensionsUsed` is optional, and the uncompressed fallback data is read as usual.

## Check the result

The [Khronos glTF Validator](https://github.com/KhronosGroup/glTF-Validator) accepts quantized files (the extension is ratified). To inspect the extension list and accessor types:

```sh
python3 - <<'PY'
import json, struct
from pathlib import Path

data = Path("desk.glb").read_bytes()
size, kind = struct.unpack_from("<I4s", data, 12)
assert kind == b"JSON"
gltf = json.loads(data[20:20 + size])
print("required", gltf.get("extensionsRequired", []))
for acc in gltf["accessors"]:
    print(acc.get("type"), acc.get("componentType"), acc.get("normalized", False))
PY
```
