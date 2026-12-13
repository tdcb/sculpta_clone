# Photo reference to Blender review

This optional example keeps three editable Sculta-Pipe revisions and renders four
review views of each revision using Blender. It uses the npm/WASM CLI and needs
no Blender add-on. Run with Node.js 18+, Sculta 0.4.6 or later, and a Blender
installation with Cycles and the built-in glTF importer.

## Prepare the revisions

Start with the original photo and any known measurements. An image generator
can propose a front, right, top, and three-quarter material reference. Keep the
original photo alongside it. Generated views may invent hidden features and
disagree with one another; treat material and silhouette cues as suggestions.
The example runs offline and takes completed Sculta scripts as input.

Create these files in a revision directory:

1. `01-blockout.sculta` — build the main solids. Review overall proportions,
   part separation, and silhouette from all four angles.
2. `02-details.sculta` — apply the review findings and add visible details
   and materials. Review feature counts, placement, and occlusion.
3. `03-final.sculta` — resolve flagged geometry and check the final views
   against the source photo and known dimensions.
4. `scene.json` — map part names to collections and optionally override
   Blender materials. All material colors are linear RGB. `grain` is a
   procedural bump strength and assumes a model expressed in metres at
   Blender import. This grain is available in the .blend file.

```json
{
  "collections": {
    "body": "Product/Chassis",
    "cover": "Product/Covers"
  },
  "materials": {
    "polymer": { "color": [0.03, 0.032, 0.037], "roughness": 0.65, "grain": 0.18 }
  }
}
```

From the repository root, process the revisions with:

```sh
node examples/photo-reference-review/review.mjs /path/to/sculta.mjs /path/to/blender ./revisions ./review
```

The CLI path can point to `bin/sculta.mjs` in an unpacked `sculta-3d` npm
package. For a live review loop, append `01-blockout`, `02-details`, or
`03-final` to run a single stage. Review that stage's PNGs and diagnostics
before writing the next script. Omit the stage to reproduce the full
comparison and generate the combined `review.json`.

Each pass exports a strict GLB, diagnostic JSON, a grouped Blender scene, and
front, right, top and three-quarter PNGs from the actual mesh. Unmapped parts
go into **Model**. The cameras and lights live under **Studio**. Mesh objects
remain individually editable. The runner checks the part and triangle counts
across export/import. Read `review.json` alongside the per-stage diagnostics
to assess intersecting pairs, which can include deliberate display overlaps.
