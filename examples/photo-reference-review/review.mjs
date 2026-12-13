import { spawnSync } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const [cli, blender, source, output, selectedStage] = process.argv.slice(2);
const stages = ['01-blockout', '02-details', '03-final'];
if (!cli || !blender || !source || !output) {
  throw new Error('Usage: node review.mjs <sculta.mjs> <blender> <revision-dir> <output-dir> [stage]');
}
if (selectedStage && !stages.includes(selectedStage)) {
  throw new Error(`Unknown stage: ${selectedStage}. Choose ${stages.join(', ')}.`);
}

const scriptDir = dirname(fileURLToPath(import.meta.url));
const out = resolve(output);
mkdirSync(out, { recursive: true });

function run(program, args) {
  const result = spawnSync(program, args, { encoding: 'utf8', maxBuffer: 16 * 1024 * 1024 });
  if (result.error) throw result.error;
  if (result.status !== 0) {
    throw new Error(`${program} failed (${result.status}):\n${result.stderr}\n${result.stdout}`);
  }
  return result.stdout;
}

const report = [];
for (const stage of selectedStage ? [selectedStage] : stages) {
  const input = resolve(source, `${stage}.sculta`);
  const prefix = join(out, stage);
  const evaluation = run(process.execPath, [
    resolve(cli), 'eval', '--strict', '--scene', '--critique', '--json', '--out', `${prefix}.glb`, input,
  ]);
  writeFileSync(`${prefix}-sculta.json`, evaluation);
  const mesh = JSON.parse(evaluation);
  if (!mesh.ok || !Object.keys(mesh.parts).length) throw new Error(`Invalid or empty stage: ${stage}`);

  console.log(`Rendering ${stage}`);
  const log = run(resolve(blender), [
    '-b', '-t', '4', '--factory-startup', '--python-exit-code', '1',
    '--python', join(scriptDir, 'review_scene.py'), '--', prefix, resolve(source, 'scene.json'),
  ]);
  writeFileSync(`${prefix}-blender.log`, log);
  const scene = JSON.parse(readFileSync(`${prefix}-blender.json`, 'utf8'));
  const parts = Object.values(mesh.parts);
  const triangles = parts.reduce((sum, part) => sum + part.tris, 0);
  if (scene.objects !== parts.length || scene.triangles !== triangles) {
    throw new Error(`GLB round-trip mismatch in ${stage}`);
  }
  const stageReport = {
    stage, objects: scene.objects, triangles, collections: scene.collections,
    intersectingPairs: (mesh.lint?.text?.match(/=INTERSECTING\b/g) ?? []).length,
  };
  writeFileSync(`${prefix}-review.json`, JSON.stringify(stageReport, null, 2) + '\n');
  report.push(stageReport);
}
if (!selectedStage) {
  writeFileSync(join(out, 'review.json'), JSON.stringify(report, null, 2) + '\n');
}
