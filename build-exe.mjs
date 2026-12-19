// Bundles seppi.mjs into a single self-contained exe using Node's SEA support.
// Usage: node build-exe.mjs [--out seppi.exe]
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);

const __dirname = path.dirname(fileURLToPath(import.meta.url));

// esbuild is only needed at build time to convert ESM -> CJS for the SEA blob.
function bundleToCjs(sourcePath, outFile) {
  try {
    const esbuild = require('esbuild');
    const pkg = JSON.parse(fs.readFileSync(path.join(__dirname, 'package.json'), 'utf8'));
    esbuild.buildSync({
      entryPoints: [sourcePath],
      outfile: outFile,
      bundle: true,
      platform: 'node',
      format: 'cjs',
      target: 'node20',
      define: { PKG_VERSION: JSON.stringify(pkg.version) },
    });
    return true;
  } catch (e) {
    console.error('esbuild error:', e.message);
    return false;
  }
}

const OUT = process.argv.includes('--out')
  ? process.argv[process.argv.indexOf('--out') + 1]
  : path.join(__dirname, 'seppi.exe');

const nodeMajor = Number(process.versions.node.split('.')[0]);
if (nodeMajor < 20) {
  console.error('Node >= 20 is required to build (found ' + process.versions.node + ')');
  process.exit(1);
}

const target = path.join(__dirname, '.seppi-sea');
fs.mkdirSync(target, { recursive: true });
fs.mkdirSync(path.dirname(path.resolve(OUT)), { recursive: true });
const blobPath = path.join(target, 'sea.bin');
const configPath = path.join(target, 'sea-config.json');

// The SEA blob always runs the entry as CommonJS on this Node version, so the
// ESM source is bundled to CJS first (esbuild, build-time only). The shipped
// seppi.mjs stays the source of truth for `node seppi.mjs` use.
const entry = path.join(target, 'seppi.cjs');
if (!fs.existsSync(path.join(__dirname, 'node_modules', 'esbuild'))) {
  console.error('esbuild is required to build the exe: npm install esbuild');
  process.exit(1);
}
if (!bundleToCjs(path.join(__dirname, 'seppi.mjs'), entry)) {
  console.error('esbuild bundling failed.');
  process.exit(1);
}

fs.writeFileSync(configPath, JSON.stringify({
  main: entry,
  output: blobPath,
  disableExperimentalSEAWarning: true,
}));
execFileSync(process.execPath, ['--experimental-sea-config', configPath], { stdio: 'inherit' });

const exe = OUT.endsWith('.exe') ? OUT : OUT + '.exe';
fs.copyFileSync(process.execPath, exe);

// Inject the SEA payload with postject: local node_modules first, then npx.
function tryInject(cmdArgs) {
  try {
    execFileSync(cmdArgs[0], cmdArgs.slice(1), { stdio: 'inherit' });
    return true;
  } catch {
    return false;
  }
}

const localPostject = path.join(__dirname, 'node_modules', 'postject', 'dist', 'cli.js');
const injected = fs.existsSync(localPostject)
  ? tryInject([process.execPath, localPostject, exe, 'NODE_SEA_BLOB', blobPath,
      '--sentinel-fuse', 'NODE_SEA_FUSE_fce680ab2cc467b6e072b8b5df1996b2'])
  : tryInject(['npx', '--yes', 'postject@latest', exe, 'NODE_SEA_BLOB', blobPath,
      '--sentinel-fuse', 'NODE_SEA_FUSE_fce680ab2cc467b6e072b8b5df1996b2']);

if (!injected) {
  console.error('postject injection failed — seppi.exe was not produced.');
  console.error('Run `npm install postject` in this folder, or use `node seppi.mjs` directly.');
  process.exit(1);
}

fs.unlinkSync(blobPath);
console.log('Built ' + exe + ' (' + (fs.statSync(exe).size / 1048576).toFixed(1) + ' MB)');