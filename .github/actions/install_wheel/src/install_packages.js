import * as core from '@actions/core';
import { exec as actionsExec } from '@actions/exec';
import { readdir } from 'fs/promises';
import path from 'path';
import { exec } from 'child_process';
import { promisify } from 'util';

const execAsync = promisify(exec);

async function getPythonVersion() {
  const { stdout } = await execAsync('python --version');
  const versionMatch = stdout.match(/Python (\d+)\.(\d+)\.(\d+)/);
  if (versionMatch) {
    return {
      major: versionMatch[1],
      minor: versionMatch[2],
      patch: versionMatch[3]
    };
  } else {
    throw new Error('Unable to detect Python version');
  }
}

async function resolveWheels(packages, localWheelDir, pythonVersion) {
  const pythonTag = `${pythonVersion.major}${pythonVersion.minor}`;
  core.info(
    `Looking for cp${pythonTag} and generic wheels in ${localWheelDir}`
  );
  const localWheels = {};
  if (localWheelDir) {
    const entries = await readdir(localWheelDir);
    const wheels = entries
      .filter(entry => entry.endsWith('.whl'))
      .map(entry => path.join(localWheelDir, entry));
    core.debug(`Found wheels: ${wheels}`);
    for (const whl of wheels) {
      const packageName = path.basename(whl).split('-')[0];
      const wheelPythonVersion = path.basename(whl).match(/cp(\d{2,3})/);
      if (
        !wheelPythonVersion ||
        wheelPythonVersion[1] === `${pythonVersion.major}${pythonVersion.minor}`
      ) {
        localWheels[packageName] = whl;
      }
    }
  }

  return packages.map(pkg => {
    const packageName = pkg.split('[')[0];
    const wheelPath = localWheels[packageName];
    if (!wheelPath) {
      throw new Error(`Package ${pkg} not found locally.`);
    }
    core.info(`${pkg}: ${wheelPath}`);
    return wheelPath + pkg.slice(packageName.length);
  });
}

async function installPackages(args) {
  const maxAttempts = 3;
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    const label = `pip install (attempt ${attempt}/${maxAttempts})`;
    const start = performance.now();
    const elapsed = () => `${((performance.now() - start) / 1000).toFixed(1)}s`;
    try {
      await core.group(label, () =>
        actionsExec('python', ['-m', 'pip', 'install', ...args])
      );
      core.info(`${label} succeeded in ${elapsed()}`);
      return;
    } catch (error) {
      const message = `${label} failed after ${elapsed()}: ${error.message}`;
      if (attempt === maxAttempts) throw new Error(message);
      const delay = 2 ** (attempt - 1);
      core.warning(`${message}. Retrying in ${delay}s.`);
      await new Promise(resolve => setTimeout(resolve, delay * 1000));
    }
  }
}

async function run() {
  try {
    const packagesInput = core.getInput('packages');
    const localWheelDir = core.getInput('local_wheel_dir') || null;
    const packages = packagesInput.split(';');
    const requirementsFiles = core
      .getInput('requirements_files')
      .split(';')
      .filter(Boolean)
      .map(reqFile => path.normalize(reqFile));
    const normalizedLocalWheelDir = localWheelDir
      ? path.normalize(localWheelDir)
      : null;

    const pythonVersion = await core.group(
      'Detect Python version',
      async () => {
        const version = await getPythonVersion();
        core.info(`Python ${version.major}.${version.minor}.${version.patch}`);
        return version;
      }
    );
    const wheelPaths = await core.group(
      'Resolve local wheels and requirements',
      async () => {
        for (const file of requirementsFiles)
          core.info(`Requirements: ${file}`);
        return resolveWheels(packages, normalizedLocalWheelDir, pythonVersion);
      }
    );
    const requirementsArgs = requirementsFiles.flatMap(file => ['-r', file]);
    await installPackages([...wheelPaths, ...requirementsArgs]);
  } catch (error) {
    core.setFailed(error.message);
  }
}

run();
