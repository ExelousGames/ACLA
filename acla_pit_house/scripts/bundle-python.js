const fs = require('node:fs/promises');
const path = require('node:path');
const { execFileSync } = require('node:child_process');

// A Windows venv's python.exe is a redirector to the build machine's Python.
// Keep the existing reader paths, but ship a real interpreter alongside the installed packages.
module.exports = async ({ electronPlatformName, appOutDir, packager }) => {
    if (electronPlatformName !== 'win32') return;
    const python = path.join(packager.projectDir, '.venv/py-scripts-prod/Scripts/python.exe');
    const home = execFileSync(python, ['-c', 'import sys; print(sys.base_prefix)'],
        { encoding: 'utf8', windowsHide: true }).trim();
    const target = path.join(appOutDir, 'resources/python-env/Scripts');
    await fs.mkdir(target, { recursive: true });
    for (const file of await fs.readdir(home)) {
        if (/^(python\.exe|python\d+\.dll|vcruntime.*\.dll|LICENSE\.txt)$/i.test(file)) {
            await fs.copyFile(path.join(home, file), path.join(target, file));
        }
    }
    for (const folder of ['DLLs', 'Lib']) {
        await fs.cp(path.join(home, folder), path.join(target, folder), {
            recursive: true,
            filter: source => !['site-packages', '__pycache__', 'test'].includes(path.basename(source)),
        });
    }
    await fs.writeFile(path.join(target, 'python._pth'), '.\nDLLs\nLib\n../Lib/site-packages\n../../py-scripts\nimport site\n');
};
