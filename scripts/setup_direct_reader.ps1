param()
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$python = 'C:/Users/Aaron/miniconda3/envs/PokemonChampBot/python.exe'
$toolDir = Join-Path $projectRoot 'vendor/direct_reader'
New-Item -ItemType Directory -Path $toolDir -Force | Out-Null
& $python -m pip install --disable-pip-version-check --no-compile --only-binary=:all: --upgrade --target (Join-Path $toolDir 'python') frida==17.17.0
if ($LASTEXITCODE -ne 0) { throw 'Frida Python dependency installation failed' }
$downloads = @(
    @('https://github.com/frida/frida/releases/download/17.17.0/frida-server-17.17.0-android-x86_64.xz', 'frida-server-17.17.0-android-x86_64.xz', '5f0671fbeaee0b1ee66b1536c3eae966d58765b7e3954ea49932e5931e43bd6c'),
    @('https://registry.npmjs.org/frida-il2cpp-bridge/-/frida-il2cpp-bridge-0.14.0.tgz', 'bridge-0.14.0.tgz', '7329b73839edc1c7dadb407a4267d036fced4eff78ebf5a6840193111203731b')
)
foreach ($entry in $downloads) {
    $destination = Join-Path $toolDir $entry[1]
    Invoke-WebRequest -Uri $entry[0] -OutFile $destination
    if ((Get-FileHash -LiteralPath $destination -Algorithm SHA256).Hash.ToLowerInvariant() -ne $entry[2]) {
        throw "Checksum mismatch: $($entry[1])"
    }
}
@'
import lzma, pathlib, sys
p = pathlib.Path(sys.argv[1])
name = 'frida-server-17.17.0-android-x86_64'
(p / name).write_bytes(lzma.decompress((p / (name + '.xz')).read_bytes()))
'@ | & $python - $toolDir
if ($LASTEXITCODE -ne 0) { throw 'Frida server decompression failed' }
& tar -xf (Join-Path $toolDir 'bridge-0.14.0.tgz') -C $toolDir
if ($LASTEXITCODE -ne 0) { throw 'IL2CPP bridge extraction failed' }
Write-Output 'Pinned reader tooling prepared under vendor/direct_reader. No emulator settings changed.'
