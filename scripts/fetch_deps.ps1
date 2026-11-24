# Downloads the Phase 3 binaries and models into third_party/ and models/.
# Neither directory is committed to git. Safe to re-run: existing files are kept.
#
#   powershell -ExecutionPolicy Bypass -File scripts\fetch_deps.ps1 [-Cuda]
#
# -Cuda also fetches what the CUDA build (CMake preset msvc-cuda) needs: the
# ONNX Runtime CUDA package (172 MB) and NVIDIA's CUDA 12 runtime, cuBLAS,
# cuFFT and cuDNN 9 DLLs from their PyPI wheels (about 1.5 GB to download,
# 2.1 GB installed, NVIDIA license). Needs Python with pip.

param([switch]$Cuda)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'  # Invoke-WebRequest is very slow with the progress bar on
$Root = Split-Path $PSScriptRoot -Parent

$OrtVersion = '1.24.4'
$DirectMLVersion = '1.15.4'

function Get-NuGetPackage([string]$Id, [string]$Version, [string]$Destination) {
  if (Test-Path $Destination) { return }
  $lower = $Id.ToLower()
  $zip = "$Destination.zip"
  Write-Host "Fetching $Id $Version"
  Invoke-WebRequest "https://api.nuget.org/v3-flatcontainer/$lower/$Version/$lower.$Version.nupkg" -OutFile $zip
  Expand-Archive $zip $Destination
  Remove-Item $zip
}

function Get-Model([string]$Name, [string]$Url, [string]$Sha256) {
  $out = Join-Path $Root "models\$Name"
  if (-not (Test-Path $out)) {
    Write-Host "Fetching $Name"
    # Download beside the target and rename on success, so an interrupted
    # download never leaves a partial model that later runs would keep.
    Invoke-WebRequest $Url -OutFile "$out.part"
    Move-Item "$out.part" $out
  }
  $actual = (Get-FileHash $out -Algorithm SHA256).Hash
  if ($Sha256 -and $actual -ne $Sha256) { throw "$Name checksum mismatch: $actual" }
  Write-Host "$Name  sha256 $actual"
}

New-Item -ItemType Directory -Force (Join-Path $Root 'third_party'), (Join-Path $Root 'models') | Out-Null

# ONNX Runtime with the DirectML execution provider (any DirectX 12 GPU), plus
# the DirectML redistributable it requires.
Get-NuGetPackage 'Microsoft.ML.OnnxRuntime.DirectML' $OrtVersion (Join-Path $Root "third_party\onnxruntime-directml")
Get-NuGetPackage 'Microsoft.AI.DirectML' $DirectMLVersion (Join-Path $Root "third_party\directml")

if ($Cuda) {
  # ONNX Runtime with the CUDA execution provider. Its onnxruntime_providers_cuda.dll
  # imports CUDA 12 (cudart64_12, cublas64_12, cublasLt64_12, cufft64_11) and cuDNN 9.
  Get-NuGetPackage 'Microsoft.ML.OnnxRuntime.Gpu.Windows' $OrtVersion (Join-Path $Root "third_party\onnxruntime-cuda")
  $wheels = Join-Path $Root 'third_party\cuda-wheels'
  if (-not (Test-Path $wheels)) {
    Write-Host 'Fetching NVIDIA CUDA 12 runtime, cuBLAS, cuFFT and cuDNN 9 wheels'
    python -I -m pip install --disable-pip-version-check --no-deps --only-binary=:all: --target $wheels `
      nvidia-cuda-runtime-cu12==12.9.79 nvidia-cublas-cu12==12.9.2.10 nvidia-cufft-cu12==11.4.1.4 `
      nvidia-cudnn-cu12==9.28.1.4
    if ($LASTEXITCODE -ne 0) { Remove-Item -Recurse -Force $wheels; throw 'pip install of the NVIDIA wheels failed' }
  }
}

# Depth Anything V2 Small, metric indoor head (Hypersim), dynamic input size. Apache-2.0.
Get-Model 'depth_anything_v2_vits_indoor_dynamic.onnx' `
  'https://github.com/fabio-sim/Depth-Anything-ONNX/releases/download/v2.0.0/depth_anything_v2_vits_indoor_dynamic.onnx' `
  '2E25A3F332B34D885A1B3059CAB471F7916A36099325810821B2D6E0471F74AD'

# SuperPoint keypoints + descriptors. Magic Leap weights: non-commercial research use only.
Get-Model 'superpoint.onnx' `
  'https://github.com/fabio-sim/LightGlue-ONNX/releases/download/v1.0.0/superpoint.onnx' `
  '234D12C9F523292EFB34E0CA513B011050B0C052700DA9C01787B9356A1138D2'

# LightGlue matcher for SuperPoint (same release; standard attention ops, so it
# runs on any execution provider). LightGlue weights: Apache-2.0.
Get-Model 'superpoint_lightglue_fused_cpu.onnx' `
  'https://github.com/fabio-sim/LightGlue-ONNX/releases/download/v1.0.0/superpoint_lightglue_fused_cpu.onnx' `
  '4F44F440BC08F71AFC2BA619D33154D395284001C1387B14A3B58A3224F9490E'

# Phase 10: depth-model comparison (Experiment 2c).
# Depth Anything V2 Base, metric indoor head: the larger metric model. Apache-2.0
# for the code; the ViT-B weights are CC-BY-NC-4.0 (non-commercial).
Get-Model 'depth_anything_v2_vitb_indoor_dynamic.onnx' `
  'https://github.com/fabio-sim/Depth-Anything-ONNX/releases/download/v2.0.0/depth_anything_v2_vitb_indoor_dynamic.onnx' `
  '23CFEE4C3F4C3DC0281A1B5BA9B9D6CC6009A7ED0D33B3BC0295BDDAE07C00C1'

# DISK keypoints + descriptors (128-d), the third feature type. Same release as SuperPoint.
Get-Model 'disk.onnx' `
  'https://github.com/fabio-sim/LightGlue-ONNX/releases/download/v1.0.0/disk.onnx' `
  'F02F18E254BD52D978981C715A4E7961F15AFAA23290379B9B357F6745DF12C4'

# MiDaS v2.1 small (EfficientNet-Lite3), 256x256 input, relative inverse depth. MIT.
Get-Model 'midas_v21_small.onnx' `
  'https://github.com/isl-org/MiDaS/releases/download/v2_1/model-small.onnx' `
  '2D8C6CB8F415229DAF1EB041024208E2608C9F98E17C81CC7C6ECB449C56FD58'
