# Tái tạo outputs/final_dirs3.csv (LB 0.36781) qua 3 giai đoạn lb_calibration
# từ artifact cố định base_03690.csv và đối chiếu cả 3 giai đoạn (max |diff| log1p < 1e-9).
$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $PSScriptRoot
New-Item -ItemType Directory -Force -Path (Join-Path $RootDir "outputs") | Out-Null

Push-Location (Join-Path $RootDir "hybrid_v2\lb_calibration")
try {
    py -3.11 pipeline.py --out (Join-Path $RootDir "outputs\final_dirs3.csv") --check
} finally {
    Pop-Location
}
