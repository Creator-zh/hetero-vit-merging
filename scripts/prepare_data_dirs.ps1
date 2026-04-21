$dirs = @(
  "data/raw",
  "data/interim",
  "data/processed",
  "data/external",
  "experiments",
  "checkpoints",
  "reports"
)

foreach ($dir in $dirs) {
  New-Item -Path $dir -ItemType Directory -Force | Out-Null
}

Write-Host "数据与实验目录已准备完成。"
