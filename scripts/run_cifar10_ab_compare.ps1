param(
  [Parameter(Mandatory = $true)]
  [string]$BaselineCkpt
)

python -m src.cli.eval_compression `
  --config `
  configs/base/default.yaml `
  configs/data/cifar10.yaml `
  configs/model/vit_pair_small.yaml `
  configs/merge/default.yaml `
  configs/train/default.yaml `
  configs/experiment/cifar10_ab_compare.yaml `
  --baseline-ckpt $BaselineCkpt
