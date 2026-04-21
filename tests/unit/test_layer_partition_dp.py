"""动态规划层划分单元测试。"""

from src.merge.layer_partition_dp import partition_layers_dp


def test_partition_group_count_and_coverage() -> None:
    """验证划分结果层组数量正确，且能完整覆盖全部层。"""
    scores = [1.0, 1.2, 1.1, 0.9, 0.8, 0.7]
    result = partition_layers_dp(layer_importance=scores, target_groups=3, cost_mode="variance")

    assert len(result.groups) == 3
    covered = []
    for start, end in result.groups:
        covered.extend(list(range(start, end + 1)))
    assert covered == list(range(len(scores)))
