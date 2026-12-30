"""复核评分边界及相同分值下的匹配顺序。可独立运行。"""
import unittest
from 离线复核 import 平均精度, 帧内匹配


class 评分测试(unittest.TestCase):
    def test_边界重复与跨类(self):
        标注 = [(0, 0, 10, 10, 0)]
        预测 = [(0, 0, 10, 10, 0.7, 0), (0, 0, 10, 10, 0.9, 1), (0, 0, 5, 10, 0.8, 0)]
        self.assertEqual(list(帧内匹配(标注, 预测)),
                         [(1, 0.9, False), (0, 0.8, True), (0, 0.7, False)])

    def test_全点插值(self):
        self.assertAlmostEqual(平均精度([(0.8, False), (0.7, True), (0.6, True)], 2), 2 / 3)
        self.assertAlmostEqual(平均精度([(0.8, True)], 2), 0.5)

    def test_相同得分稳定排序(self):
        self.assertEqual(平均精度([(0.8, False), (0.8, True)], 1), 0.5)
        self.assertEqual(平均精度([(0.8, True), (0.8, False)], 1), 1.0)

    def test_空集合(self):
        self.assertEqual(平均精度([], 1), 0.0)
        self.assertRaises(ValueError, 平均精度, [], 0)


if __name__ == "__main__":
    unittest.main()
