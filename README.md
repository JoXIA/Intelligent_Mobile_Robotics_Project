# 三维 A* 路径搜索与四旋翼轨迹规划

智能移动机器人技术课程作业 2。基于[课程起始代码](https://github.com/sli-zju/Intelligent_Mobile_Robotics_Project)，在 20 × 20 × 5 m 的区域内绕开 50 个随机圆柱，从 (1, 2, 0) 飞至 (18, 18, 3)。

## 安装与运行

在装有 Conda 和 Git 的终端中执行。已验证的环境为 Windows、Python 3.10.21，科学计算库版本见 requirements.txt。

~~~sh
git clone https://github.com/JoXIA/Intelligent_Mobile_Robotics_Project.git
cd Intelligent_Mobile_Robotics_Project
conda create -n mobile-robotics python=3.10 -y
conda activate mobile-robotics
python -m pip install -r requirements.txt
python main.py
~~~

已有该环境时直接激活即可。请在支持图形窗口的桌面环境中运行。主程序生成随机地图并显示两张图，一张展示三维路径与圆柱，另一张展示三轴位置与航点、位置四阶导数及速度对比。图标题标明实际采用的规划方法。

## 方法

- **路径搜索**　path_planner.py 在 0.5 m 三维栅格上搜索 26 邻域，用欧氏距离作为边权和启发值。检查整条候选边与膨胀 0.2 m 后的圆柱是否相交。最短性限定于所建栅格图。
- **轨迹生成**　trajectory_generator.py 按段长和 1 m/s 标称速度分配时间，以位置四阶导数的平方积分为目标求解七次样条。先检查等式约束解，必要时采用约束生成法（CG），约束边界接触点的法向速度，并逐步加入违反的走廊限制。若无法通过整段检查，则沿安全折线逐点停车。
- **对照方法**　frank_wolfe.py 实现条件梯度法（FW），从逐点停车的可行解开始迭代。夹持三次样条（Cubic）用于比较过点速度与越界情况。各方法使用相同的航点和到达时间。

## 复现实验

在仓库根目录执行以下命令。

~~~sh
python measure.py
~~~

脚本依次运行种子 42 和 0 至 8，打印搜索与轨迹耗时、路径长度、过点误差和三次样条的最低高度。运动指标数组依次为最低中间航点速度、峰值速度、峰值加速度、峰值急动度及位置四阶导数峰值，单位采用米和秒。峰值取 4,000 个等间隔时刻的采样最大值。三次样条在结点处急动度可能跳变，因此省略第四阶指标。

种子 42 额外运行 FW 对照，并在 results/ 中生成四张报告插图。重复运行会更新同名文件。

| 文件 | 内容 |
|---|---|
| map.pdf | 障碍物和路径俯视图 |
| height.pdf | 三次样条越界区间与局部放大图 |
| positions.pdf | 三轴位置与航点 |
| comparison.pdf | 三种方法的速度、加速度及适用的四阶导数对比 |

本实验验证静态地图下的几何可行性和参考轨迹平滑性。实际飞行还需评估推力限制、离地净空及闭环跟踪误差。
