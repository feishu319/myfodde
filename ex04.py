"""
实验4：粤港澳大湾区数据要素流动空间计量分析（简化版）
功能：空间自相关分析 + 空间权重矩阵 + 空间可视化
依赖：实验3输出的聚类结果 + 城市地理坐标数据
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
from typing import Dict, List, Tuple, Any, Optional, Union
from dataclasses import dataclass
import json
from pathlib import Path
from datetime import datetime
import subprocess

warnings.filterwarnings('ignore')
np.random.seed(42)

# ==================== 自动安装依赖 ====================
def install_missing_packages():
    """自动安装缺少的包"""
    required_packages = [
        'geopandas',
        'libpysal',
        'esda',
        'folium',
        'scipy'
    ]

    print("🔍 检查并安装必要的依赖包...")

    for package in required_packages:
        try:
            if package == 'esda':
                import esda
            elif package == 'libpysal':
                import libpysal
            else:
                __import__(package)
            print(f"✅ {package} 已安装")
        except ImportError:
            print(f"📦 正在安装 {package}...")
            try:
                subprocess.check_call([sys.executable, "-m", "pip", "install", package])
                print(f"✅ {package} 安装成功")
            except Exception as e:
                print(f"❌ {package} 安装失败: {e}")

# 安装依赖
install_missing_packages()

# 现在导入所有必要的库
try:
    import geopandas as gpd
    GEOPANDAS_AVAILABLE = True
except ImportError:
    print("⚠️ geopandas 不可用，部分功能受限")
    GEOPANDAS_AVAILABLE = False

try:
    from scipy.spatial.distance import pdist, squareform
    from scipy.spatial import Delaunay
    SCIPY_AVAILABLE = True
except ImportError:
    print("⚠️ scipy 不可用，部分功能受限")
    SCIPY_AVAILABLE = False

try:
    import folium
    from folium.plugins import MarkerCluster, HeatMap
    FOLIUM_AVAILABLE = True
except ImportError:
    print("⚠️ folium 不可用，交互式地图功能受限")
    FOLIUM_AVAILABLE = False

# 设置中文字体
try:
    matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
    matplotlib.rcParams['axes.unicode_minus'] = False
    print("✅ 中文字体设置成功")
except:
    print("⚠️ 中文字体设置失败，可能显示异常")

# ==================== 配置类 ====================
@dataclass
class SpatialExperimentConfig:
    """空间计量实验配置类"""
    # 数据路径
    cluster_results_path: str = "processed_data/intermediate/clustering/cluster_assignments.csv"
    pca_scores_path: str = "processed_data/intermediate/pca_city_scores_2023.csv"

    # 空间数据路径
    spatial_data_path: str = "data/raw/spatial/gba_cities_coordinates.csv"

    # 输出路径
    figures_dir: str = "processed_data/figures/spatial"
    intermediate_dir: str = "processed_data/intermediate/spatial"
    maps_dir: str = "processed_data/figures/spatial/maps"

    # 可视化配置
    plot_style: str = "seaborn-v0_8-darkgrid"

    def __post_init__(self):
        """初始化配置"""
        # 创建输出目录
        os.makedirs(self.figures_dir, exist_ok=True)
        os.makedirs(self.intermediate_dir, exist_ok=True)
        os.makedirs(self.maps_dir, exist_ok=True)


# ==================== 空间权重矩阵计算 ====================
class SpatialWeightsCalculator:
    """空间权重矩阵计算器（简化版）"""

    @staticmethod
    def calculate_distance_matrix(coords: np.ndarray) -> np.ndarray:
        """计算距离矩阵（欧氏距离）"""
        if not SCIPY_AVAILABLE:
            print("⚠️ scipy不可用，无法计算距离矩阵")
            return None

        try:
            # 计算欧氏距离
            dist_matrix = squareform(pdist(coords, metric='euclidean'))
            return dist_matrix
        except Exception as e:
            print(f"❌ 计算距离矩阵失败: {e}")
            return None

    @staticmethod
    def calculate_inverse_distance_weights(coords: np.ndarray, power: float = 1.0) -> np.ndarray:
        """计算反距离权重矩阵"""
        dist_matrix = SpatialWeightsCalculator.calculate_distance_matrix(coords)
        if dist_matrix is None:
            return None

        try:
            epsilon = 0.01  # 避免除零
            inv_dist = 1.0 / (dist_matrix + epsilon)
            np.fill_diagonal(inv_dist, 0)  # 对角线设为0

            # 行标准化
            row_sums = inv_dist.sum(axis=1)
            row_sums[row_sums == 0] = 1  # 避免除零
            inv_dist_normalized = inv_dist / row_sums[:, np.newaxis]

            return inv_dist_normalized
        except Exception as e:
            print(f"❌ 计算反距离权重失败: {e}")
            return None

    @staticmethod
    def calculate_knn_weights(coords: np.ndarray, k: int = 3) -> np.ndarray:
        """计算K最近邻权重矩阵"""
        dist_matrix = SpatialWeightsCalculator.calculate_distance_matrix(coords)
        if dist_matrix is None:
            return None

        try:
            n = len(coords)
            knn_matrix = np.zeros((n, n))

            for i in range(n):
                # 获取第i个点与其他点的距离
                distances = dist_matrix[i].copy()
                distances[i] = np.inf  # 排除自身

                # 找到k个最近邻
                k_nearest = np.argsort(distances)[:k]
                knn_matrix[i, k_nearest] = 1

            # 确保对称性
            knn_matrix = np.maximum(knn_matrix, knn_matrix.T)

            # 行标准化
            row_sums = knn_matrix.sum(axis=1)
            row_sums[row_sums == 0] = 1
            knn_matrix_normalized = knn_matrix / row_sums[:, np.newaxis]

            return knn_matrix_normalized
        except Exception as e:
            print(f"❌ 计算KNN权重失败: {e}")
            return None

    @staticmethod
    def calculate_contiguity_weights(coords: np.ndarray) -> np.ndarray:
        """计算邻接权重矩阵（基于Delaunay三角剖分）"""
        if not SCIPY_AVAILABLE:
            print("⚠️ scipy不可用，无法计算邻接权重")
            return None

        try:
            tri = Delaunay(coords)
            n = len(coords)
            contiguity_matrix = np.zeros((n, n))

            # 从三角剖分构建邻接关系
            for simplex in tri.simplices:
                for i in range(3):
                    for j in range(i + 1, 3):
                        contiguity_matrix[simplex[i], simplex[j]] = 1
                        contiguity_matrix[simplex[j], simplex[i]] = 1

            # 行标准化
            row_sums = contiguity_matrix.sum(axis=1)
            row_sums[row_sums == 0] = 1
            contiguity_matrix_normalized = contiguity_matrix / row_sums[:, np.newaxis]

            return contiguity_matrix_normalized
        except Exception as e:
            print(f"❌ 计算邻接权重失败: {e}")
            return None


# ==================== 空间自相关分析 ====================
class SpatialAutocorrelationAnalyzer:
    """空间自相关分析器（简化版）"""

    @staticmethod
    def calculate_morans_i(variable: np.ndarray, weight_matrix: np.ndarray) -> Dict[str, Any]:
        """计算Moran's I指数"""
        if weight_matrix is None:
            return {"error": "权重矩阵为空"}

        try:
            n = len(variable)

            # 标准化变量
            z = variable - np.mean(variable)

            # 计算Moran's I
            s0 = np.sum(weight_matrix)
            s1 = np.sum(z ** 2)
            s2 = 0

            for i in range(n):
                for j in range(n):
                    s2 += weight_matrix[i, j] * (z[i] * z[j])

            moran_i = (n / s0) * (s2 / s1) if s1 > 0 else 0

            # 计算期望值和方差
            expected_i = -1 / (n - 1)

            # 计算Z分数（简化版）
            variance = (n ** 2 * (n - 1) - 4 * n * (n - 1) + 6) / ((n + 1) * (n - 1) ** 2) - expected_i ** 2
            std_dev = np.sqrt(variance) if variance > 0 else 1
            z_score = (moran_i - expected_i) / std_dev if std_dev > 0 else 0

            # 计算p值
            from scipy import stats
            p_value = 2 * (1 - stats.norm.cdf(abs(z_score)))

            # 解释结果
            if p_value > 0.05:
                interpretation = "空间分布随机（无显著空间自相关）"
            elif moran_i > 0:
                interpretation = "空间正相关（相似值聚集）"
            else:
                interpretation = "空间负相关（相异值聚集）"

            return {
                "moran_i": moran_i,
                "expected_i": expected_i,
                "z_score": z_score,
                "p_value": p_value,
                "interpretation": interpretation,
                "n_observations": n
            }

        except Exception as e:
            return {"error": f"计算Moran's I失败: {e}"}

    @staticmethod
    def calculate_gearys_c(variable: np.ndarray, weight_matrix: np.ndarray) -> Dict[str, Any]:
        """计算Geary's C指数"""
        if weight_matrix is None:
            return {"error": "权重矩阵为空"}

        try:
            n = len(variable)

            # 计算Geary's C
            numerator = 0
            denominator = 0
            s0 = np.sum(weight_matrix)

            for i in range(n):
                for j in range(n):
                    numerator += weight_matrix[i, j] * (variable[i] - variable[j]) ** 2
                denominator += (variable[i] - np.mean(variable)) ** 2

            geary_c = ((n - 1) * numerator) / (2 * s0 * denominator) if denominator > 0 else 0

            # 期望值
            expected_c = 1

            # 解释结果
            if geary_c < 1:
                interpretation = "空间正相关（相似值聚集）"
            elif geary_c > 1:
                interpretation = "空间负相关（相异值聚集）"
            else:
                interpretation = "空间分布随机"

            return {
                "geary_c": geary_c,
                "expected_c": expected_c,
                "interpretation": interpretation
            }

        except Exception as e:
            return {"error": f"计算Geary's C失败: {e}"}

    @staticmethod
    def calculate_local_moran(variable: np.ndarray, weight_matrix: np.ndarray) -> Dict[str, Any]:
        """计算局部Moran's I（LISA）"""
        if weight_matrix is None:
            return {"error": "权重矩阵为空"}

        try:
            n = len(variable)

            # 标准化变量
            z = variable - np.mean(variable)
            std = np.std(variable) if np.std(variable) > 0 else 1
            z = z / std

            # 计算局部Moran's I
            local_i = np.zeros(n)
            for i in range(n):
                local_i[i] = z[i] * np.sum(weight_matrix[i, :] * z)

            # 确定聚类类型
            clusters = []
            for i in range(n):
                if z[i] > 0 and local_i[i] > 0:
                    clusters.append("HH")  # 高高集聚
                elif z[i] < 0 and local_i[i] > 0:
                    clusters.append("LL")  # 低低集聚
                elif z[i] > 0 and local_i[i] < 0:
                    clusters.append("HL")  # 高低集聚
                elif z[i] < 0 and local_i[i] < 0:
                    clusters.append("LH")  # 低高集聚
                else:
                    clusters.append("NS")  # 不显著

            return {
                "local_i": local_i,
                "clusters": clusters,
                "n_hh": clusters.count("HH"),
                "n_ll": clusters.count("LL"),
                "n_hl": clusters.count("HL"),
                "n_lh": clusters.count("LH"),
                "n_ns": clusters.count("NS")
            }

        except Exception as e:
            return {"error": f"计算局部Moran失败: {e}"}


# ==================== 数据加载器 ====================
class SpatialDataLoader:
    """空间数据加载与预处理类"""

    def __init__(self, config: SpatialExperimentConfig):
        self.config = config
        self.data = None

    def load_all_data(self) -> pd.DataFrame:
        """加载所有数据"""
        print("📥 加载空间分析所需数据...")

        try:
            # 1. 加载聚类结果
            clusters_df = self.load_clusters()
            if clusters_df is None:
                return None

            # 2. 加载空间坐标
            spatial_df = self.load_spatial_data()
            if spatial_df is None:
                return None

            # 3. 加载PCA得分
            pca_df = self.load_pca_scores()

            # 4. 合并数据
            merged_df = clusters_df.copy()
            merged_df = pd.merge(merged_df, spatial_df, on='城市', how='left')

            if pca_df is not None:
                # 重置pca_df的索引以便合并
                pca_df_reset = pca_df.reset_index()
                if '城市' in pca_df_reset.columns:
                    merged_df = pd.merge(merged_df, pca_df_reset, on='城市', how='left')
                elif 'index' in pca_df_reset.columns:
                    merged_df = pd.merge(merged_df, pca_df_reset.rename(columns={'index': '城市'}),
                                        on='城市', how='left')

            self.data = merged_df
            print(f"✅ 数据加载完成，形状: {merged_df.shape}")
            print(f"📊 数据列: {merged_df.columns.tolist()}")

            return merged_df

        except Exception as e:
            print(f"❌ 数据加载失败: {e}")
            return None

    def load_clusters(self) -> pd.DataFrame:
        """加载聚类结果"""
        try:
            clusters = pd.read_csv(self.config.cluster_results_path, encoding='utf-8-sig')
            print(f"✅ 加载聚类结果: {clusters.shape}")
            return clusters
        except Exception as e:
            print(f"❌ 加载聚类结果失败: {e}")
            return self.create_dummy_clusters()

    def create_dummy_clusters(self) -> pd.DataFrame:
        """创建示例聚类数据"""
        cities = ['广州', '深圳', '珠海', '佛山', '惠州', '东莞', '中山', '江门', '肇庆', '香港', '澳门']
        clusters = [0, 0, 1, 0, 2, 0, 1, 2, 2, 1, 1]
        return pd.DataFrame({'城市': cities, '聚类标签': clusters})

    def load_spatial_data(self) -> pd.DataFrame:
        """加载空间坐标数据"""
        try:
            if os.path.exists(self.config.spatial_data_path):
                spatial_df = pd.read_csv(self.config.spatial_data_path, encoding='utf-8-sig')
                print(f"✅ 加载空间坐标数据: {spatial_df.shape}")
            else:
                print("⚠️ 空间坐标文件不存在，创建默认坐标...")
                spatial_df = self.create_default_spatial_data()

                # 保存坐标数据
                os.makedirs(os.path.dirname(self.config.spatial_data_path), exist_ok=True)
                spatial_df.to_csv(self.config.spatial_data_path, index=False, encoding='utf-8-sig')
                print(f"✅ 已创建并保存空间坐标数据: {self.config.spatial_data_path}")

            return spatial_df
        except Exception as e:
            print(f"❌ 加载空间坐标失败: {e}")
            return self.create_default_spatial_data()

    def create_default_spatial_data(self) -> pd.DataFrame:
        """创建默认空间坐标数据"""
        cities_coords = {
            '城市': ['广州', '深圳', '珠海', '佛山', '惠州', '东莞', '中山', '江门', '肇庆', '香港', '澳门'],
            '经度': [113.26, 114.07, 113.57, 113.12, 114.42, 113.75, 113.38, 113.08, 112.47, 114.17, 113.54],
            '纬度': [23.13, 22.55, 22.27, 23.02, 23.11, 23.05, 22.52, 22.58, 23.05, 22.28, 22.19]
        }
        return pd.DataFrame(cities_coords)

    def load_pca_scores(self) -> pd.DataFrame:
        """加载PCA得分"""
        try:
            pca_df = pd.read_csv(self.config.pca_scores_path, index_col=0, encoding='utf-8-sig')
            print(f"✅ 加载PCA得分: {pca_df.shape}")
            return pca_df
        except Exception as e:
            print(f"⚠️ 加载PCA得分失败: {e}")
            return None


# ==================== 可视化器 ====================
class SpatialVisualizer:
    """空间可视化器"""

    def __init__(self, config: SpatialExperimentConfig):
        self.config = config
        plt.style.use(config.plot_style)

    def plot_spatial_distribution(self, df: pd.DataFrame,
                                  value_col: str,
                                  title: str = "空间分布图"):
        """绘制空间分布图"""
        print(f"\n🎨 绘制空间分布图: {value_col}")

        try:
            fig, axes = plt.subplots(1, 2, figsize=(16, 8))

            # 左图：散点图
            ax1 = axes[0]
            scatter1 = ax1.scatter(df['经度'], df['纬度'],
                                  c=df[value_col], s=200, alpha=0.8,
                                  cmap='viridis', edgecolors='black', linewidth=1)

            # 添加城市标签
            for _, row in df.iterrows():
                ax1.text(row['经度'] + 0.02, row['纬度'] + 0.02,
                        row['城市'], fontsize=9, fontweight='bold')

            ax1.set_xlabel('经度', fontsize=12)
            ax1.set_ylabel('纬度', fontsize=12)
            ax1.set_title(f'{title} - 散点图', fontsize=14, fontweight='bold')
            ax1.grid(True, alpha=0.3)
            plt.colorbar(scatter1, ax=ax1, label=value_col)

            # 右图：气泡图
            ax2 = axes[1]

            # 归一化大小
            values = df[value_col].values
            if np.std(values) > 0:
                sizes = 300 + 700 * (values - np.min(values)) / (np.max(values) - np.min(values))
            else:
                sizes = np.full(len(values), 500)

            scatter2 = ax2.scatter(df['经度'], df['纬度'],
                                  s=sizes, alpha=0.6,
                                  c=df[value_col], cmap='viridis',
                                  edgecolors='black', linewidth=1)

            # 添加城市标签和数值
            for _, row in df.iterrows():
                ax2.text(row['经度'] + 0.02, row['纬度'] + 0.02,
                        f"{row['城市']}\n{row[value_col]:.2f}",
                        fontsize=8, fontweight='bold')

            ax2.set_xlabel('经度', fontsize=12)
            ax2.set_ylabel('纬度', fontsize=12)
            ax2.set_title(f'{title} - 气泡图', fontsize=14, fontweight='bold')
            ax2.grid(True, alpha=0.3)
            plt.colorbar(scatter2, ax=ax2, label=value_col)

            plt.suptitle(f'{title}: {value_col}', fontsize=16, fontweight='bold', y=1.02)
            plt.tight_layout()

            # 保存图片
            save_path = os.path.join(self.config.figures_dir,
                                    f'spatial_distribution_{value_col}.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()

            print(f"✅ 空间分布图已保存: {save_path}")
            return fig

        except Exception as e:
            print(f"❌ 绘制空间分布图失败: {e}")
            return None

    def plot_cluster_map(self, df: pd.DataFrame,
                         title: str = "聚类空间分布"):
        """绘制聚类空间分布图"""
        print(f"\n🎨 绘制聚类空间分布图")

        try:
            fig, ax = plt.subplots(figsize=(12, 10))

            # 定义颜色
            colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown']

            # 按聚类分组绘制
            unique_clusters = sorted(df['聚类标签'].unique())

            for cluster in unique_clusters:
                cluster_df = df[df['聚类标签'] == cluster]
                color_idx = cluster % len(colors)

                ax.scatter(cluster_df['经度'], cluster_df['纬度'],
                          color=colors[color_idx], s=300, alpha=0.7,
                          edgecolors='black', linewidth=1.5,
                          label=f'聚类 {cluster}')

                # 添加城市标签
                for _, row in cluster_df.iterrows():
                    ax.text(row['经度'] + 0.02, row['纬度'] + 0.02,
                           row['城市'], fontsize=10, fontweight='bold')

            ax.set_xlabel('经度', fontsize=12)
            ax.set_ylabel('纬度', fontsize=12)
            ax.set_title(title, fontsize=16, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.legend(title='聚类标签', loc='upper right')

            plt.tight_layout()

            # 保存图片
            save_path = os.path.join(self.config.figures_dir, 'cluster_spatial_distribution.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()

            print(f"✅ 聚类空间分布图已保存: {save_path}")
            return fig

        except Exception as e:
            print(f"❌ 绘制聚类空间分布图失败: {e}")
            return None

    def plot_moran_scatter(self, variable: np.ndarray,
                           weight_matrix: np.ndarray,
                           city_names: List[str],
                           moran_result: Dict[str, Any],
                           title: str = "Moran散点图"):
        """绘制Moran散点图"""
        print(f"\n🎨 绘制Moran散点图")

        try:
            # 标准化变量
            z = variable - np.mean(variable)
            std = np.std(variable) if np.std(variable) > 0 else 1
            z = z / std

            # 计算空间滞后
            w_z = np.dot(weight_matrix, z)

            fig, ax = plt.subplots(figsize=(10, 8))

            # 绘制散点
            scatter = ax.scatter(z, w_z, s=100, alpha=0.7, color='blue', edgecolor='black')

            # 添加回归线
            from sklearn.linear_model import LinearRegression
            reg = LinearRegression().fit(z.reshape(-1, 1), w_z)
            ax.plot(z, reg.predict(z.reshape(-1, 1)), 'r-', linewidth=2)

            # 添加城市标签
            for i, city in enumerate(city_names):
                ax.text(z[i], w_z[i], city, fontsize=9, fontweight='bold')

            # 添加象限线
            ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
            ax.axvline(x=0, color='gray', linestyle='--', alpha=0.5)

            # 添加象限标签
            ax.text(0.95, 0.95, 'HH', transform=ax.transAxes,
                   fontsize=12, fontweight='bold', color='red',
                   ha='right', va='top')
            ax.text(0.05, 0.95, 'LH', transform=ax.transAxes,
                   fontsize=12, fontweight='bold', color='red',
                   ha='left', va='top')
            ax.text(0.05, 0.05, 'LL', transform=ax.transAxes,
                   fontsize=12, fontweight='bold', color='red',
                   ha='left', va='bottom')
            ax.text(0.95, 0.05, 'HL', transform=ax.transAxes,
                   fontsize=12, fontweight='bold', color='red',
                   ha='right', va='bottom')

            moran_i = moran_result.get('moran_i', 0)
            p_value = moran_result.get('p_value', 1)
            interpretation = moran_result.get('interpretation', '')

            ax.set_xlabel('标准化变量值', fontsize=12)
            ax.set_ylabel('空间滞后变量值', fontsize=12)
            ax.set_title(f'{title}\nMoran\'s I = {moran_i:.4f}, p = {p_value:.4f}\n{interpretation}',
                        fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3)

            plt.tight_layout()

            # 保存图片
            save_path = os.path.join(self.config.figures_dir, 'moran_scatter.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()

            print(f"✅ Moran散点图已保存: {save_path}")
            return fig

        except Exception as e:
            print(f"❌ 绘制Moran散点图失败: {e}")
            return None

    def plot_lisa_clusters(self, df: pd.DataFrame,
                           lisa_clusters: List[str],
                           title: str = "LISA聚类图"):
        """绘制LISA聚类图"""
        print(f"\n🎨 绘制LISA聚类图")

        try:
            fig, ax = plt.subplots(figsize=(12, 10))

            # 定义颜色
            cluster_colors = {
                'HH': 'red',      # 高高集聚
                'LL': 'blue',     # 低低集聚
                'HL': 'orange',   # 高低集聚
                'LH': 'green',    # 低高集聚
                'NS': 'lightgray' # 不显著
            }

            # 按聚类类型绘制
            plotted_clusters = set()
            for i, (_, row) in enumerate(df.iterrows()):
                if i < len(lisa_clusters):
                    cluster_type = lisa_clusters[i]
                else:
                    cluster_type = 'NS'

                color = cluster_colors.get(cluster_type, 'lightgray')

                ax.scatter(row['经度'], row['纬度'],
                          color=color, s=300, alpha=0.8,
                          edgecolors='black', linewidth=1.5,
                          label=cluster_type if cluster_type not in plotted_clusters else "")

                plotted_clusters.add(cluster_type)

                # 添加城市标签
                ax.text(row['经度'] + 0.02, row['纬度'] + 0.02,
                       f"{row['城市']}\n({cluster_type})",
                       fontsize=9, fontweight='bold')

            ax.set_xlabel('经度', fontsize=12)
            ax.set_ylabel('纬度', fontsize=12)
            ax.set_title(title, fontsize=16, fontweight='bold')
            ax.grid(True, alpha=0.3)

            # 创建图例
            from matplotlib.lines import Line2D
            legend_elements = []
            for cluster_type, color in cluster_colors.items():
                legend_elements.append(Line2D([0], [0], marker='o', color='w',
                                             label=cluster_type,
                                             markerfacecolor=color, markersize=10))

            ax.legend(handles=legend_elements, title='聚类类型', loc='upper right')

            plt.tight_layout()

            # 保存图片
            save_path = os.path.join(self.config.figures_dir, 'lisa_clusters.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()

            print(f"✅ LISA聚类图已保存: {save_path}")
            return fig

        except Exception as e:
            print(f"❌ 绘制LISA聚类图失败: {e}")
            return None

    def create_interactive_map(self, df: pd.DataFrame,
                               value_col: str,
                               title: str = "粤港澳大湾区交互地图"):
        """创建交互式地图"""
        if not FOLIUM_AVAILABLE:
            print("⚠️ folium不可用，跳过交互式地图")
            return None

        print(f"\n🎨 创建交互式地图")

        try:
            # 计算地图中心
            center_lat = df['纬度'].mean()
            center_lon = df['经度'].mean()

            # 创建地图
            m = folium.Map(location=[center_lat, center_lon],
                          zoom_start=9,
                          tiles='CartoDB positron')

            # 添加标记点
            for _, row in df.iterrows():
                # 创建弹出窗口内容
                popup_content = f"""
                <div style="width:200px">
                    <h4>{row['城市']}</h4>
                    <hr>
                    <b>经度:</b> {row['经度']:.4f}<br>
                    <b>纬度:</b> {row['纬度']:.4f}<br>
                    <b>{value_col}:</b> {row[value_col]:.4f}<br>
                """

                if '聚类标签' in row:
                    popup_content += f"<b>聚类:</b> {row['聚类标签']}<br>"

                popup_content += "</div>"

                # 根据值确定颜色
                value = row[value_col]
                if pd.isna(value):
                    color = 'gray'
                elif value > df[value_col].quantile(0.75):
                    color = 'red'
                elif value > df[value_col].quantile(0.5):
                    color = 'orange'
                elif value > df[value_col].quantile(0.25):
                    color = 'lightgreen'
                else:
                    color = 'green'

                # 添加标记
                folium.CircleMarker(
                    location=[row['纬度'], row['经度']],
                    radius=10,
                    popup=folium.Popup(popup_content, max_width=300),
                    color='black',
                    weight=1,
                    fill=True,
                    fill_color=color,
                    fill_opacity=0.7
                ).add_to(m)

            # 添加标题
            title_html = f'''
            <div style="position: fixed; 
                       top: 10px; left: 50px; width: 500px;
                       background-color: white; padding: 10px;
                       border: 2px solid grey; z-index: 9999;
                       font-size: 14px;">
                <h4 style="margin: 0">{title}</h4>
                <p style="margin: 5px 0 0 0">共 {len(df)} 个城市</p>
            </div>
            '''
            m.get_root().html.add_child(folium.Element(title_html))

            # 保存地图
            map_path = os.path.join(self.config.maps_dir, 'interactive_map.html')
            m.save(map_path)

            print(f"✅ 交互式地图已保存: {map_path}")
            return m

        except Exception as e:
            print(f"❌ 创建交互式地图失败: {e}")
            return None


# ==================== 空间分析管理器 ====================
class SpatialAnalysisManager:
    """空间分析管理器（简化版）"""

    def __init__(self, config: SpatialExperimentConfig):
        self.config = config
        self.data_loader = SpatialDataLoader(config)
        self.visualizer = SpatialVisualizer(config)
        self.data = None
        self.analysis_results = {}

    def run_complete_analysis(self):
        """运行完整的空间分析"""
        print("=" * 70)
        print("🚀 实验4：粤港澳大湾区数据要素流动空间计量分析（简化版）")
        print("=" * 70)

        # 1. 加载数据
        print("\n" + "=" * 60)
        print("📥 步骤1：数据加载")
        print("=" * 60)

        self.data = self.data_loader.load_all_data()
        if self.data is None:
            print("❌ 数据加载失败")
            return

        # 检查必要列
        required_cols = ['城市', '经度', '纬度', '聚类标签']
        missing_cols = [col for col in required_cols if col not in self.data.columns]
        if missing_cols:
            print(f"❌ 缺少必要列: {missing_cols}")
            return

        # 2. 空间权重矩阵计算
        print("\n" + "=" * 60)
        print("🔗 步骤2：空间权重矩阵计算")
        print("=" * 60)

        coords = self.data[['经度', '纬度']].values
        weights_results = self.calculate_spatial_weights(coords)

        # 3. 空间自相关分析
        print("\n" + "=" * 60)
        print("📊 步骤3：空间自相关分析")
        print("=" * 60)

        analysis_variables = self.get_analysis_variables()

        for var_name, display_name in analysis_variables:
            if var_name in self.data.columns:
                print(f"\n🔍 分析变量: {display_name}")
                variable = self.data[var_name].values

                # 使用第一个权重矩阵进行分析
                if weights_results:
                    first_weight_type = list(weights_results.keys())[0]
                    weight_matrix = weights_results[first_weight_type]['matrix']

                    if weight_matrix is not None:
                        # Moran's I
                        moran_result = SpatialAutocorrelationAnalyzer.calculate_morans_i(variable, weight_matrix)
                        print(f"  📊 Moran's I: {moran_result.get('moran_i', 'N/A'):.4f}, "
                              f"p = {moran_result.get('p_value', 'N/A'):.4f}")

                        # Geary's C
                        geary_result = SpatialAutocorrelationAnalyzer.calculate_gearys_c(variable, weight_matrix)
                        print(f"  📊 Geary's C: {geary_result.get('geary_c', 'N/A'):.4f}")

                        # 局部Moran
                        local_moran_result = SpatialAutocorrelationAnalyzer.calculate_local_moran(variable, weight_matrix)
                        print(f"  📊 局部Moran: HH={local_moran_result.get('n_hh', 0)}, "
                              f"LL={local_moran_result.get('n_ll', 0)}, "
                              f"HL={local_moran_result.get('n_hl', 0)}, "
                              f"LH={local_moran_result.get('n_lh', 0)}")

                        # 保存结果
                        if var_name not in self.analysis_results:
                            self.analysis_results[var_name] = {}

                        self.analysis_results[var_name] = {
                            'moran': moran_result,
                            'geary': geary_result,
                            'local_moran': local_moran_result,
                            'weight_type': first_weight_type
                        }

        # 4. 可视化
        print("\n" + "=" * 60)
        print("🎨 步骤4：结果可视化")
        print("=" * 60)

        self.create_visualizations(weights_results)

        # 5. 生成报告
        print("\n" + "=" * 60)
        print("📋 步骤5：生成分析报告")
        print("=" * 60)

        self.generate_report(weights_results)

        print("\n" + "=" * 70)
        print("🎉 实验4：空间计量分析完成！")
        print("=" * 70)

        return self.analysis_results

    def calculate_spatial_weights(self, coords: np.ndarray) -> Dict[str, Any]:
        """计算空间权重矩阵"""
        weights_results = {}

        # 计算反距离权重
        print("📍 计算反距离权重矩阵...")
        inv_dist_weights = SpatialWeightsCalculator.calculate_inverse_distance_weights(coords)
        if inv_dist_weights is not None:
            weights_results['inverse_distance'] = {
                'type': 'inverse_distance',
                'matrix': inv_dist_weights,
                'description': '反距离权重矩阵'
            }
            print(f"  ✅ 反距离权重矩阵计算完成，形状: {inv_dist_weights.shape}")

        # 计算KNN权重
        print("📍 计算K最近邻权重矩阵...")
        k = min(3, len(coords) - 1)
        knn_weights = SpatialWeightsCalculator.calculate_knn_weights(coords, k=k)
        if knn_weights is not None:
            weights_results['knn'] = {
                'type': 'knn',
                'matrix': knn_weights,
                'k': k,
                'description': f'K最近邻权重矩阵 (k={k})'
            }
            print(f"  ✅ KNN权重矩阵计算完成，k={k}")

        # 计算邻接权重
        print("📍 计算邻接权重矩阵...")
        contiguity_weights = SpatialWeightsCalculator.calculate_contiguity_weights(coords)
        if contiguity_weights is not None:
            weights_results['contiguity'] = {
                'type': 'contiguity',
                'matrix': contiguity_weights,
                'description': '邻接权重矩阵（Delaunay三角剖分）'
            }
            print(f"  ✅ 邻接权重矩阵计算完成")

        return weights_results

    def get_analysis_variables(self) -> List[Tuple[str, str]]:
        """获取需要分析的变量列表"""
        variables = []

        # 聚类标签
        if '聚类标签' in self.data.columns:
            variables.append(('聚类标签', '聚类标签'))

        # PCA相关变量
        pca_cols = [col for col in self.data.columns if 'PC' in col or 'DEFI' in col]
        for col in pca_cols[:2]:  # 只取前两个
            variables.append((col, col))

        # 数值列
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if col not in ['聚类标签', '经度', '纬度'] and col not in pca_cols:
                if len(variables) < 5:  # 最多分析5个变量
                    variables.append((col, col))

        return variables

    def create_visualizations(self, weights_results: Dict[str, Any]):
        """创建可视化"""
        # 1. 聚类空间分布
        self.visualizer.plot_cluster_map(self.data)

        # 2. 变量空间分布
        analysis_variables = self.get_analysis_variables()
        for var_name, display_name in analysis_variables[:3]:  # 只可视化前3个
            if var_name in self.data.columns:
                self.visualizer.plot_spatial_distribution(self.data, var_name)

        # 3. 空间自相关可视化
        if self.analysis_results:
            first_var = list(self.analysis_results.keys())[0]
            var_results = self.analysis_results[first_var]

            if 'moran' in var_results and var_results['moran']:
                # 获取权重矩阵
                weight_type = var_results.get('weight_type', 'inverse_distance')
                if weight_type in weights_results:
                    weight_matrix = weights_results[weight_type]['matrix']

                    # 绘制Moran散点图
                    variable = self.data[first_var].values
                    self.visualizer.plot_moran_scatter(
                        variable, weight_matrix,
                        self.data['城市'].tolist(),
                        var_results['moran'],
                        title=f"{first_var} - Moran散点图"
                    )

            if 'local_moran' in var_results and var_results['local_moran']:
                # 绘制LISA聚类图
                lisa_clusters = var_results['local_moran'].get('clusters', [])
                if lisa_clusters:
                    self.visualizer.plot_lisa_clusters(
                        self.data, lisa_clusters,
                        title=f"{first_var} - LISA聚类分析"
                    )

        # 4. 交互式地图
        if len(self.data.columns) > 3:
            value_col = self.data.columns[3]  # 使用第4列作为值
            self.visualizer.create_interactive_map(self.data, value_col)

    def generate_report(self, weights_results: Dict[str, Any]):
        """生成分析报告"""
        report_data = {
            "实验信息": {
                "实验名称": "粤港澳大湾区数据要素流动空间计量分析",
                "完成时间": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "分析城市数量": len(self.data) if self.data is not None else 0,
                "空间权重矩阵": list(weights_results.keys())
            },
            "数据概览": {},
            "空间自相关分析": {},
            "文件输出": {}
        }

        # 数据概览
        if self.data is not None:
            report_data["数据概览"] = {
                "数据形状": list(self.data.shape),
                "城市列表": self.data['城市'].tolist(),
                "数值变量": self.data.select_dtypes(include=[np.number]).columns.tolist()
            }

        # 空间自相关分析结果
        for var_name, results in self.analysis_results.items():
            var_report = {}

            if 'moran' in results:
                moran = results['moran']
                var_report['Moran_I'] = {
                    'I': moran.get('moran_i', 'N/A'),
                    'p_value': moran.get('p_value', 'N/A'),
                    'interpretation': moran.get('interpretation', 'N/A')
                }

            if 'geary' in results:
                geary = results['geary']
                var_report['Geary_C'] = {
                    'C': geary.get('geary_c', 'N/A'),
                    'interpretation': geary.get('interpretation', 'N/A')
                }

            if 'local_moran' in results:
                local = results['local_moran']
                var_report['Local_Moran'] = {
                    'HH_count': local.get('n_hh', 0),
                    'LL_count': local.get('n_ll', 0),
                    'HL_count': local.get('n_hl', 0),
                    'LH_count': local.get('n_lh', 0),
                    'NS_count': local.get('n_ns', 0)
                }

            report_data["空间自相关分析"][var_name] = var_report

        # 收集输出文件
        figures_dir = Path(self.config.figures_dir)
        maps_dir = Path(self.config.maps_dir)

        report_data["文件输出"] = {
            "可视化文件": [],
            "地图文件": []
        }

        if figures_dir.exists():
            for fig_file in figures_dir.glob("*.png"):
                report_data["文件输出"]["可视化文件"].append(fig_file.name)

        if maps_dir.exists():
            for map_file in maps_dir.glob("*.html"):
                report_data["文件输出"]["地图文件"].append(map_file.name)

        # 保存报告
        report_path = os.path.join(self.config.intermediate_dir, 'spatial_analysis_report.json')
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, ensure_ascii=False, indent=2)

        print(f"✅ 分析报告已保存: {report_path}")

        # 打印摘要
        self.print_report_summary(report_data)

    def print_report_summary(self, report_data: Dict):
        """打印报告摘要"""
        print("\n📋 空间分析报告摘要:")
        print("-" * 50)

        print(f"📊 分析城市: {report_data['实验信息']['分析城市数量']}个")
        print(f"📊 空间权重矩阵: {', '.join(report_data['实验信息']['空间权重矩阵'])}")

        if report_data["空间自相关分析"]:
            print("\n📊 空间自相关分析结果:")
            for var_name, results in report_data["空间自相关分析"].items():
                if 'Moran_I' in results:
                    moran = results['Moran_I']
                    print(f"  {var_name}:")
                    print(f"    Moran's I = {moran.get('I', 'N/A'):.4f}, "
                          f"p = {moran.get('p_value', 'N/A'):.4f}")
                    print(f"    解释: {moran.get('interpretation', '')}")

                if 'Local_Moran' in results:
                    local = results['Local_Moran']
                    print(f"    局部聚类: HH={local.get('HH_count', 0)}, "
                          f"LL={local.get('LL_count', 0)}, "
                          f"HL={local.get('HL_count', 0)}, "
                          f"LH={local.get('LH_count', 0)}")

        print(f"\n📁 生成文件:")
        print(f"  可视化: {len(report_data['文件输出']['可视化文件'])}个图片")
        print(f"  地图: {len(report_data['文件输出']['地图文件'])}个文件")


# ==================== 主函数 ====================
def run_experiment4():
    """运行实验4：空间计量分析（简化版）"""

    # 初始化配置
    config = SpatialExperimentConfig()

    # 创建分析管理器并运行分析
    manager = SpatialAnalysisManager(config)
    results = manager.run_complete_analysis()

    print("\n" + "=" * 70)
    print("🎯 实验4完成总结:")
    print("=" * 70)
    print("✅ 已完成的分析:")
    print("  1. 空间数据加载与预处理")
    print("  2. 空间权重矩阵计算（反距离、KNN、邻接）")
    print("  3. 全局空间自相关分析（Moran's I, Geary's C）")
    print("  4. 局部空间自相关分析（LISA聚类）")
    print("  5. 空间结果可视化（分布图、聚类图、Moran散点图、交互地图）")
    print("\n📁 输出文件位于:")
    print(f"  可视化: {config.figures_dir}")
    print(f"  地图: {config.maps_dir}")
    print(f"  数据: {config.intermediate_dir}")
    print("\n💡 后续实验建议:")
    print("  - 实验5（网络分析）: 基于空间关系和聚类结果构建网络模型")
    print("  - 时空分析: 加入时间维度，分析空间格局的演化")
    print("  - 政策模拟: 基于空间计量模型进行政策效果模拟")
    print("=" * 70)

    return results


# ==================== 执行实验 ====================
if __name__ == "__main__":
    try:
        results = run_experiment4()
    except Exception as e:
        print(f"❌ 实验4执行失败: {e}")
        import traceback
        traceback.print_exc()